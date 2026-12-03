# SPDX-License-Identifier: Apache-2.0
"""Unit tests and live 2-GPU PP2 vs PP1 parity tests for probe monitoring
under Pipeline Parallelism (`--pipeline-parallel-size > 1`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
import torch
from torch import nn

from vllm.model_executor.models.utils import PPMissingLayer
from vllm.platforms import current_platform
from vllm.probes import loader as probe_loader
from vllm.probes import worker as probe_worker
from vllm.probes.offload import is_probe_offload_driver_rank
from vllm.probes.tap import layer_output_tap, mixer_input_tap, resolve_local_taps
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PP_PROBE_INTERMEDIATES_KEY, PPHandler

# ---------------------------------------------------------------------------
# Unit & simulated-PP tests
# ---------------------------------------------------------------------------

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _rank_cfg(*, rank: int, tp_size: int = 1, pp_size: int = 1, pcp_size: int = 1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(rank=rank, tensor_parallel_size=tp_size, pipeline_parallel_size=pp_size, prefill_context_parallel_size=pcp_size),
        observability_config=SimpleNamespace(probe_manifest="/probes/probes.toml", mmp_config=None),
    )


def _pp_handler(device: torch.device, relay=None) -> PPHandler:
    h = PPHandler.__new__(PPHandler)
    h.device, h.probe_relay = device, None
    h.configure_probe_relay(relay)
    return h


class _ToyLayer(nn.Module):
    def __init__(self, idx: int, hidden: int):
        super().__init__()
        self.idx = idx
        self.attn_tap = mixer_input_tap(prefix=f"model.layers.{idx}.self_attn", hidden_size=hidden)
        self.out_tap = layer_output_tap(layers_prefix="model.layers", layer=idx, hidden_size=hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * (1.0 + 0.1 * self.idx)
        self.attn_tap.capture(normed)
        out = normed + (self.idx + 1) * 0.25
        self.out_tap.capture(out)
        return out


class _ShardedToyModel(nn.Module):
    def __init__(self, n_layers: int, start: int, end: int, hidden: int):
        super().__init__()
        self.start_layer, self.end_layer = start, end
        self.layers = nn.ModuleList([_ToyLayer(i, hidden) if start <= i < end else PPMissingLayer() for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.start_layer, self.end_layer):
            x = self.layers[i](x)
        return x


def _write_manifest(root: Path, specs: list[tuple[str, str, torch.Tensor, torch.Tensor, dict[str, Any]]], *, with_mmp: bool = False) -> tuple[Path, Path | None, tuple[str, ...]]:
    names = tuple(s[0] for s in specs)
    for name, _, weight, bias, agg in specs:
        torch.save({"format_version": 2, "serving": {"weight": weight, "bias": bias, "aggregation": agg}}, root / f"{name}.probe.pt")
    manifest = root / "probes.toml"
    manifest.write_text("\n".join(f'[[probes]]\nname = "{n}"\npath = "{n}.probe.pt"\nhook_path = "{h}"\n' for n, h, *_ in specs), encoding="utf-8")
    if not with_mmp:
        return manifest, None, names
    mmp_cfg = root / "mmp_config.toml"
    probes = "\n".join(f'[mmp.probes.{n}]\nmonitor_id = "mon_{n}"\nversion = 1\n' for n in names)
    mmp_cfg.write_text(
        f'[mmp]\nversion = 1\n\n{probes}\n[mmp.monitors.{names[0]}]\nreturn_when = "on_request"\nevent_threshold = 999.0\n'
        f'[mmp.monitors.{names[0]}.config]\nprobe = "{names[0]}"\non = "both"\n',
        encoding="utf-8",
    )
    return manifest, mmp_cfg, names


def test_pp_rank_predicates_and_empty_kv_groups(monkeypatch):
    """Rank predicates (fallback + distributed groups) and projected empty-layer KV groups."""
    from vllm.distributed import parallel_state
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

    for pp, tp, want_tp0, want_drv in [(1, 1, {0}, {0}), (1, 4, {0}, {0}), (2, 1, {0, 1}, {1}), (2, 4, {0, 4}, {4}), (4, 8, {0, 8, 16, 24}, {24})]:
        cfgs = [_rank_cfg(rank=r, tp_size=tp, pp_size=pp) for r in range(pp * tp)]
        assert {r for r, c in enumerate(cfgs) if probe_worker.is_probe_tp_driver_rank(c)} == want_tp0
        assert {r for r, c in enumerate(cfgs) if probe_worker.is_probe_driver_rank(c)} == want_drv
        assert {r for r in range(pp * tp) if is_probe_offload_driver_rank(SimpleNamespace(rank=r, tp_size=tp, pp_size=pp, pcp_size=1))} == want_drv

    # Distributed groups take precedence over parallel_config.rank.
    cfg = _rank_cfg(rank=0, tp_size=2, pp_size=2)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    for pp_r, tp_r, want_tp0, want_drv in [(0, 0, True, False), (0, 1, False, False), (1, 0, True, True), (1, 1, False, False)]:
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda r=pp_r: SimpleNamespace(rank_in_group=r, world_size=2, is_last_rank=(r == 1)))
        monkeypatch.setattr(parallel_state, "get_tp_group", lambda r=tp_r: SimpleNamespace(rank_in_group=r, world_size=2))
        assert probe_worker.is_probe_tp_driver_rank(cfg) is want_tp0
        assert probe_worker.is_probe_driver_rank(cfg) is want_drv

    # Projected empty-layer KV groups resolve identically; draft-only excluded.
    grp = lambda names, cls, slots, bs: SimpleNamespace(layer_names=names, manager_cls=cls, uses_slot_mapping=slots, host_resident=False, block_size=bs)  # noqa: E731
    kv_cfg = SimpleNamespace(kv_cache_groups=[grp(("draft.layers.0",), FullAttentionManager, True, 16), grp((), FullAttentionManager, True, 32), grp((), MambaManager, False, 32)])
    assert probe_worker.full_attention_group(kv_cfg, draft_layer_names=("draft.layers.0",)) == (1, 32)
    assert probe_worker.mamba_checkpoint_group(kv_cfg, draft_layer_names=("draft.layers.0",)) == (2, 32)


def test_tap_filtering_owners_and_pp_handler_cpu():
    """PPMissingLayer filtering, owner validation, PPHandler static buffers/
    slicing/tp_rank>0 no-op, and _upstream_buffer bounds/width checks."""
    stage0, stage1 = _ShardedToyModel(6, 0, 3, 16), _ShardedToyModel(6, 3, 6, 16)
    hooks = ["model.layers.1.self_attn@input", "model.layers.4.self_attn@input", "model.layers.5"]
    assert list(resolve_local_taps(stage0, hooks)) == [hooks[0]]
    assert list(resolve_local_taps(stage1, hooks)) == hooks[1:]
    assert probe_loader.resolve_pp_site_owners(hooks, [[0], [1, 2]]) == [0, 1, 1]
    with pytest.raises(probe_loader.ProbeInferenceError, match="on any pipeline stage"):
        probe_loader.resolve_pp_site_owners([*hooks, "model.layers.99.self_attn@input"], [[0], [1, 2]])
    with pytest.raises(probe_loader.ProbeInferenceError, match="multiple pipeline stages"):
        probe_loader.resolve_pp_site_owners(hooks, [[0, 2], [1, 2]])

    dev, max_rows = torch.device("cpu"), 16
    inter = lambda rows: IntermediateTensors({"hidden_states": torch.zeros((rows, 4))})  # noqa: E731

    # tp_rank > 0 installs nothing and PPHandler probe relay is a no-op.
    assert probe_worker.maybe_install_probes(_rank_cfg(rank=1, tp_size=2, pp_size=2), stage0, dev) == (None, None)
    noop_h, noop_i = _pp_handler(dev, None), inter(max_rows)
    noop_h.add_probe_buffer(noop_i, max_rows)
    noop_out = noop_h.relay_probe_intermediates(noop_i[:4], noop_i[:4], 4)
    assert PP_PROBE_INTERMEDIATES_KEY not in noop_i.tensors and PP_PROBE_INTERMEDIATES_KEY not in noop_out.tensors

    # 3-stage PPHandler static buffer registration, pass-through, slicing & reversed assembly.
    s0_site = probe_loader.ProbeSite("model.layers.0", torch.zeros((max_rows, 3)))
    s2_site = probe_loader.ProbeSite("model.layers.4", torch.zeros((max_rows, 2)))
    relays = [probe_loader.ProbeRelayStage(0, (s0_site,), 3), probe_loader.ProbeRelayStage(3, (), 3), probe_loader.ProbeRelayStage(3, (s2_site,), 0)]
    pack2 = probe_loader.ProbePack(
        sites=(s2_site,), identity=SimpleNamespace(checkpoint_hash="x", names=("a", "b", "c", "d", "e")),
        concatenated=torch.zeros((max_rows, 5)), probe_set=SimpleNamespace(intermediate_width=5),
        sources=(s2_site, probe_loader.UpstreamProbeSlice("model.layers.0", 0, 3)),
    )
    handlers = [_pp_handler(dev, r) for r in relays]
    i1, i2 = inter(max_rows), inter(max_rows)
    handlers[1].add_probe_buffer(i1, max_rows)
    handlers[2].add_probe_buffer(i2, max_rows, pack2)
    assert i1[PP_PROBE_INTERMEDIATES_KEY].shape == (max_rows, 3) == i2[PP_PROBE_INTERMEDIATES_KEY].shape

    n = 6
    want_s0 = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
    want_s2 = torch.arange(100, 100 + n * 2, dtype=torch.float32).reshape(n, 2)
    s0_site.logits[:n].copy_(want_s0)
    s2_site.logits[:n].copy_(want_s2)
    out0 = handlers[0].relay_probe_intermediates(None, inter(n), n)[:n]
    i1[PP_PROBE_INTERMEDIATES_KEY][:n].copy_(out0[PP_PROBE_INTERMEDIATES_KEY])
    out1 = handlers[1].relay_probe_intermediates(i1[:n], inter(n), n)[:n]
    i2[PP_PROBE_INTERMEDIATES_KEY][:n].copy_(out1[PP_PROBE_INTERMEDIATES_KEY])
    torch.testing.assert_close(pack2.assemble(n), torch.cat([want_s2, want_s0], dim=1), rtol=0, atol=0)

    # _upstream_buffer width mismatch and row bounds checks.
    with pytest.raises(RuntimeError, match="expected width 3"):
        pack2.bind_upstream_buffer(torch.zeros((max_rows, 2)))
    pack2.bind_upstream_buffer(torch.zeros((4, 3)))
    with pytest.raises(RuntimeError, match="upstream probe buffer holds 4 rows"):
        pack2.assemble(5)


@needs_cuda
def test_simulated_pp_relay_parity_and_last_stage_zero_alloc(tmp_path: Path):
    """4-stage PP (pass-through stage, reversed manifest order, bf16 early-stage
    weights) and early-stage covariance span probe match PP=1 bit-for-bit;
    last-stage-only taps allocate 0 CUDA bytes, 0 taps, and 0 relay buffers on
    earlier stages."""
    pytest.importorskip("goodfire_inference")
    hidden, max_rows, dev = 16, 32, torch.device("cuda")
    g, mm = torch.Generator().manual_seed(123), {"type": "meanmax", "window": 4}

    def run_sim_pp(root: Path, specs, splits: list[tuple[int, int]], batch_sizes: tuple[int, ...]):
        manifest, _, _ = _write_manifest(root, specs)
        hooks = [sp[1] for sp in specs]
        full = _ShardedToyModel(splits[-1][1], 0, splits[-1][1], hidden).to(dev)
        pp1_pack = probe_loader.install_probe_inference(
            model=full, manifest_path=str(manifest), mmp_config=None, max_forward_rows=max_rows, device=dev,
        )
        stages = [_ShardedToyModel(splits[-1][1], lo, hi, hidden).to(dev) for lo, hi in splits]
        idx = [[i for i, h in enumerate(hooks) if h in resolve_local_taps(m, hooks)] for m in stages]
        packs, relays = zip(*(
            probe_loader.install_probe_stage(
                model=m, manifest_path=str(manifest), mmp_config=None, max_forward_rows=max_rows,
                device=dev, pp_rank=r, pp_size=len(splits), all_gather_stage_indices=lambda _l, _a=idx: _a,
            )
            for r, m in enumerate(stages)
        ))
        handlers = [_pp_handler(dev, rel) for rel in relays]
        recv = [IntermediateTensors({"hidden_states": torch.zeros((max_rows, hidden), device=dev)}) if r else None for r in range(len(splits))]
        for r in range(1, len(splits)):
            handlers[r].add_probe_buffer(recv[r], max_rows, packs[r])
        for n in batch_sizes:
            x = torch.randn(n, hidden, generator=g).to(dev)
            want_out, want_scores = full(x), pp1_pack.assemble(n).clone()
            cur, sent = x, None
            for r, stage in enumerate(stages):
                if r > 0:
                    for k_t, v_t in recv[r].tensors.items():
                        v_t[:n].copy_(sent[k_t][:n])
                    cur = recv[r]["hidden_states"][:n]
                cur = stage(cur)
                if r < len(splits) - 1:
                    sent = handlers[r].relay_probe_intermediates(recv[r][:n] if recv[r] is not None else None, IntermediateTensors({"hidden_states": cur}), n)[:n]
            torch.testing.assert_close(cur, want_out, rtol=0, atol=0)
            torch.testing.assert_close(packs[-1].assemble(n), want_scores, rtol=0, atol=0)
        return packs, relays

    # 1) 4-stage PP: reversed manifest order, bf16 early-stage weights, pass-through stage 1.
    specs_4 = [
        ("p_s3", "model.layers.7.self_attn@input", torch.randn(2, hidden, generator=g) * 0.2, torch.randn(2, generator=g) * 0.1, mm),
        ("p_s0_bf16", "model.layers.1", (torch.randn(3, hidden, generator=g) * 0.2).to(torch.bfloat16), torch.randn(3, generator=g) * 0.1, mm),
        ("p_s2", "model.layers.5.self_attn@input", torch.randn(1, hidden, generator=g) * 0.2, torch.randn(1, generator=g) * 0.1, mm),
        ("p_s0_b", "model.layers.0.self_attn@input", torch.randn(2, hidden, generator=g) * 0.2, torch.randn(2, generator=g) * 0.1, mm),
    ]
    packs4, relays4 = run_sim_pp(tmp_path, specs_4, [(0, 2), (2, 4), (4, 6), (6, 8)], (7, 13))
    assert all(p is None for p in packs4[:-1]) and packs4[-1] is not None
    assert relays4[1].local_sites == () and relays4[1].outbound_buffer is None

    # 2) Early-stage covariance span probe relays 2*d intermediate columns for 1 output.
    d = 8
    cov_agg = {
        "type": "covariance",
        "readout": torch.randn(2, d, d, generator=g) * 0.2,
        "bias": torch.randn(2, generator=g) * 0.1,
        "positive": [1],
        "span_patterns": {"opening": [1, 2], "closing": [3]},
    }
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    packs_c, relays_c = run_sim_pp(
        cov_dir,
        [("cov_early", "model.layers.0.self_attn@input", torch.randn(2 * d, hidden, generator=g) * 0.2, torch.randn(2 * d, generator=g) * 0.1, cov_agg)],
        [(0, 2), (2, 4)],
        (9,),
    )
    assert packs_c[0] is None and relays_c[0].outbound_width == 2 * d and packs_c[1].upstream_width == 2 * d

    # 3) Single-stage last-PP-only: stage 0 allocates 0 CUDA bytes, 0 taps, 0 fold state.
    late_dir = tmp_path / "late"
    late_dir.mkdir()
    late_m, _, _ = _write_manifest(late_dir, [("late", "model.layers.3.self_attn@input", torch.randn(2, hidden, generator=g), torch.randn(2, generator=g), mm)])
    s0, s1 = _ShardedToyModel(4, 0, 2, hidden).to(dev), _ShardedToyModel(4, 2, 4, hidden).to(dev)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(dev)
    p0, r0 = probe_loader.install_probe_stage(model=s0, manifest_path=str(late_m), mmp_config=None, max_forward_rows=16, device=dev, pp_rank=0, pp_size=2, all_gather_stage_indices=lambda _l: [[], [0]])
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(dev) == mem_before
    p1, r1 = probe_loader.install_probe_stage(model=s1, manifest_path=str(late_m), mmp_config=None, max_forward_rows=16, device=dev, pp_rank=1, pp_size=2, all_gather_stage_indices=lambda _l: [[], [0]])
    assert p0 is None and r0.local_sites == () and r0.outbound_width == 0 and p1 is not None and p1.upstream_width == 0
    out0 = _pp_handler(dev, r0).relay_probe_intermediates(None, IntermediateTensors({"hidden_states": torch.zeros(4, hidden, device=dev)}), 4)
    inter1 = IntermediateTensors({"hidden_states": torch.zeros(16, hidden, device=dev)})
    _pp_handler(dev, r1).add_probe_buffer(inter1, 16, p1)
    assert PP_PROBE_INTERMEDIATES_KEY not in out0.tensors and PP_PROBE_INTERMEDIATES_KEY not in inter1.tensors


# ---------------------------------------------------------------------------
# Live 2-GPU PP2 vs PP1 GPU parity tests
# ---------------------------------------------------------------------------

MODEL, HIDDEN_SIZE = "Qwen/Qwen3.5-0.8B", 1024
LONG_PROMPT = (
    "Summarize the most notable temperature trend from these sensor logs in one short sentence:\n"
    + "\n".join(f"Sensor {i:03d}: temp={20 + (i % 9)}C humidity={40 + (i % 15)}% ok" for i in range(110))
)


def _chat(server, prompt: str, probe_names: tuple[str, ...], *, stream: bool, return_probe_scores: bool = True) -> dict[str, Any]:
    resp = requests.post(
        server.url_for("v1/chat/completions"),
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 16, "stream": stream, "requested_monitors": [], "return_probe_scores": return_probe_scores},
        stream=stream, timeout=120,
    )
    resp.raise_for_status()
    if not stream:
        data = resp.json()
        mon = data["choices"][0]["message"]["monitoring"]
        return {
            "text": data["choices"][0]["message"]["content"], "usage": data["usage"],
            "scores": {k: v["values"] for k, v in mon["scores"].items()},
            "first_pos": {k: v["first_position"] for k, v in mon["scores"].items()},
        }
    scores: dict[str, dict[int, float]] = {k: {} for k in probe_names}
    text_parts: list[str] = []
    for raw_line in resp.iter_lines(decode_unicode=True):
        if not raw_line or not raw_line.startswith("data: "):
            continue
        payload = raw_line[len("data: ") :].strip()
        if payload == "[DONE]":
            break
        ch = json.loads(payload)
        if ch.get("choices"):
            delta = ch["choices"][0]["delta"]
            text_parts.append(delta.get("content") or "")
            for k, entry in delta["monitoring"].get("scores", {}).items():
                for i, v in enumerate(entry["values"]):
                    scores[k][entry["first_position"] + i] = v
    return {"text": "".join(text_parts), "scores": {k: [scores[k][p] for p in sorted(scores[k])] for k in probe_names}}


def _assert_scores_close(got: dict[str, list[float]], want: dict[str, list[float]], *, atol: float = 1e-3, rtol: float = 1e-3) -> None:
    assert set(got) == set(want)
    for name in want:
        assert len(got[name]) == len(want[name]) and all(math.isfinite(v) for v in got[name]), name
        torch.testing.assert_close(torch.tensor(got[name], dtype=torch.float32), torch.tensor(want[name], dtype=torch.float32), rtol=rtol, atol=atol, equal_nan=True)


def _run_pp1_vs_pp2(root: Path, specs, *, enforce_eager: bool, check_cache_and_stream: bool = False) -> None:
    pytest.importorskip("goodfire_inference")
    if not current_platform.is_cuda() or torch.cuda.device_count() < 2:
        pytest.skip("Live PP2 parity tests require >= 2 CUDA GPUs")
    from tests.utils import RemoteOpenAIServer

    manifest, mmp_cfg, names = _write_manifest(root, specs, with_mmp=True)
    assert mmp_cfg is not None
    base = [
        "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--gpu-memory-utilization", "0.6",
        "--enable-prompt-tokens-details", "--probe-manifest", str(manifest), "--mmp-config", str(mmp_cfg),
    ]
    mode = ["--enforce-eager"] if enforce_eager else ["--compilation-config", '{"cudagraph_mode": "FULL_AND_PIECEWISE"}']
    env = {"VLLM_SERVER_DEV_MODE": "1"}

    with RemoteOpenAIServer(MODEL, [*base, "--pipeline-parallel-size", "1", *mode], env_dict=env) as pp1:
        pp1_cold = _chat(pp1, LONG_PROMPT, names, stream=False)
        if check_cache_and_stream:
            pp1_warm = _chat(pp1, LONG_PROMPT, names, stream=False)
            pp1_cached = (pp1_warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            assert pp1_cached > 0

    with RemoteOpenAIServer(MODEL, [*base, "--pipeline-parallel-size", "2", *mode], env_dict=env) as pp2:
        pp2_cold = _chat(pp2, LONG_PROMPT, names, stream=False)
        assert pp2_cold["text"] == pp1_cold["text"]
        _assert_scores_close(pp2_cold["scores"], pp1_cold["scores"])
        if not check_cache_and_stream:
            return
        pp2_warm = _chat(pp2, LONG_PROMPT, names, stream=False)
        cached = (pp2_warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert cached == pp1_cached and cached > 0
        _assert_scores_close({k: v[:cached] for k, v in pp2_warm["scores"].items()}, {k: v[:cached] for k, v in pp2_cold["scores"].items()}, atol=0.0, rtol=0.0)
        assert pp2_warm["text"] == pp1_warm["text"]
        _assert_scores_close(pp2_warm["scores"], pp1_warm["scores"])
        pp2_stream = _chat(pp2, LONG_PROMPT, names, stream=True)
        assert pp2_stream["text"] == pp2_warm["text"]
        _assert_scores_close(pp2_stream["scores"], pp2_warm["scores"])
        prompt_n = pp2_cold["usage"]["prompt_tokens"]
        pp2_out = _chat(pp2, LONG_PROMPT, names, stream=False, return_probe_scores=False)
        for name in names:
            assert pp2_out["first_pos"][name] == prompt_n and len(pp2_out["scores"][name]) == pp2_out["usage"]["completion_tokens"] - 1


@pytest.mark.parametrize(
    "case, hook, enforce_eager",
    [
        ("stage0_eager", "model.layers.3.self_attn@input", True),
        ("stage0_cudagraph", "model.layers.3.self_attn@input", False),
        ("stage1_cudagraph", "model.layers.15.self_attn@input", False),
    ],
)
def test_live_pp2_vs_pp1_single_stage(tmp_path: Path, case: str, hook: str, enforce_eager: bool):
    """Single-stage tap parity on stage 0 (eager + CUDA graph) and stage 1 (CUDA graph)."""
    g = torch.Generator().manual_seed(2026)
    w, b = torch.randn(1, HIDDEN_SIZE, generator=g) * 0.05, torch.zeros(1)
    case_dir = tmp_path / case
    case_dir.mkdir()
    _run_pp1_vs_pp2(case_dir, [("p_mm1", hook, w, b, {"type": "meanmax", "window": 1}), ("p_mm4", hook, w, b, {"type": "meanmax", "window": 4})], enforce_eager=enforce_eager)


@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "cudagraph"])
def test_live_pp2_vs_pp1_multistage(tmp_path: Path, enforce_eager: bool):
    """Reversed multi-stage taps (stage 1 + stage 0 + boundary/last layer outputs)
    with eager + FULL_AND_PIECEWISE CUDA graphs, streaming, prefix caching, and output-only."""
    g = torch.Generator().manual_seed(99)
    w, b = lambda: torch.randn(1, HIDDEN_SIZE, generator=g) * 0.05, lambda: torch.zeros(1)  # noqa: E731
    mm1, s0_w, s0_b = {"type": "meanmax", "window": 1}, w(), b()
    specs = [
        ("s1_attn", "model.layers.15.self_attn@input", w(), b(), mm1),
        ("s0_mm1", "model.layers.3.self_attn@input", s0_w, s0_b, mm1),
        ("s0_mm4", "model.layers.3.self_attn@input", s0_w, s0_b, {"type": "meanmax", "window": 4}),
        ("s0_out", "model.layers.3", w(), b(), mm1),
        ("boundary_out", "model.layers.11", w(), b(), mm1),
        ("last_out", "model.layers.23", w(), b(), mm1),
    ]
    _run_pp1_vs_pp2(tmp_path, specs, enforce_eager=enforce_eager, check_cache_and_stream=True)
