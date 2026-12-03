# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA parity tests for Prefill/Decode (PD) disaggregation probe monitoring."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.probes.checks import check_probe_config
from vllm.probes.offload import attach_probe_rows, unsupported_offload_reason
from vllm.probes.pd import (
    PD_PROBE_KEY,
    PDStreamMonitor,
    attach_exported_probe_handoff,
    get_decode_probe_handoff,
    needs_pd_prompt_scores,
    pack_probe_state,
    pd_non_stream_monitoring,
    probe_pd_export_target,
    sanitize_kv_transfer_params,
    should_force_pd_recompute,
    should_recompute_pd_local_hit,
    take_probe_pd_handoff,
    unpack_probe_state,
)
from vllm.probes.rows import RequestProbeRows
from vllm.probes.runtime import ProbeHostStep, ProbeRuntime, ProbeStep


def _kv(connector: str, **extra):
    return SimpleNamespace(kv_connector=connector, kv_connector_extra_config=extra)


def _vllm_cfg(kv):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        observability_config=SimpleNamespace(probe_manifest="/probes/probes.toml", mmp_config=None),
        speculative_config=None,
        kv_transfer_config=kv,
    )


@pytest.mark.parametrize(
    "kv",
    [
        _kv("NixlConnector"), _kv("NixlPullConnector"), _kv("NixlPushConnector"),
        _kv("MooncakeConnector"), _kv("MoRIIOConnector"),
        _kv("LMCacheConnectorV1"), _kv("LMCacheConnector"),
        _kv("MultiConnector", connectors=[{"kv_connector": "NixlConnector"}, {"kv_connector": "OffloadingConnector"}]),
    ],
)
def test_pd_connectors_allowed_by_checks(kv):
    assert unsupported_offload_reason(kv) is None
    check_probe_config(_vllm_cfg(kv))


@pytest.mark.parametrize(
    "connector",
    [
        "SimpleCPUOffloadConnector", "LMCacheMPConnector", "MooncakeStoreConnector",
        "UMBPStoreConnector", "FlexKVConnectorV1", "HF3FSKVConnector", "HiSparseConnector",
    ],
)
def test_non_pd_external_kv_connectors_refused(connector):
    reason = unsupported_offload_reason(_kv(connector))
    assert reason is not None and connector in reason
    with pytest.raises(ValueError, match="not supported with"):
        check_probe_config(_vllm_cfg(_kv(connector)))


def test_attach_probe_rows_pd_noop_and_multi_forwarding(monkeypatch):
    seen = []

    class _OffloadChild:
        def set_probe_rows(self, rows, ckpts):
            seen.append((rows, ckpts))

    class _PdConn:
        pass

    class _Multi:
        sub_connectors = [_PdConn(), _OffloadChild()]

    monkeypatch.setattr("vllm.distributed.kv_transfer.has_kv_transfer_group", lambda: True)
    rows, ckpts = torch.zeros(4, 2, dtype=torch.int32), torch.zeros(2, 4, dtype=torch.int32)
    monkeypatch.setattr("vllm.distributed.kv_transfer.get_kv_transfer_group", lambda: _PdConn())
    attach_probe_rows(rows, ckpts)
    assert seen == []
    monkeypatch.setattr("vllm.distributed.kv_transfer.get_kv_transfer_group", lambda: _Multi())
    attach_probe_rows(rows, ckpts)
    assert seen == [(rows, ckpts)]


def test_pack_unpack_roundtrip_and_fail_closed():
    state = np.random.default_rng(7).standard_normal(45_848).astype(np.float32)
    packed = pack_probe_state(state, checkpoint_hash="sha256:abc", prefix_len=31, last_token_id=99, prompt_tokens=32)
    assert (packed["hash"], packed["prefix_len"], packed["last_token_id"], packed["prompt_tokens"]) == ("sha256:abc", 31, 99, 32)
    assert base64.b64decode(packed["state_b64"], validate=True) == state.astype("<f4").tobytes()
    restored = unpack_probe_state(packed, expected_hash="sha256:abc", expected_prefix_len=31, expected_last_token_id=99, state_width=45_848)
    assert restored is not None
    np.testing.assert_array_equal(restored, state)

    empty = pack_probe_state(None, checkpoint_hash="sha256:abc", prefix_len=0, last_token_id=-1, prompt_tokens=1)
    assert empty["state_b64"] == ""
    assert unpack_probe_state(empty, expected_hash="sha256:abc", expected_prefix_len=0, expected_last_token_id=None, state_width=512) is None

    small = pack_probe_state(np.arange(8, dtype=np.float32), checkpoint_hash="h1", prefix_len=16, last_token_id=42, prompt_tokens=17)
    base = dict(expected_hash="h1", expected_prefix_len=16, expected_last_token_id=42, state_width=8)
    for payload, overrides, pattern in [
        (small, {"expected_hash": "h2"}, "hash mismatch"),
        (small, {"expected_prefix_len": 15}, "prefix_len mismatch"),
        (small, {"expected_last_token_id": 43}, "last_token_id mismatch"),
        (small, {"state_width": 16}, "state size mismatch"),
        ({**small, "state_b64": "!!!not-base64!!!"}, {}, "corrupt state_b64"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            unpack_probe_state(payload, **{**base, **overrides})


def test_scheduler_pd_helpers_recompute_policy_and_sanitize():
    # Aligned end-of-prefill checkpoint or post-prefill block survives; intermediate externally pulled block recomputes.
    assert not should_force_pd_recompute(num_local_computed_tokens=32, pd_prefix_len=32, ckpt_stride=16)
    assert should_force_pd_recompute(num_local_computed_tokens=16, pd_prefix_len=32, ckpt_stride=16)
    assert should_force_pd_recompute(num_local_computed_tokens=16, pd_prefix_len=31, ckpt_stride=16)
    assert not should_force_pd_recompute(num_local_computed_tokens=48, pd_prefix_len=31, ckpt_stride=16)
    assert not should_force_pd_recompute(num_local_computed_tokens=0, pd_prefix_len=31, ckpt_stride=16)

    # Guard protects both preemption and load_failed (whenever handoff is None), skipped while handoff is pending.
    req = SimpleNamespace(pd_probe_handoff={"prefix_len": 31}, pd_probe_prefix_len=31, skip_reading_external_kv=False)
    assert not should_recompute_pd_local_hit(req, 16, has_probes=True, has_mamba_layers=False, ckpt_stride=16)
    assert take_probe_pd_handoff(req) == {"prefix_len": 31} and req.pd_probe_handoff is None
    assert should_recompute_pd_local_hit(req, 16, has_probes=True, has_mamba_layers=False, ckpt_stride=16)
    assert not should_recompute_pd_local_hit(req, 16, has_probes=True, has_mamba_layers=True, ckpt_stride=16)

    # skip_reading_external_kv drops the PD handoff instead of mismatching Decode's local prefix_len.
    req_skip = SimpleNamespace(pd_probe_handoff={"prefix_len": 31}, skip_reading_external_kv=True)
    assert take_probe_pd_handoff(req_skip) is None and req_skip.pd_probe_handoff is None

    # Export targets & non-mutating attach (cleared on abort).
    assert probe_pd_export_target(SimpleNamespace(kv_transfer_params={"do_remote_decode": True}, num_prompt_tokens=10)) == 9
    assert probe_pd_export_target(SimpleNamespace(kv_transfer_params={"do_remote_decode": True, "_p_side_truncated": True}, num_prompt_tokens=9)) == 9
    assert probe_pd_export_target(SimpleNamespace(kv_transfer_params={"do_remote_prefill": True}, num_prompt_tokens=10)) is None

    p_req = SimpleNamespace(_exported_probe_handoff={"hash": "h"})
    orig_kv = {"remote_engine_id": "p0"}
    out_kv = attach_exported_probe_handoff(p_req, orig_kv, finished_ok=True)
    assert out_kv == {"remote_engine_id": "p0", PD_PROBE_KEY: {"hash": "h"}} and PD_PROBE_KEY not in orig_kv and p_req._exported_probe_handoff is None
    aborted_req = SimpleNamespace(_exported_probe_handoff={"hash": "h"})
    assert attach_exported_probe_handoff(aborted_req, orig_kv, finished_ok=False) is orig_kv and aborted_req._exported_probe_handoff is None

    # Decode handoff requires do_remote_prefill and not do_remote_decode; sanitize strips client-visible responses.
    handoff = {"hash": "h", "prompt_tokens": 8}
    assert get_decode_probe_handoff({"do_remote_prefill": True, PD_PROBE_KEY: handoff}) == handoff
    assert get_decode_probe_handoff({PD_PROBE_KEY: handoff}) is None
    assert get_decode_probe_handoff({"do_remote_decode": True, PD_PROBE_KEY: handoff}) is None
    kv = {"remote_engine_id": "p0", PD_PROBE_KEY: handoff}
    assert sanitize_kv_transfer_params(kv, keep_probe_handoff=True) is kv
    assert sanitize_kv_transfer_params(kv, keep_probe_handoff=False) == {"remote_engine_id": "p0"}
    assert sanitize_kv_transfer_params({PD_PROBE_KEY: handoff}, keep_probe_handoff=False) is None


def _dummy_runtime(state_width: int = 4, block_size: int = 4) -> ProbeRuntime:
    probe_set = SimpleNamespace(output_width=2, state_width=state_width, initial_state=lambda n: torch.zeros(n, state_width, dtype=torch.float32))
    pack = SimpleNamespace(probe_set=probe_set, identity=SimpleNamespace(checkpoint_hash="ckpt-hash", names=("p0", "p1")))
    return ProbeRuntime(pack=pack, max_num_reqs=4, num_slots=32, block_size=block_size, kv_group_id=0, device=torch.device("cpu"))


def test_runtime_add_request_restores_state_and_writes_aligned_ckpt():
    rt = _dummy_runtime()
    assert rt._pd_state_pin is None  # lazy allocation
    state = np.array([1.5, -2.0, 3.25, 0.5], dtype=np.float32)
    tokens = [10, 11, 12, 13, 14, 15, 16, 77, 88]

    # Aligned prefix_len=8 -> restores state and writes checkpoint to block 3.
    handoff_8 = pack_probe_state(state, checkpoint_hash="ckpt-hash", prefix_len=8, last_token_id=77, prompt_tokens=9)
    rt.add_request(req_index=1, wants_rows=True, wants_prompt_rows=False, num_computed_tokens=8, token_ids=tokens, block_ids=[2, 3, 4], pd_handoff=handoff_8)
    assert rt._pending_loads == [] and int(rt._slot_lengths[1]) == 8
    np.testing.assert_array_equal(rt._state[1].numpy(), state)
    loaded = rt.checkpoint_pool.load(slots=torch.tensor([3]), expected_prefix_lens=torch.tensor([8]), expected_last_token_ids=torch.tensor([77]))
    np.testing.assert_array_equal(loaded[0].numpy(), state)

    # Unaligned prefix_len=7 -> restores state, does NOT write partial block 5.
    handoff_7 = pack_probe_state(state * 2, checkpoint_hash="ckpt-hash", prefix_len=7, last_token_id=16, prompt_tokens=8)
    rt.add_request(req_index=2, wants_rows=True, wants_prompt_rows=False, num_computed_tokens=7, token_ids=tokens[:8], block_ids=[4, 5], pd_handoff=handoff_7)
    assert int(rt._slot_lengths[2]) == 7 and tuple(rt.checkpoint_pool._guards[5].tolist()) == (-1, -1)
    np.testing.assert_array_equal(rt._state[2].numpy(), state * 2)

    # Hash mismatch fails closed.
    with pytest.raises(ValueError, match="hash mismatch"):
        rt.add_request(req_index=3, wants_rows=False, num_computed_tokens=8, token_ids=tokens, block_ids=[2, 3, 4], pd_handoff={**handoff_8, "hash": "wrong"})


@pytest.mark.parametrize("truncated", [False, True], ids=["full_prefill", "truncated_tail"])
def test_mmp_pd_stream_and_non_stream_parity(truncated: bool):
    mmp = pytest.importorskip("goodfire_inference.mmp")
    col = lambda vs: np.asarray(vs, dtype=np.float32).reshape(-1, 1)  # noqa: E731
    names = ("harm",)
    probes = (mmp.PlatformProbe("harm", "mon_harm", 1),)
    monitors = (
        mmp.MonitorConfig(name="m_prompt", return_when="always", event_threshold=1.0, probe="harm", on="prompt", repeat="always"),
        mmp.MonitorConfig(name="m_once_p", return_when="always", event_threshold=1.0, probe="harm", on="both", repeat="once"),
        mmp.MonitorConfig(name="m_once_tail", return_when="always", event_threshold=2.0, probe="harm", on="both", repeat="once"),
        mmp.MonitorConfig(name="m_once_out", return_when="always", event_threshold=5.0, probe="harm", on="both", repeat="once"),
        mmp.MonitorConfig(name="m_always", return_when="always", event_threshold=1.0, probe="harm", on="both", repeat="always"),
        mmp.MonitorConfig(name="m_end", return_when="always", event_threshold=2.0, probe="harm", on="output", read="end"),
    )
    prompt_vals = [0.2, 1.8, 2.4]
    p_len = 2 if truncated else 3
    p_scores = col(prompt_vals[:p_len])
    tail_scores = col(prompt_vals[p_len:]) if truncated else None
    out_steps = [(1, None, False), (1, col([3.0]), False), (1, col([6.0]), False), (1, col([2.5]), True)]
    all_out = col([3.0, 6.0, 2.5])
    base_handoff = {"hash": "h", "prefix_len": 2, "last_token_id": 1, "state_b64": "", "prompt_tokens": p_len}

    # Prompt-score gate on Decode: only requests prompt scores when Prefill was truncated.
    d_kv_probe = {"do_remote_prefill": True, PD_PROBE_KEY: base_handoff}
    assert needs_pd_prompt_scores(monitors, d_kv_probe, prompt_len=3, return_probe_scores=True) is truncated
    assert needs_pd_prompt_scores(monitors, {"do_remote_decode": True}, prompt_len=3, return_probe_scores=False) is True

    # 1. Non-streaming parity (Prefill export -> Decode merge & tail prepend).
    u_ns = mmp.non_stream_monitoring(monitors, probes, prompt_rows=True, prompt_scores=True, probe_scores=all_out, prompt_probe_scores=col(prompt_vals), prompt_tokens=3, probe_names=names)
    p_mon, p_kv = pd_non_stream_monitoring(
        monitors, probes, request_kv_transfer_params={"do_remote_decode": True},
        response_kv_transfer_params={"do_remote_prefill": True, PD_PROBE_KEY: base_handoff},
        return_probe_scores=True, probe_scores=None, prompt_probe_scores=p_scores, prompt_tokens=3, aborted=False, probe_names=names,
    )
    d_mon, _ = pd_non_stream_monitoring(
        monitors, probes, request_kv_transfer_params=p_kv, response_kv_transfer_params=None,
        return_probe_scores=True, probe_scores=all_out, prompt_probe_scores=tail_scores, prompt_tokens=3, aborted=False, probe_names=names,
    )
    assert d_mon["events"] == u_ns["events"]
    assert p_mon["scores"]["harm"]["first_position"] == 0
    assert d_mon["scores"]["harm"]["first_position"] == p_len
    assert p_mon["scores"]["harm"]["values"] + d_mon["scores"]["harm"]["values"] == u_ns["scores"]["harm"]["values"]

    # 2. Streaming parity (Prefill PDStreamMonitor -> Decode PDStreamMonitor chunk-by-chunk).
    p_sm = PDStreamMonitor(monitors, probes, kv_transfer_params={"do_remote_decode": True}, return_probe_scores=True, probe_names=names)
    p_res = SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=[99], probe_scores=None, finish_reason="length")],
        prompt_probe_scores=p_scores,
        kv_transfer_params={"do_remote_prefill": True, PD_PROBE_KEY: dict(base_handoff)},
    )
    p_role, _ = p_sm.step(p_res, 3)
    u_cm = mmp.ChoiceMonitor(monitors, probes, prompt_rows=True, prompt_scores=True, probe_names=names)
    d_sm = PDStreamMonitor(monitors, probes, kv_transfer_params=p_res.kv_transfer_params, return_probe_scores=True, probe_names=names)
    for step_idx, (n_toks, scores, fin) in enumerate(out_steps):
        u_role, u_seg = u_cm.step(new_tokens=n_toks, probe_scores=scores, prompt_probe_scores=col(prompt_vals) if step_idx == 0 else None, prompt_tokens=3, finished=fin)
        d_res = SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[0] * n_toks, probe_scores=scores, finish_reason="stop" if fin else None)],
            prompt_probe_scores=tail_scores if step_idx == 0 else None,
            kv_transfer_params=None,
        )
        d_role, d_seg = d_sm.step(d_res, 3)
        if step_idx == 0:
            assert d_role is not None and u_role is not None and p_role is not None
            assert d_role.get("events") == u_role.get("events")
            d_tail = d_role.get("scores", {}).get("harm", {}).get("values", [])
            assert p_role["scores"]["harm"]["values"] + d_tail == u_role["scores"]["harm"]["values"]
        else:
            assert d_role is None and u_role is None
        assert d_seg == u_seg


def test_request_probe_rows_prompt_offset_for_truncated_pd():
    rows = RequestProbeRows(prompt_len=5, return_prompt_rows=True, prompt_offset=4)
    rows.file([(4, np.array([[0.9]], dtype=np.float32)), (5, np.array([[1.1]], dtype=np.float32))])
    out, prompt = rows.take(num_output_tokens=2, finished=True)
    np.testing.assert_allclose(out, np.array([[1.1]], dtype=np.float32))
    np.testing.assert_allclose(prompt, np.array([[0.9]], dtype=np.float32))


def test_pd_array_scores_and_reduced_prompt_prefill():
    mmp = pytest.importorskip("goodfire_inference.mmp")
    probes = (mmp.PlatformProbe("harm", "mon_harm", 1),)
    monitors = (mmp.MonitorConfig(name="m_p", return_when="always", event_threshold=1.0, probe="harm", on="both"),)
    names = ("harm",)
    base = {"hash": "h", "prefix_len": 2, "last_token_id": 1, "state_b64": "", "prompt_tokens": 2}
    # Prefill evaluates [1, P] reduced prompt directly; Decode evaluates truncated [1, P] tail + [N, P] output.
    _, p_kv = pd_non_stream_monitoring(
        monitors, probes, request_kv_transfer_params={"do_remote_decode": True},
        response_kv_transfer_params={"do_remote_prefill": True, PD_PROBE_KEY: base},
        return_probe_scores=False, probe_scores=None,
        prompt_probe_scores=np.array([[1.8]], dtype=np.float32), prompt_tokens=3,
        aborted=False, probe_names=names, prompt_reduced=True,
    )
    assert p_kv is not None and p_kv[PD_PROBE_KEY]["prompt_events"]["m_p"] == pytest.approx(1.8)
    d_mon, _ = pd_non_stream_monitoring(
        monitors, probes, request_kv_transfer_params=p_kv, response_kv_transfer_params=None,
        return_probe_scores=False, probe_scores=np.array([[0.5], [2.5]], dtype=np.float32),
        prompt_probe_scores=np.array([[2.1]], dtype=np.float32), prompt_tokens=3,
        aborted=False, probe_names=names, prompt_reduced=True,
    )
    assert d_mon["events"]["m_p"] == pytest.approx(2.5)
    assert d_mon["scores"]["harm"] == {"first_position": 3, "values": [pytest.approx(0.5), pytest.approx(2.5)]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("export_prefix, truncated", [(9, False), (10, True)], ids=["mid_fold_L-1", "post_fold_truncated"])
def test_cuda_prefill_export_and_decode_restore_parity(export_prefix: int, truncated: bool):
    gi = pytest.importorskip("goodfire_inference")
    dev, h, p, block_size = torch.device("cuda"), 32, 2, 4
    g = torch.Generator().manual_seed(3)
    probe = gi.Probe.from_checkpoint({"weight": torch.randn(p, h, generator=g), "bias": torch.randn(p, generator=g), "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}}, dev)
    probe_set = gi.ProbeSet([probe])
    hidden, ids = torch.randn(14, h, device=dev), torch.arange(100, 114, dtype=torch.int32, device=dev)
    inter = gi.score_linear_probe(hidden, probe.weight, probe.bias)
    ref_out, _, _ = gi.probe_fold_continual_prefill(probe_set, inter, ids, torch.tensor([0, 14], dtype=torch.int32, device=dev), probe_set.initial_state(1))

    def _make_rt():
        buf = torch.zeros(32, p, device=dev)
        pack = SimpleNamespace(probe_set=probe_set, identity=gi.ProbeIdentity(checkpoint_hash="pd-h", names=("a", "b")), assemble=lambda n: buf[:n])
        return buf, ProbeRuntime(pack=pack, max_num_reqs=4, num_slots=64, block_size=block_size, kv_group_id=0, device=dev)

    def _batch(n: int, start: int, tok_ids: torch.Tensor, has_prefill: bool):
        return SimpleNamespace(
            num_draft_tokens=0, num_reqs=1, num_tokens=n, req_ids=["r0"],
            idx_mapping_np=np.array([0]), idx_mapping=torch.tensor([0], device=dev),
            query_start_loc=torch.tensor([0, n], dtype=torch.int32, device=dev),
            query_start_loc_np=np.array([0, n], dtype=np.int32),
            num_computed_tokens_np=np.array([start], dtype=np.int32),
            input_ids=tok_ids, has_prefill=has_prefill,
        )

    # Prefill runs prompt 0..9 (L=10) and exports state at export_prefix (9 or 10).
    p_buf, p_rt = _make_rt()
    p_rt.add_request(req_index=0, wants_rows=True, wants_prompt_rows=True, num_computed_tokens=0, token_ids=ids[:10].tolist(), block_ids=[1, 2, 3], pd_export_prefix_len=export_prefix)
    p_buf[:10].copy_(inter[:10])
    p_step = p_rt.process(_batch(10, 0, ids[:10], True), torch.arange(4, 14, dtype=torch.int64, device=dev).unsqueeze(0), torch.zeros(4, dtype=torch.int64, device=dev))
    p_host = ProbeHostStep(p_step)
    torch.cuda.synchronize()
    handoff = p_host.pd_handoffs("pd-h")["r0"]
    assert handoff["prefix_len"] == export_prefix and handoff["last_token_id"] == int(ids[export_prefix - 1])

    # Decode restores handoff at num_computed_tokens=export_prefix and folds remaining tokens via decode-only fast path.
    d_buf, d_rt = _make_rt()
    d_rt.add_request(req_index=0, wants_rows=True, wants_prompt_rows=truncated, num_computed_tokens=export_prefix, token_ids=ids[:11].tolist(), block_ids=[1, 2, 3, 4], pd_handoff=handoff)
    got_rows = []
    for pos in range(export_prefix, 14):
        d_buf[:1].copy_(inter[pos : pos + 1])
        d_step = d_rt.process(
            _batch(1, pos, ids[pos : pos + 1], pos == export_prefix),
            torch.tensor([[4 + pos]], dtype=torch.int64, device=dev),
            torch.tensor([pos, 0, 0, 0], dtype=torch.int64, device=dev),
        )
        got_rows.append(d_step.aggregated[0].clone())
    torch.cuda.synchronize()
    torch.testing.assert_close(torch.stack(got_rows), ref_out[export_prefix:14], rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_pd_host_step_zero_sync_and_pinned():
    dev = torch.device("cuda")
    state = torch.randn(45_848, dtype=torch.float32, device=dev)
    step = ProbeStep(
        req_ids=["r0"],
        start_positions=torch.tensor([0], dtype=torch.int64, device=dev),
        query_start_loc=np.array([0, 4], dtype=np.int64),
        aggregated=torch.randn(4, 2, dtype=torch.float32, device=dev),
        prompt_gathers={"r0": torch.randn(1, 2, dtype=torch.float32, device=dev)},
        prompt_gather_lens={"r0": 8},
        wanted=[True],
        commit_lens=torch.tensor([4], dtype=torch.int64, device=dev),
        reduced_prompt_meta={"r0": (8, 4, 0)},
        reduced_prompt_rows=torch.randn(1, 2, dtype=torch.float32, device=dev),
        unreduced_slices={"r0": (0, 1, 4)},
        unreduced_rows=torch.randn(1, 2, dtype=torch.float32, device=dev),
        pd_exports={"r0": (11, 77, 12, state)},
    )
    ProbeHostStep(step)  # warm CachingHostAllocator
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        host = ProbeHostStep(step)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert host.start_positions.is_pinned()
    assert host.commit_lens is not None and host.commit_lens.is_pinned()
    assert host.prompt_gathers["r0"].is_pinned()
    assert host._reduced_rows is not None and host._reduced_rows.is_pinned()
    assert host.aggregated.is_pinned()
    assert host.pd_export_states is not None and host.pd_export_states.is_pinned()
    torch.cuda.synchronize()
    handoff = host.pd_handoffs("pd-h")["r0"]
    restored = unpack_probe_state(handoff, expected_hash="pd-h", expected_prefix_len=11, expected_last_token_id=77, state_width=45_848)
    np.testing.assert_array_equal(restored, state.cpu().numpy())
