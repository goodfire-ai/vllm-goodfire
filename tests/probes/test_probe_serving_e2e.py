# SPDX-License-Identifier: Apache-2.0
"""Live 1-GPU E2E tests of probe monitoring via `vllm serve` (RemoteOpenAIServer):
--probe-manifest + --mmp-config, GET /monitors, streaming vs non-streaming score
parity, refold invariance, prefix cache hit parity, and OffloadingConnector
host + filesystem reload parity."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
import requests
import torch

from tests.utils import RemoteOpenAIServer, single_gpu_only
from vllm.platforms import current_platform

pytest.importorskip("goodfire_inference")
if not current_platform.is_cuda():
    pytest.skip("Probe taps require CUDA", allow_module_level=True)

MODEL = "Qwen/Qwen3.5-0.8B"
HIDDEN_SIZE = 1024
MEANMAX_WINDOW = 4
PROBE_NAMES = ("mm1", "mm4", "cov", "layer_out", "alert_hi", "alert_lo")
_OFFLOAD_SYNC_TIMEOUT = 60

# Long enough to cross Qwen3.5-0.8B's hybrid block size (544 / 576 tokens) twice.
LONG_PROMPT = (
    "Summarize the most notable temperature trend from these sensor logs in one "
    "short sentence:\n"
    + "\n".join(
        f"Sensor {i:03d}: temp={20 + (i % 9)}C humidity={40 + (i % 15)}% ok"
        for i in range(110)
    )
)


def _write_probe_artifacts(root: Path) -> tuple[Path, Path]:
    """Write deterministic format_version=2 probes, probes.toml, and mmp.toml."""
    g = torch.Generator().manual_seed(42)
    base_w = torch.randn(1, HIDDEN_SIZE, generator=g) * 0.05
    base_b = torch.zeros(1)
    layer_w = torch.randn(1, HIDDEN_SIZE, generator=g) * 0.05
    layer_b = torch.zeros(1)
    zero_w = torch.zeros(1, HIDDEN_SIZE)
    cov_d = 8
    cov_w = torch.randn(2 * cov_d, HIDDEN_SIZE, generator=g) * 0.05
    cov_b = torch.zeros(2 * cov_d)

    attn_hook = "model.layers.3.self_attn@input"
    mm1_agg = {"type": "meanmax", "window": 1}
    cov_agg = {
        "type": "covariance",
        "readout": torch.randn(2, cov_d, cov_d, generator=g) * 0.1,
        "bias": torch.zeros(2),
        "positive": [1],
        "span_patterns": {"opening": [25], "closing": [198]},
    }
    probes = [
        ("mm1", attn_hook, base_w, base_b, mm1_agg),
        (
            "mm4",
            attn_hook,
            base_w,
            base_b,
            {"type": "meanmax", "window": MEANMAX_WINDOW},
        ),
        ("cov", attn_hook, cov_w, cov_b, cov_agg),
        ("layer_out", "model.layers.3", layer_w, layer_b, mm1_agg),
        ("alert_hi", attn_hook, zero_w, torch.tensor([10.0]), mm1_agg),
        ("alert_lo", attn_hook, zero_w, torch.tensor([-10.0]), mm1_agg),
    ]
    manifest_lines: list[str] = []
    for name, hook, weight, bias, agg in probes:
        fname = f"{name}.probe.pt"
        torch.save(
            {
                "format_version": 2,
                "serving": {"weight": weight, "bias": bias, "aggregation": agg},
            },
            root / fname,
        )
        manifest_lines.append(
            f'[[probes]]\nname = "{name}"\npath = "{fname}"\nhook_path = "{hook}"\n'
        )
    manifest = root / "probes.toml"
    manifest.write_text("\n".join(manifest_lines), encoding="utf-8")

    mmp_lines = ["[mmp]", "version = 1", ""]
    for name in PROBE_NAMES:
        mmp_lines.extend(
            [f"[mmp.probes.{name}]", f'monitor_id = "mon_{name}"', "version = 1", ""]
        )
    mmp_lines.extend(
        [
            "[mmp.monitors.alert_hi]",
            'return_when = "on_request"',
            "event_threshold = 5.0",
            "[mmp.monitors.alert_hi.config]",
            'probe = "alert_hi"',
            'on = "both"',
            "",
            "[mmp.monitors.alert_lo]",
            'return_when = "on_request"',
            "event_threshold = 5.0",
            "[mmp.monitors.alert_lo.config]",
            'probe = "alert_lo"',
            'on = "output"',
            "",
        ]
    )
    mmp_cfg = root / "mmp_config.toml"
    mmp_cfg.write_text("\n".join(mmp_lines), encoding="utf-8")
    return manifest, mmp_cfg


def _to_tensor(values: list[float | None]) -> torch.Tensor:
    return torch.tensor(
        [float("nan") if v is None else v for v in values], dtype=torch.float32
    )


def _assert_meanmax_invariants(
    mm1: list[float | None], mm4: list[float | None], window: int
) -> None:
    assert len(mm1) == len(mm4) and len(mm1) >= window
    assert all(v is not None and math.isfinite(v) for v in mm1)
    assert all(v is not None and math.isfinite(v) for v in mm4)
    assert mm4[0] == pytest.approx(mm1[0], abs=1e-3)
    for i in range(len(mm1)):
        assert mm4[i] <= mm1[i] + 1e-3  # type: ignore[operator]
        if i > 0:
            assert mm1[i] >= mm1[i - 1] - 1e-5  # type: ignore[operator]
        if i >= window:
            assert mm4[i] >= mm4[i - 1] - 1e-5  # type: ignore[operator]


def _assert_scores_close(
    got: dict[str, list[float | None]],
    want: dict[str, list[float | None]],
    *,
    atol: float = 5e-2,
    rtol: float = 1e-2,
) -> None:
    assert set(got) == set(want)
    for name in want:
        assert len(got[name]) == len(want[name]), name
        torch.testing.assert_close(
            _to_tensor(got[name]),
            _to_tensor(want[name]),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )


def _assert_prefix_parity(
    got: dict[str, list[float | None]],
    cold: dict[str, list[float | None]],
    *,
    cached_n: int,
    prompt_n: int,
) -> None:
    """Cached prefix rows must be bit-exact; uncached prompt tail must match cold."""
    assert 0 < cached_n <= prompt_n
    _assert_scores_close(
        {k: v[:cached_n] for k, v in got.items()},
        {k: v[:cached_n] for k, v in cold.items()},
        atol=0.0,
        rtol=0.0,
    )
    if cached_n < prompt_n:
        _assert_scores_close(
            {k: v[cached_n:prompt_n] for k, v in got.items()},
            {k: v[cached_n:prompt_n] for k, v in cold.items()},
            atol=5e-2,
        )


def _chat(
    server: RemoteOpenAIServer,
    prompt: str,
    *,
    stream: bool,
    requested_monitors: list[str] | None = None,
    return_probe_scores: bool = True,
    max_tokens: int = 16,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
        "return_probe_scores": return_probe_scores,
        **(extra or {}),
    }
    if requested_monitors is not None:
        body["requested_monitors"] = requested_monitors
    resp = requests.post(
        server.url_for("v1/chat/completions"),
        json=body,
        stream=stream,
        timeout=120,
    )
    resp.raise_for_status()
    if not stream:
        data = resp.json()
        mon = data["choices"][0]["message"]["monitoring"]
        return {
            "text": data["choices"][0]["message"]["content"],
            "usage": data["usage"],
            "monitoring": mon,
            "scores": {k: v["values"] for k, v in mon["scores"].items()},
            "first_pos": {k: v["first_position"] for k, v in mon["scores"].items()},
            "events": mon.get("events", {}),
        }

    chunks: list[dict[str, Any]] = []
    for raw_line in resp.iter_lines(decode_unicode=True):
        if not raw_line or not raw_line.startswith("data: "):
            continue
        payload = raw_line[len("data: ") :].strip()
        if payload == "[DONE]":
            break
        chunks.append(json.loads(payload))

    text_parts: list[str] = []
    scores: dict[str, dict[int, float]] = {k: {} for k in PROBE_NAMES}
    events: dict[str, float] = {}
    prompt_token_count: int | None = None
    probes_wire: list[dict[str, Any]] | None = None
    for ch in chunks:
        if not ch.get("choices"):
            continue
        delta = ch["choices"][0]["delta"]
        if delta.get("content"):
            text_parts.append(delta["content"])
        assert "monitoring" in delta
        mon = delta["monitoring"]
        if "prompt_token_count" in mon:
            prompt_token_count = mon["prompt_token_count"]
            probes_wire = mon["probes"]
        for k, val in mon.get("events", {}).items():
            events[k] = max(events.get(k, val), val)
        for k, entry in mon.get("scores", {}).items():
            pos = entry["first_position"]
            for i, v in enumerate(entry["values"]):
                scores[k][pos + i] = v

    ordered = {k: [scores[k][p] for p in sorted(scores[k])] for k in PROBE_NAMES}
    return {
        "text": "".join(text_parts),
        "chunks": chunks,
        "prompt_token_count": prompt_token_count,
        "probes": probes_wire,
        "scores": ordered,
        "events": events,
    }


def _external_kv_tokens(base_url: str) -> float:
    resp = requests.get(f"{base_url}/metrics", timeout=30)
    resp.raise_for_status()
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in resp.text.splitlines()
        if line.startswith("vllm:prompt_tokens_by_source_total{")
        and 'source="external_kv_transfer"' in line
    )


def _reset_gpu_prefix_cache(base_url: str, *, reset_external: bool = False) -> None:
    deadline = time.monotonic() + _OFFLOAD_SYNC_TIMEOUT
    while True:
        resp = requests.post(
            f"{base_url}/reset_prefix_cache",
            params={"reset_external": str(reset_external).lower()},
            timeout=30,
        )
        resp.raise_for_status()
        if resp.json().get("success"):
            return
        assert time.monotonic() < deadline, "reset_prefix_cache timed out"
        requests.post(
            f"{base_url}/v1/completions",
            json={"model": MODEL, "prompt": "0", "max_tokens": 1, "temperature": 0},
            timeout=60,
        ).raise_for_status()


def _base_server_args(manifest: Path, mmp_cfg: Path) -> list[str]:
    return [
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.7",
        "--enable-prompt-tokens-details",
        "--probe-manifest",
        str(manifest),
        "--mmp-config",
        str(mmp_cfg),
    ]


@pytest.fixture(scope="module")
def probe_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _write_probe_artifacts(tmp_path_factory.mktemp("probes"))


@pytest.fixture(scope="class")
def mmp_server(probe_artifacts: tuple[Path, Path]):
    manifest, mmp_cfg = probe_artifacts
    with RemoteOpenAIServer(
        MODEL,
        _base_server_args(manifest, mmp_cfg),
        env_dict={"VLLM_SERVER_DEV_MODE": "1"},
    ) as server:
        yield server


class TestMmpServing:
    """Single-server live MMP tests (torn down before the offloading server starts)."""

    @single_gpu_only
    def test_monitors_endpoint_and_request_validation(
        self, mmp_server: RemoteOpenAIServer
    ):
        resp = requests.get(mmp_server.url_for("monitors"), timeout=30)
        assert resp.status_code == 200
        assert resp.json() == {"version": 1, "monitors": ["alert_hi", "alert_lo"]}

        for payload in (
            {"requested_monitors": ["alert_hi"], "n": 2},
            {"requested_monitors": ["nonexistent"]},
        ):
            bad = requests.post(
                mmp_server.url_for("v1/chat/completions"),
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    **payload,
                },
                timeout=30,
            )
            assert bad.status_code == 400, bad.text

    @single_gpu_only
    def test_streaming_non_streaming_and_prefix_cache_parity(
        self, mmp_server: RemoteOpenAIServer
    ):
        _reset_gpu_prefix_cache(mmp_server.url_root, reset_external=True)

        # 1. Cold non-streaming baseline
        cold = _chat(
            mmp_server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_hi", "alert_lo"],
            return_probe_scores=True,
        )
        prompt_n = cold["usage"]["prompt_tokens"]
        comp_n = cold["usage"]["completion_tokens"]
        assert cold["monitoring"]["prompt_token_count"] == prompt_n
        assert [p["name"] for p in cold["monitoring"]["probes"]] == list(PROBE_NAMES)
        assert cold["events"].get("alert_hi", 0.0) > 5.0
        assert "alert_lo" not in cold["events"]
        for name in PROBE_NAMES:
            assert cold["first_pos"][name] == 0
            assert len(cold["scores"][name]) == prompt_n + comp_n - 1
        assert all(math.isfinite(v) for v in cold["scores"]["layer_out"])
        assert any(v is not None and math.isfinite(v) for v in cold["scores"]["cov"])
        assert any(v is None for v in cold["scores"]["cov"])

        # Aggregation invariants: mm1 is cumulative max, mm4 <= mm1 everywhere.
        _assert_meanmax_invariants(
            cold["scores"]["mm1"], cold["scores"]["mm4"], MEANMAX_WINDOW
        )

        # 2. Warm prefix cache hit (non-streaming)
        warm = _chat(
            mmp_server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_hi", "alert_lo"],
            return_probe_scores=True,
        )
        cached = (warm["usage"].get("prompt_tokens_details") or {}).get(
            "cached_tokens", 0
        )
        assert cached > 0, f"expected GPU prefix cache hit, usage={warm['usage']}"
        _assert_prefix_parity(
            warm["scores"], cold["scores"], cached_n=cached, prompt_n=prompt_n
        )
        _assert_meanmax_invariants(
            warm["scores"]["mm1"], warm["scores"]["mm4"], MEANMAX_WINDOW
        )

        # 3. Streaming vs non-streaming parity (both hit GPU prefix cache)
        streamed = _chat(
            mmp_server,
            LONG_PROMPT,
            stream=True,
            requested_monitors=["alert_hi", "alert_lo"],
            return_probe_scores=True,
            extra={"return_token_ids": True},
        )
        assert streamed["prompt_token_count"] == prompt_n
        assert streamed["text"] == warm["text"]
        assert streamed["events"].get("alert_hi", 0.0) > 5.0
        assert "alert_lo" not in streamed["events"]
        choice_chunks = [c for c in streamed["chunks"] if c.get("choices")]
        assert choice_chunks[-1]["choices"][0]["delta"]["monitoring"] == {}
        _assert_scores_close(streamed["scores"], warm["scores"], atol=1e-3)

        # 4. Output-only scores when return_probe_scores=False
        out_only = _chat(
            mmp_server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_lo"],
            return_probe_scores=False,
        )
        for name in PROBE_NAMES:
            assert out_only["first_pos"][name] == prompt_n
            assert (
                len(out_only["scores"][name])
                == out_only["usage"]["completion_tokens"] - 1
            )


@single_gpu_only
def test_offloading_connector_host_and_fs_reload_parity(
    probe_artifacts: tuple[Path, Path], tmp_path: Path
):
    manifest, mmp_cfg = probe_artifacts
    fs_dir = tmp_path / "kv_fs"
    fs_dir.mkdir()
    kv_cfg = json.dumps(
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": 1 << 30,
                "secondary_tiers": [{"type": "fs", "root_dir": str(fs_dir)}],
            },
        }
    )
    args = [*_base_server_args(manifest, mmp_cfg), "--kv-transfer-config", kv_cfg]
    env = {"VLLM_SERVER_DEV_MODE": "1"}

    with RemoteOpenAIServer(MODEL, args, env_dict=env) as server:
        cold = _chat(
            server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_hi"],
            return_probe_scores=True,
        )
        prompt_n = cold["usage"]["prompt_tokens"]
        # Drop GPU prefix cache while keeping CPU + fs tiers.
        _reset_gpu_prefix_cache(server.url_root, reset_external=False)
        ext_before = _external_kv_tokens(server.url_root)
        host_ns = _chat(
            server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_hi"],
            return_probe_scores=True,
        )
        host_ext = int(_external_kv_tokens(server.url_root) - ext_before)
        assert host_ext > 0, "expected host offload reload"
        _assert_prefix_parity(
            host_ns["scores"], cold["scores"], cached_n=host_ext, prompt_n=prompt_n
        )

        _reset_gpu_prefix_cache(server.url_root, reset_external=False)
        host_stream = _chat(
            server,
            LONG_PROMPT,
            stream=True,
            requested_monitors=["alert_hi"],
            return_probe_scores=True,
        )
        assert host_stream["text"] == host_ns["text"]
        _assert_scores_close(host_stream["scores"], host_ns["scores"], atol=1e-3)

        # Wait for async fs tier flush before shutting down.
        deadline = time.monotonic() + _OFFLOAD_SYNC_TIMEOUT
        while not any(fs_dir.rglob("*.bin")):
            assert time.monotonic() < deadline, "fs tier did not flush .bin files"
            time.sleep(0.25)

    # Fresh server with empty GPU + empty CPU pool must reload from fs_dir.
    with RemoteOpenAIServer(MODEL, args, env_dict=env) as fresh_server:
        fs_ns = _chat(
            fresh_server,
            LONG_PROMPT,
            stream=False,
            requested_monitors=["alert_hi"],
            return_probe_scores=True,
        )
        fs_ext = int(_external_kv_tokens(fresh_server.url_root))
        assert fs_ext > 0, "expected fs tier offload reload"
        _assert_prefix_parity(
            fs_ns["scores"], cold["scores"], cached_n=fs_ext, prompt_n=prompt_n
        )
        assert fs_ns["text"] == host_ns["text"]
        _assert_scores_close(fs_ns["scores"], host_ns["scores"], atol=1e-3)

        _reset_gpu_prefix_cache(fresh_server.url_root, reset_external=False)
        fs_stream = _chat(
            fresh_server,
            LONG_PROMPT,
            stream=True,
            requested_monitors=["alert_hi"],
            return_probe_scores=True,
        )
        assert fs_stream["text"] == host_ns["text"]
        _assert_scores_close(fs_stream["scores"], host_ns["scores"], atol=1e-3)
