# SPDX-License-Identifier: Apache-2.0
"""vLLM-specific MMP binding tests: lazy import / fallback without --mmp-config,
n == 1 request validation, tokenizer decode adapter, and thin delegation to
goodfire_inference.mmp."""

from types import SimpleNamespace

import pytest

from vllm.probes.mmp import (
    MMP_VERSION,
    capabilities_payload,
    make_choice_monitor,
    needs_prompt_scores,
    non_stream_monitoring,
    select_monitors,
    unscored_tail,
)

CONFIG = {
    "mmp": {
        "version": 1,
        "probes": {"harm": {"monitor_id": "mon_harm", "version": 3}},
        "monitors": {
            "harm": {
                "return_when": "on_request",
                "event_threshold": 1.5,
                "config": {"probe": "harm"},
            }
        },
    }
}
PROBES_WIRE = [{"name": "harm", "monitor_id": "mon_harm", "version": 3}]


def test_without_mmp_config_stays_lazy():
    """Plain servers without --mmp-config work without importing goodfire_inference."""
    assert capabilities_payload(None) == {"version": MMP_VERSION, "monitors": []}
    req = SimpleNamespace(requested_monitors=None, n=2)
    assert select_monitors(None, req) is None
    with pytest.raises(ValueError, match="requires a server that deploys monitors"):
        select_monitors(None, SimpleNamespace(requested_monitors=["harm"], n=1))


def test_select_monitors_rejects_n_gt_1():
    mmp = pytest.importorskip("goodfire_inference.mmp")
    cfg = mmp.parse_mmp_config(CONFIG)
    assert capabilities_payload(cfg) == {"version": MMP_VERSION, "monitors": ["harm"]}
    req_ok = SimpleNamespace(requested_monitors=["harm"], n=1)
    selected = select_monitors(cfg.monitors, req_ok)
    assert selected is not None and [m.name for m in selected] == ["harm"]
    assert needs_prompt_scores(selected, return_probe_scores=False) is False
    assert needs_prompt_scores(selected, return_probe_scores=True) is True
    with pytest.raises(ValueError, match="n = 1"):
        select_monitors(cfg.monitors, SimpleNamespace(requested_monitors=["harm"], n=2))


def test_unscored_tail_uses_vllm_tokenizer_decode():
    pytest.importorskip("goodfire_inference.mmp")
    vocab = {1: "hello", 2: " world"}

    class _MinimalTokenizer:
        # Simulates tokenizers that reject spaces_between_special_tokens.
        def decode(self, token_ids, *, skip_special_tokens=True):
            assert skip_special_tokens is True
            return "".join(vocab[i] for i in token_ids)

    cut = unscored_tail(
        "hello world",
        [1, 2],
        _MinimalTokenizer(),
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
    )
    assert cut == len(" world")


def test_delegates_to_goodfire_inference_mmp():
    import numpy as np

    mmp = pytest.importorskip("goodfire_inference.mmp")
    cfg = mmp.parse_mmp_config(CONFIG)
    rows = [2.5, -1.0]
    arr = np.asarray(rows, dtype=np.float32).reshape(-1, 1)

    mon = make_choice_monitor(
        cfg.monitors, cfg.probes, prompt_rows=False, prompt_scores=False,
        probe_names=("harm",),
    )
    role, seg = mon.step(
        new_tokens=2, probe_scores=arr[:1], prompt_probe_scores=None,
        prompt_tokens=2, finished=False, aborted=False,
    )
    assert role == {"probes": PROBES_WIRE, "prompt_token_count": 2}
    assert seg["events"]["harm"] == pytest.approx(2.5)

    non_stream = non_stream_monitoring(
        cfg.monitors, cfg.probes, prompt_rows=False, prompt_scores=False,
        probe_scores=arr, prompt_probe_scores=None,
        prompt_tokens=2, aborted=False, probe_names=("harm",),
    )
    assert non_stream["probes"] == PROBES_WIRE
    assert non_stream["events"]["harm"] == pytest.approx(2.5)
    assert non_stream["scores"] == {"harm": {"first_position": 2, "values": rows}}
