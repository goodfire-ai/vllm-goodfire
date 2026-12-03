# SPDX-License-Identifier: Apache-2.0
"""Startup refusal of runtimes the probe fold cannot follow."""

from types import SimpleNamespace

import pytest

from vllm.probes.checks import check_probe_config, unsupported_probe_runtimes
from vllm.probes.loader import ProbeInferenceError, canonical_probe_hook_path


def _config(**over):
    parallel = SimpleNamespace(
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_dbo=False,
        ubatch_size=1,
    )
    obs = SimpleNamespace(
        probe_manifest="/probes/probes.toml",
        mmp_config=None,
    )
    cfg = SimpleNamespace(
        parallel_config=parallel,
        observability_config=obs,
        speculative_config=None,
        kv_transfer_config=None,
    )
    for key, value in over.items():
        target, field = key.split("__")
        setattr(cfg if target == "cfg" else getattr(cfg, target), field, value)
    return cfg


@pytest.mark.parametrize(
    "over, needle",
    [
        (
            {
                "cfg__speculative_config": SimpleNamespace(
                    method="dspark", enable_adaptive_verification=True
                )
            },
            "adaptive_verification",
        ),
        (
            {
                "cfg__kv_transfer_config": SimpleNamespace(
                    kv_connector="SimpleCPUOffloadConnector",
                    kv_connector_extra_config={},
                )
            },
            "KV connector",
        ),
        ({"parallel_config__decode_context_parallel_size": 2}, "decode-context"),
        ({"parallel_config__prefill_context_parallel_size": 2}, "prefill-context"),
        ({"parallel_config__enable_dbo": True}, "--enable-dbo"),
        (
            {"cfg__additional_config": {"decode_backend": "latency_specialized"}},
            "latency_specialized",
        ),
        (
            {"cfg__kernel_config": SimpleNamespace(monokernel=True)},
            "latency_specialized",
        ),
    ],
)
def test_unsupported_runtimes_are_refused(over, needle):
    cfg = _config(**over)
    assert any(needle in reason for reason in unsupported_probe_runtimes(cfg))
    with pytest.raises(ValueError, match="not supported with"):
        check_probe_config(cfg)


@pytest.mark.parametrize("method", ["dflash", "dspark", "mtp", "eagle3", "ngram"])
def test_chain_speculative_decoding_is_accepted(method):
    spec = SimpleNamespace(method=method, enable_adaptive_verification=False)
    check_probe_config(_config(cfg__speculative_config=spec))


@pytest.mark.parametrize("pp_size", [1, 2, 4])
def test_pipeline_parallel_is_accepted(pp_size):
    check_probe_config(_config(parallel_config__pipeline_parallel_size=pp_size))


@pytest.mark.parametrize(
    "connector",
    [
        "NixlConnector",
        "MooncakeConnector",
        "MoRIIOConnector",
        "LMCacheConnectorV1",
        "MultiConnector",
    ],
)
def test_pd_connectors_are_accepted(connector):
    kv = SimpleNamespace(kv_connector=connector, kv_connector_extra_config={})
    check_probe_config(_config(cfg__kv_transfer_config=kv))


def test_plain_runtime_and_mmp_manifest_requirements(monkeypatch):
    check_probe_config(_config())
    check_probe_config(_config(observability_config__probe_manifest=None))
    monkeypatch.setattr(
        "vllm.probes.mmp.load_mmp_config",
        lambda _path: SimpleNamespace(monitors=(SimpleNamespace(name="harm"),)),
    )
    with pytest.raises(ValueError, match="requires --probe-manifest"):
        check_probe_config(
            _config(
                observability_config__probe_manifest=None,
                observability_config__mmp_config="/probes/mmp.toml",
            )
        )
    with pytest.raises(ProbeInferenceError):
        canonical_probe_hook_path("nope")
