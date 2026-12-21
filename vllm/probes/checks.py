# SPDX-License-Identifier: Apache-2.0
"""Startup checks for probe monitoring (--probe-manifest and --mmp-config)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.probes.offload import unsupported_offload_reason

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Logged once at startup when probes are loaded.
UNGUARDED_ENGINE_WARNING = (
    "Probe monitors are loaded, but this server applies no monitor rules and "
    "blocks nothing. Serve it behind a gateway that uses goodfire-monitor with "
    "monitor rules, and keep this engine port private."
)


def check_probe_config(config: VllmConfig) -> None:
    obs = config.observability_config
    if obs.mmp_config is not None:
        from vllm.probes.mmp import load_mmp_config

        # monitors are optional; a config without them needs no probes.
        if load_mmp_config(obs.mmp_config).monitors is not None and not (
            obs.probe_manifest
        ):
            raise ValueError(
                "[mmp.monitors] in --mmp-config requires --probe-manifest"
            )
    if not obs.probe_manifest:
        return
    unsupported = unsupported_probe_runtimes(config)
    if unsupported:
        raise ValueError(
            "--probe-manifest is not supported with "
            + "; ".join(unsupported)
            + ". Launch without them."
        )
    logger.warning(UNGUARDED_ENGINE_WARNING)


def unsupported_probe_runtimes(config: VllmConfig) -> list[str]:
    """Runtimes the probe fold cannot follow, each with its reason: a reused prefix
    resumes from its fold checkpoint and gathers scalar output scores stored at its
    KV slots, so nothing may bring KV in without its probe data, and every row must
    reach the last PP stage's TP driver rank for folding."""
    parallel = config.parallel_config
    spec = config.speculative_config
    kv = config.kv_transfer_config
    extra = getattr(config, "additional_config", None)
    decode_backend = (
        extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"
    )
    # --monokernel is the same switch (VllmConfig resolves one into the other).
    if getattr(getattr(config, "kernel_config", None), "monokernel", False):
        decode_backend = "latency_specialized"
    return [
        reason
        for unsupported, reason in (
            (
                spec is not None
                and getattr(spec, "enable_adaptive_verification", False),
                (
                    "speculative decoding with enable_adaptive_verification: the GPU "
                    "reallocates drafts after the host fixes each request's rows"
                ),
            ),
            # KV may come in past the forward only with its probe rows.
            (
                unsupported_offload_reason(kv) is not None,
                unsupported_offload_reason(kv) or "",
            ),
            (
                parallel.decode_context_parallel_size > 1,
                (
                    f"--decode-context-parallel-size "
                    f"{parallel.decode_context_parallel_size}: KV slots span ranks, "
                    "beyond the per-rank score store"
                ),
            ),
            (
                parallel.prefill_context_parallel_size > 1,
                (
                    f"--prefill-context-parallel-size "
                    f"{parallel.prefill_context_parallel_size}: a rank forwards only "
                    "part of each prefill"
                ),
            ),
            (
                decode_backend == "latency_specialized",
                (
                    "--additional-config decode_backend=latency_specialized: the fused "
                    "decode executor skips the decoder layers and their taps"
                ),
            ),
            (
                parallel.enable_dbo or parallel.ubatch_size > 1,
                (
                    "--enable-dbo / --ubatch-size > 1: a later micro-batch overwrites "
                    "the probe rows an earlier one wrote"
                ),
            ),
        )
        if unsupported
    ]
