# SPDX-License-Identifier: Apache-2.0
"""Probe output scores and fold checkpoints in vLLM's native KV offloading tiers
(OffloadingConnector): driver-rank block tensors attached to the full-attention
and Mamba/checkpoint KV cache groups."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

PROBE_ROW_CONNECTORS = ("OffloadingConnector",)
PROBE_ROW_OFFLOADING_SPECS = ("CPUOffloadingSpec", "TieringOffloadingSpec")
PROBE_ROW_SECONDARY_TIERS = ("fs",)

# Non-PD external KV caches / offloaders that populate KV blocks without
# carrying probe sidecar rows or kv_transfer_params["goodfire_probe"].
UNSUPPORTED_NON_PD_CONNECTORS = frozenset(
    {
        "DecodeBenchConnector",
        "ExampleConnector",
        "ExampleHiddenStatesConnector",
        "FlexKVConnectorV1",
        "HF3FSKVConnector",
        "HiSparseConnector",
        "LMCacheMPConnector",
        "MooncakeStoreConnector",
        "SimpleCPUOffloadConnector",
        "UMBPStoreConnector",
    }
)


def _check_connector_spec(
    connector: str | None, extra: dict[str, Any]
) -> str | None:
    if connector is None:
        return None
    if connector == "MultiConnector":
        for child in extra.get("connectors") or ():
            if not isinstance(child, dict):
                continue
            reason = _check_connector_spec(
                child.get("kv_connector"),
                child.get("kv_connector_extra_config") or {},
            )
            if reason is not None:
                return reason
        return None
    if connector in UNSUPPORTED_NON_PD_CONNECTORS:
        return (
            f"KV connector {connector} (non-PD external KV cache or offloader): "
            "it loads KV without probe rows or kv_transfer_params "
            "(supported: PD connectors or native "
            f"{', '.join(PROBE_ROW_CONNECTORS)})"
        )
    if connector not in PROBE_ROW_CONNECTORS:
        # PD connectors (NixlConnector, MooncakeConnector, MoRIIOConnector,
        # LMCacheConnectorV1, etc.) transfer probe state via kv_transfer_params.
        return None
    spec = extra.get("spec_name", "CPUOffloadingSpec")
    if spec not in PROBE_ROW_OFFLOADING_SPECS or extra.get("spec_module_path"):
        return (
            f"offloading spec {spec}: it does not carry the probe rows of its KV "
            f"blocks (supported: {', '.join(PROBE_ROW_OFFLOADING_SPECS)})"
        )
    if extra.get("canonical_layout"):
        return (
            "canonical_layout offloading: its pages hold only the certified KV "
            "layers, not the probe rows"
        )
    tiers = extra.get("secondary_tiers") or []
    bad = [
        str(t.get("type") if isinstance(t, dict) else t)
        for t in tiers
        if not isinstance(t, dict)
        or t.get("type") not in PROBE_ROW_SECONDARY_TIERS
        or t.get("module_path")
    ]
    if spec == "TieringOffloadingSpec" and bad:
        return (
            f"secondary tier {', '.join(bad)}: it does not carry the probe rows "
            f"of its KV chunks (supported: {', '.join(PROBE_ROW_SECONDARY_TIERS)})"
        )
    return None


def unsupported_offload_reason(kv_transfer_config: Any) -> str | None:
    """Why this KV connector cannot carry probe data, or None if it can."""
    if kv_transfer_config is None or kv_transfer_config.kv_connector is None:
        return None
    return _check_connector_spec(
        kv_transfer_config.kv_connector,
        kv_transfer_config.kv_connector_extra_config or {},
    )


@dataclass(frozen=True)
class ProbeRowLayout:
    """Offloaded probe tensors: per-slot scalar output scores on ``group_id`` and
    optional per-block fold checkpoints on ``ckpt_group_id``."""

    group_id: int
    block_size: int
    row_bytes: int
    checkpoint_hash: str
    ckpt_group_id: int | None = None
    ckpt_row_bytes: int = 0

    @property
    def page_bytes(self) -> int:
        """Per-block bytes of the scalar output score tensor."""
        return self.block_size * self.row_bytes

    @property
    def total_page_bytes(self) -> int:
        """Total per-block bytes added on the driver rank (scores + checkpoints)."""
        return self.page_bytes + self.ckpt_row_bytes

    @property
    def tag(self) -> str:
        """Names the probe payload in FileMapper so packs/layouts never collide."""
        return (
            f"{self.checkpoint_hash}:g{self.group_id}:{self.row_bytes}"
            f":c{self.ckpt_group_id}:{self.ckpt_row_bytes}"
        )


def offloaded_probe_rows(offloading_config: Any) -> ProbeRowLayout | None:
    layout = getattr(offloading_config, "probe_rows", None)
    return layout if isinstance(layout, ProbeRowLayout) else None


def is_probe_offload_driver_rank(parallel: Any) -> bool:
    """True on the last PP stage's TP rank 0 (the rank owning probe stores)."""
    tp_size = int(getattr(parallel, "tp_size", 1))
    pp_size = int(getattr(parallel, "pp_size", 1))
    pcp_size = int(getattr(parallel, "pcp_size", 1))
    rank = int(getattr(parallel, "rank", 0))
    return rank == (pp_size - 1) * tp_size * pcp_size


@functools.cache
def probe_cpu_metadata(manifest_path: str) -> tuple[int, int, int, str]:
    """``(output_row_bytes, state_width, ckpt_row_bytes, pack_hash)`` read on CPU."""
    from goodfire_inference import probe_manifest_metadata

    from vllm.probes.checkpoint_pool import checkpoint_row_bytes
    from vllm.probes.loader import canonical_probe_hook_path
    from vllm.probes.runtime import packed_row_bytes

    meta = probe_manifest_metadata(
        manifest_path, canonicalize_hook=canonical_probe_hook_path
    )
    return (
        packed_row_bytes(meta.output_width),
        meta.state_width,
        checkpoint_row_bytes(meta.state_width),
        meta.identity.checkpoint_hash,
    )


def probe_row_layout(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> ProbeRowLayout | None:
    """The offloaded probe layout (output scores + checkpoints), or None."""
    from vllm.probes.worker import full_attention_group, mamba_checkpoint_group

    obs = getattr(vllm_config, "observability_config", None)
    manifest = getattr(obs, "probe_manifest", None)
    if not isinstance(manifest, str) or not manifest:
        return None
    group_id, block_size = full_attention_group(kv_cache_config)
    mamba = mamba_checkpoint_group(kv_cache_config)
    row_bytes, _, ckpt_row_bytes, pack_hash = probe_cpu_metadata(manifest)
    ckpt_group_id = mamba[0] if mamba is not None else group_id
    return ProbeRowLayout(
        group_id=group_id,
        block_size=block_size,
        row_bytes=row_bytes,
        checkpoint_hash=pack_hash,
        ckpt_group_id=ckpt_group_id,
        ckpt_row_bytes=ckpt_row_bytes,
    )


def probe_block_view(packed_rows: torch.Tensor, layout: ProbeRowLayout) -> torch.Tensor:
    """``[num_blocks, page_bytes]`` int8 view of per-slot scalar output scores."""
    import torch

    assert packed_rows.is_contiguous()
    row_bytes = packed_rows.shape[1] * packed_rows.element_size()
    if row_bytes != layout.row_bytes:
        raise RuntimeError(
            f"probe output scores are {row_bytes} bytes on the worker but the "
            f"offloading config sized {layout.row_bytes}"
        )
    num_slots = packed_rows.shape[0]
    assert num_slots % layout.block_size == 0, (num_slots, layout.block_size)
    return packed_rows.view(torch.int8).view(
        num_slots // layout.block_size, layout.page_bytes
    )


def probe_ckpt_block_view(
    packed_ckpts: torch.Tensor, layout: ProbeRowLayout
) -> torch.Tensor:
    """``[num_blocks, ckpt_row_bytes]`` int8 view of per-block fold checkpoints."""
    import torch

    assert packed_ckpts.is_contiguous()
    row_bytes = packed_ckpts.shape[1] * packed_ckpts.element_size()
    if row_bytes != layout.ckpt_row_bytes:
        raise RuntimeError(
            f"probe checkpoints are {row_bytes} bytes on the worker but the "
            f"offloading config sized {layout.ckpt_row_bytes}"
        )
    return packed_ckpts.view(torch.int8).view(packed_ckpts.shape[0], row_bytes)


def attach_probe_rows(
    packed_rows: torch.Tensor, packed_ckpts: torch.Tensor | None = None
) -> None:
    """Hand the driver rank's output score and checkpoint tensors to the KV connector
    before it registers KV caches; a no-op for PD connectors (which transfer probe
    state via ``kv_transfer_params``) or when no connector is active."""
    from vllm.distributed.kv_transfer import (
        get_kv_transfer_group,
        has_kv_transfer_group,
    )

    if not has_kv_transfer_group():
        return
    connector = get_kv_transfer_group()
    sub_connectors = getattr(connector, "sub_connectors", None)
    targets = sub_connectors if sub_connectors is not None else (connector,)
    for target in targets:
        set_rows = getattr(target, "set_probe_rows", None)
        if set_rows is not None:
            set_rows(packed_rows, packed_ckpts)
