# SPDX-License-Identifier: Apache-2.0
"""GPU model runner glue for probe monitoring: driver-only install at model load
and fold runtime once the KV cache layout is known."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.probes.loader import ProbePack, ProbeRelayStage, install_probe_stage
from vllm.probes.runtime import ProbeRuntime

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


def _probe_rank_coords(vllm_config: VllmConfig) -> tuple[int, int, int]:
    """``(pp_rank, pp_size, tp_rank)`` within the DP replica."""
    from vllm.distributed.parallel_state import (
        get_pp_group,
        get_tp_group,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized():
        pp = get_pp_group()
        return pp.rank_in_group, pp.world_size, get_tp_group().rank_in_group
    parallel = vllm_config.parallel_config
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1))
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    pcp_size = int(getattr(parallel, "prefill_context_parallel_size", 1))
    rank = int(getattr(parallel, "rank", 0))
    return rank // (tp_size * pcp_size), pp_size, rank % tp_size


def is_probe_tp_driver_rank(vllm_config: VllmConfig) -> bool:
    """TP rank 0 on any PP stage: installs locally owned taps and relays
    projections down the pipeline."""
    _, _, tp_rank = _probe_rank_coords(vllm_config)
    return tp_rank == 0


def is_probe_driver_rank(vllm_config: VllmConfig) -> bool:
    """Last PP stage, TP rank 0 within each DP replica: allocates probe fold
    state, output scores, checkpoint pool, and sends probe outputs."""
    pp_rank, pp_size, tp_rank = _probe_rank_coords(vllm_config)
    return pp_rank == pp_size - 1 and tp_rank == 0


def probe_max_forward_rows(vllm_config: VllmConfig) -> int:
    """Rows the tap buffers need for the largest forward, dummy runs included."""
    scheduler = vllm_config.scheduler_config
    compilation = vllm_config.compilation_config
    return max(
        scheduler.max_num_batched_tokens,
        compilation.max_cudagraph_capture_size or 0,
        scheduler.max_num_seqs,
        1,
    )


def maybe_install_probes(
    vllm_config: VllmConfig, model: torch.nn.Module, device: torch.device
) -> tuple[ProbePack | None, ProbeRelayStage | None]:
    obs = vllm_config.observability_config
    if not obs.probe_manifest or not is_probe_tp_driver_rank(vllm_config):
        return None, None
    pp_rank, pp_size, _ = _probe_rank_coords(vllm_config)
    return install_probe_stage(
        model=model,
        manifest_path=obs.probe_manifest,
        mmp_config=obs.mmp_config,
        max_forward_rows=probe_max_forward_rows(vllm_config),
        device=device,
        pp_rank=pp_rank,
        pp_size=pp_size,
    )


def full_attention_group(
    kv_cache_config: KVCacheConfig, draft_layer_names: Collection[str] = ()
) -> tuple[int, int]:
    """(group id, block size) of the first full-attention KV cache group with a
    target layer whose slot mapping addresses its device blocks."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if group.layer_names and set(group.layer_names) <= set(draft_layer_names):
            continue
        if (
            group.manager_cls is FullAttentionManager
            and group.uses_slot_mapping
            and not group.host_resident
        ):
            return group_id, group.block_size
    raise ValueError(
        "--probe-manifest needs a full-attention KV cache group: the stored probe "
        "rows are keyed by its slots"
    )


def mamba_checkpoint_group(
    kv_cache_config: KVCacheConfig, draft_layer_names: Collection[str] = ()
) -> tuple[int, int] | None:
    """(group id, block size) of the first target Mamba/SSM KV cache group, or None."""
    from vllm.v1.core.kv_cache_utils import is_mamba_group

    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if group.layer_names and set(group.layer_names) <= set(draft_layer_names):
            continue
        if is_mamba_group(group) and not group.host_resident:
            return group_id, group.block_size
    return None


def make_probe_runtime(
    pack: ProbePack,
    kv_cache_config: KVCacheConfig,
    max_num_reqs: int,
    device: torch.device,
    draft_layer_names: Collection[str] = (),
    use_cuda_graph: bool = True,
) -> ProbeRuntime:
    group_id, block_size = full_attention_group(kv_cache_config, draft_layer_names)
    mamba = mamba_checkpoint_group(kv_cache_config, draft_layer_names)
    num_slots = kv_cache_config.num_blocks * block_size
    runtime = ProbeRuntime(
        pack=pack,
        max_num_reqs=max_num_reqs,
        num_slots=num_slots,
        block_size=block_size,
        kv_group_id=group_id,
        device=device,
        mamba_group_id=None if mamba is None else mamba[0],
        mamba_block_size=None if mamba is None else mamba[1],
        use_cuda_graph=use_cuda_graph,
    )
    logger.info(
        "Probe fold (driver rank): %d probe outputs %s, %d KV slots (group %d, "
        "block size %d, output store %.1f MiB), %d checkpoint slots (group %d, "
        "stride %d, checkpoint pool %.1f MiB)",
        len(pack.identity.names),
        list(pack.identity.names),
        num_slots,
        group_id,
        block_size,
        runtime.slot_scores.packed_rows.numel() * 4 / 2**20,
        runtime.checkpoint_pool.num_slots,
        runtime.ckpt_group_id,
        runtime.ckpt_stride,
        runtime.checkpoint_pool.nbytes() / 2**20,
    )
    return runtime
