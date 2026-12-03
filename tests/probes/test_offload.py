# SPDX-License-Identifier: Apache-2.0
"""Probe rows in the native KV offloading tiers: which connectors carry them,
their block tensor, their storage namespace, and a GPU -> host -> file -> host
-> GPU round trip of KV blocks with their rows."""

import mmap
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.probes.checks import check_probe_config
from vllm.probes.offload import (
    ProbeRowLayout,
    probe_block_view,
    probe_row_layout,
    unsupported_offload_reason,
)
from vllm.probes.runtime import ProbeOutputScores, packed_row_bytes


def _kv(connector, **extra):
    return SimpleNamespace(kv_connector=connector, kv_connector_extra_config=extra)


def _config(kv_transfer_config):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        observability_config=SimpleNamespace(
            probe_manifest="/probes/probes.toml",
            mmp_config=None,
        ),
        speculative_config=None,
        kv_transfer_config=kv_transfer_config,
    )


@pytest.mark.parametrize(
    "kv",
    [
        None,
        _kv("OffloadingConnector", cpu_bytes_to_use=1 << 30),
        _kv(
            "OffloadingConnector",
            spec_name="TieringOffloadingSpec",
            secondary_tiers=[{"type": "fs", "root_dir": "/tmp/kv"}],
        ),
    ],
)
def test_native_offloading_is_accepted(kv):
    assert unsupported_offload_reason(kv) is None
    check_probe_config(_config(kv))


@pytest.mark.parametrize(
    "kv, needle",
    [
        (_kv("SimpleCPUOffloadConnector"), "KV connector SimpleCPUOffloadConnector"),
        (_kv("LMCacheMPConnector"), "KV connector LMCacheMPConnector"),
        (
            _kv(
                "MultiConnector",
                connectors=[
                    {"kv_connector": "NixlConnector"},
                    {"kv_connector": "SimpleCPUOffloadConnector"},
                ],
            ),
            "KV connector SimpleCPUOffloadConnector",
        ),
        (_kv("OffloadingConnector", spec_name="MySpec"), "offloading spec MySpec"),
        (
            _kv("OffloadingConnector", spec_module_path="my.mod"),
            "offloading spec CPUOffloadingSpec",
        ),
        (_kv("OffloadingConnector", canonical_layout=True), "canonical_layout"),
        (
            _kv(
                "OffloadingConnector",
                spec_name="TieringOffloadingSpec",
                secondary_tiers=[{"type": "fs"}, {"type": "obj"}],
            ),
            "secondary tier obj",
        ),
        (
            _kv(
                "OffloadingConnector",
                spec_name="TieringOffloadingSpec",
                secondary_tiers=[{"type": "fs", "module_path": "x.y"}],
            ),
            "secondary tier fs",
        ),
    ],
)
def test_other_kv_paths_are_refused(kv, needle):
    reason = unsupported_offload_reason(kv)
    assert reason is not None and needle in reason, reason
    with pytest.raises(ValueError, match="not supported with"):
        check_probe_config(_config(kv))


def _layout(block_size=16, n_outputs=3):
    return ProbeRowLayout(
        group_id=1,
        block_size=block_size,
        row_bytes=packed_row_bytes(n_outputs),
        checkpoint_hash="abc",
    )


def test_block_view_is_the_slot_rows_per_block():
    layout = _layout()
    rows = ProbeOutputScores(
        num_slots=8 * 16, n_outputs=3, block_size=16, device=torch.device("cpu")
    )
    view = probe_block_view(rows.packed_rows, layout)
    assert view.shape == (8, 16 * packed_row_bytes(3)) and view.dtype == torch.int8
    assert view.data_ptr() == rows.packed_rows.data_ptr()
    # block 3's bytes are slots [48, 64)
    rows.packed_rows[48:64] = 7
    assert bool((view[3].view(torch.int32) == 7).all())
    assert not bool((view[2].view(torch.int32) == 7).any())
    with pytest.raises(RuntimeError, match="offloading config sized"):
        probe_block_view(rows.packed_rows, _layout(n_outputs=5))


def test_storage_namespace_names_the_probe_pack(tmp_path):
    from vllm.v1.kv_offload.file_mapper import FileMapper

    def base(probe_rows):
        return FileMapper(
            root_dir=str(tmp_path),
            model_name="m",
            tokens_per_hash=16,
            blocks_per_file=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            rank=0,
            dtype="bfloat16",
            probe_rows=probe_rows,
        ).base_path

    plain, ours = base(None), base(_layout().tag)
    other = base(ProbeRowLayout(1, 16, packed_row_bytes(3), "def").tag)
    # files without rows, or with another pack's rows, never reuse here
    assert len({plain, ours, other}) == 3


def _write_manifest(tmp_path, filename, *, probe_file, name, hook_path):
    manifest = tmp_path / filename
    manifest.write_text(
        f'[[probes]]\nname = "{name}"\npath = "{probe_file}"\n'
        f'hook_path = "{hook_path}"\n',
        encoding="utf-8",
    )
    return manifest


def _save_cov_manifest(tmp_path, stem: str, *, d: int, hook: str = "model.layers.0"):
    g = torch.Generator().manual_seed(d)
    probe_file = f"{stem}.probe.pt"
    torch.save(
        {
            "format_version": 2,
            "serving": {
                "weight": torch.randn(2 * d, 8, generator=g),
                "bias": torch.randn(2 * d, generator=g),
                "aggregation": {
                    "type": "covariance",
                    "readout": torch.randn(2, d, d, generator=g),
                    "bias": torch.randn(2, generator=g),
                    "positive": [1],
                    "span_patterns": {"opening": [1], "closing": [2]},
                },
            },
        },
        tmp_path / probe_file,
    )
    return _write_manifest(
        tmp_path, f"{stem}.toml", probe_file=probe_file, name=stem, hook_path=hook
    )


def test_probe_row_bytes_from_manifest(tmp_path):
    """The scheduler's CPU read of the TOML manifest sizes both output scores and
    fold-state checkpoints from ProbeSet widths."""
    pytest.importorskip("goodfire_inference")
    from vllm.probes.checkpoint_pool import checkpoint_row_bytes
    from vllm.probes.offload import probe_cpu_metadata

    manifest = _save_cov_manifest(tmp_path, "cov", d=16, hook="model.layers.1")
    row_bytes, state_width, ckpt_bytes, pack_hash = probe_cpu_metadata(str(manifest))
    assert len(pack_hash) == 64
    # Covariance probe has output_width=1 (16 B/tok), NOT intermediate_width=32.
    assert row_bytes == packed_row_bytes(1)
    assert state_width > 0 and ckpt_bytes == checkpoint_row_bytes(state_width)


def test_non_ssm_wide_probe_offload_at_any_block_size(tmp_path):
    """Non-SSM models keep the engine's actual block_size and offload
    checkpoints 1-to-1 on the full-attention group at any block_size for both
    wide and narrow probes."""
    pytest.importorskip("goodfire_inference")
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    wide_manifest = _save_cov_manifest(tmp_path, "wide", d=64)
    g = torch.Generator().manual_seed(1)
    torch.save(
        {
            "format_version": 2,
            "serving": {
                "weight": torch.randn(2, 8, generator=g),
                "bias": torch.randn(2, generator=g),
                "aggregation": {"type": "meanmax", "window": 4},
            },
        },
        tmp_path / "narrow.probe.pt",
    )
    narrow_manifest = _write_manifest(
        tmp_path,
        "narrow.toml",
        probe_file="narrow.probe.pt",
        name="p",
        hook_path="model.layers.0",
    )

    def _cfg(manifest_path, bs):
        return SimpleNamespace(
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True, block_size=bs, mamba_block_size=None
            ),
            observability_config=SimpleNamespace(
                probe_manifest=str(manifest_path),
            ),
            kv_transfer_config=None,
            model_config=SimpleNamespace(hf_config=None),
        )

    def _groups(bs):
        spec = AttentionSpec(
            block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        )
        layers = {
            "model.layers.0": FullAttentionManager.layer_config(spec),
            "model.layers.1": FullAttentionManager.layer_config(spec),
        }
        return get_kv_cache_groups(_cfg(wide_manifest, bs), dict(layers))

    # Planner leaves block_size untouched; wide probe succeeds and offloads on group 0.
    for bs in (16, 32, 64, 128):
        groups = _groups(bs)
        assert len(groups) == 1 and groups[0].block_size == bs
        kv_cfg = KVCacheConfig(
            num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups
        )
        layout = probe_row_layout(_cfg(wide_manifest, bs), kv_cfg)
        assert layout is not None
        assert layout.group_id == 0 and layout.block_size == bs
        assert layout.ckpt_group_id == 0 and layout.ckpt_row_bytes > 0

    # Small linear probe works at block_size = 16.
    groups16 = _groups(16)
    kv_cfg16 = KVCacheConfig(
        num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups16
    )
    narrow_layout = probe_row_layout(_cfg(narrow_manifest, 16), kv_cfg16)
    assert narrow_layout is not None
    assert narrow_layout.group_id == 0 and narrow_layout.block_size == 16
    assert narrow_layout.ckpt_group_id == 0 and narrow_layout.ckpt_row_bytes > 0


def _connector_worker(layout, packed_rows, num_blocks, *, rank=0, packed_ckpts=None):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    worker = OffloadingConnectorWorker.__new__(OffloadingConnectorWorker)
    worker.spec = SimpleNamespace(
        config=SimpleNamespace(
            probe_rows=layout, parallel=SimpleNamespace(rank=rank)
        )
    )
    worker.kv_cache_config = SimpleNamespace(num_blocks=num_blocks)
    worker.worker = None
    worker._is_store_writer = rank == 0
    worker._probe_rows = packed_rows
    worker._probe_ckpts = packed_ckpts
    return worker


def test_non_driver_rank_omits_probe_tensors_on_offload():
    layout = ProbeRowLayout(
        group_id=0,
        block_size=4,
        row_bytes=packed_row_bytes(2),
        checkpoint_hash="abc",
        ckpt_group_id=1,
        ckpt_row_bytes=64,
    )
    kv = _kv_caches(
        [
            torch.zeros((4, 32), dtype=torch.int8),
            torch.zeros((4, 64), dtype=torch.int8),
        ],
        [[0], [1]],
    )
    non_driver = _connector_worker(layout, None, 4, rank=1)
    out = non_driver._with_probe_rows(kv, (0, 1))
    assert len(out.tensors) == 2
    assert len(out.group_data_refs[0]) == 1
    assert len(out.group_data_refs[1]) == 1


def _kv_caches(kv_tensors, groups):
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
    )

    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(t, t.shape[1]) for t in kv_tensors],
        group_data_refs=[
            [CanonicalKVCacheRef(i, kv_tensors[i].shape[1]) for i in g] for g in groups
        ],
    )


def test_rows_join_their_kv_group():
    layout = _layout()
    rows = ProbeOutputScores(
        num_slots=8 * 16, n_outputs=3, block_size=16, device=torch.device("cpu")
    )
    kv = [torch.zeros(8, 64, dtype=torch.int8) for _ in range(2)]
    # groups 0 (mamba-like) and 1 (full attention) are offloaded
    worker = _connector_worker(layout, rows.packed_rows, 8)
    caches = worker._with_probe_rows(_kv_caches(kv, [[0], [1]]), (0, 1))
    assert len(caches.tensors) == 3
    assert [r.tensor_idx for r in caches.group_data_refs[0]] == [0]
    assert [r.tensor_idx for r in caches.group_data_refs[1]] == [1, 2]
    probe_ref = caches.group_data_refs[1][1]
    assert probe_ref.page_size_bytes == layout.page_bytes and probe_ref.mapping is None

    # sized for rows, none registered: refuse instead of moving KV alone
    worker = _connector_worker(layout, None, 8)
    with pytest.raises(RuntimeError, match="registered none"):
        worker._with_probe_rows(_kv_caches(kv, [[0], [1]]), (0, 1))
    # no probes: unchanged
    worker = _connector_worker(None, None, 8)
    assert len(worker._with_probe_rows(_kv_caches(kv, [[0], [1]]), (0, 1)).tensors) == 2


# ---- GPU -> host -> file -> host -> GPU ----

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _wait(worker, job_id):
    deadline = time.time() + 30
    while time.time() < deadline:
        for result in worker.get_finished():
            assert result.job_id == job_id and result.success
            return
        time.sleep(0.01)
    raise TimeoutError(job_id)


def _spec(gpu_blocks, block_index=0):
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    # group 0 (no blocks in this transfer) and group 1
    return GPULoadStoreSpec(
        list(gpu_blocks),
        group_sizes=(0, len(gpu_blocks)),
        block_indices=(0, block_index),
    )


def _make_offload_worker(
    caches, *, page_bytes: int, blocks_per_chunk: int, num_chunks: int
):
    from vllm.utils.math_utils import round_up
    from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    region = SharedOffloadRegion(
        engine_id=str(uuid.uuid4()),
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=round_up(page_bytes, mmap.PAGESIZE),
        cpu_page_size=page_bytes,
    )
    worker = CPUOffloadingWorker(
        kv_caches=caches,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=num_chunks,
        mmap_region=region,
    )
    return region, worker


@needs_cuda
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_rows_round_trip_through_host_and_file(tmp_path, blocks_per_chunk, packed):
    """packed: both groups share one interleaved block region (Kimi-K3's layout),
    and the rows ride beside it as a second block tensor."""
    from vllm.v1.kv_offload.base import (
        OffloadingKVEventsConfig,
        ReqContext,
        make_offload_key,
    )
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
    from vllm.v1.kv_offload.tiering.base import TransferJob
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

    dev = torch.device("cuda")
    num_blocks, bs, n_out, kv_page, num_chunks = 16, 16, 3, 1024, 8
    layout = _layout(block_size=bs, n_outputs=n_out)
    slot_rows = ProbeOutputScores(
        num_slots=num_blocks * bs, n_outputs=n_out, block_size=bs, device=dev
    )
    kv = [torch.randint(-128, 127, (num_blocks, kv_page), dtype=torch.int8, device=dev)
          for _ in range(1 if packed else 2)]
    groups = [[0], [0]] if packed else [[0], [1]]

    # the forward wrote rows for blocks 2..5 (positions 0..63 of one prefix)
    src_blocks = [2, 3, 4, 5]
    slots = torch.tensor(
        [b * bs + o for b in src_blocks for o in range(bs)], device=dev
    )
    scores = torch.randn(len(slots), n_out, device=dev)
    token_ids = torch.randint(0, 150000, (len(slots),), device=dev)
    slot_rows.write(slots=slots, scores=scores, token_ids=token_ids)

    caches = _connector_worker(
        layout, slot_rows.packed_rows, num_blocks
    )._with_probe_rows(_kv_caches(kv, groups), (0, 1))
    page = (len(kv) * kv_page + layout.page_bytes) * blocks_per_chunk
    region, worker = _make_offload_worker(
        caches,
        page_bytes=page,
        blocks_per_chunk=blocks_per_chunk,
        num_chunks=num_chunks,
    )
    n_chunks = len(src_blocks) // blocks_per_chunk
    store_chunks = list(range(n_chunks))
    worker.submit_store(
        1,
        resolve_device_pointers(_spec(src_blocks), caches),
        CPULoadStoreSpec(store_chunks),
    )
    _wait(worker, 1)

    # host -> file, wipe the host chunks, file -> other host chunks
    off_spec = SimpleNamespace(
        config=OffloadingConfig(
            groups=(),
            worker_kv_bytes_per_block=0,
            enable_kv_cache_events=False,
            extra_config={},
            engine_id="t",
            model=OffloadingModelConfig(name="m", dtype="bfloat16"),
            cache=OffloadingCacheConfig(
                tokens_per_hash=bs, blocks_per_chunk=blocks_per_chunk
            ),
            parallel=OffloadingParallelConfig(
                rank=0, world_size=1, local_world_size=1, tp_size=1, pp_size=1,
                pcp_size=1, dcp_size=1, data_parallel_index=0, data_parallel_size=1,
                data_parallel_rank_local=None, is_parallelism_agnostic=False,
            ),
            probe_rows=layout,
        ),
        blocks_per_chunk=blocks_per_chunk,
        kv_events_config=OffloadingKVEventsConfig(False, False),
    )
    view = region.create_kv_memoryview()
    tier = FileSystemTierManager(
        offloading_spec=off_spec, primary_kv_view=view, tier_type="fs",
        root_dir=str(tmp_path),
    )
    assert "probe_rows" in tier.file_mapper.get_run_config()
    keys = [make_offload_key(i.to_bytes(8, "big"), 1) for i in range(n_chunks)]
    ctx = ReqContext(req_id="r")
    tier.submit_store(TransferJob(1, keys, np.array(store_chunks), False, ctx))
    tier.drain_jobs()
    assert all(r.success for r in tier.get_finished_jobs())
    np.asarray(view)[store_chunks] = 0
    load_chunks = [c + n_chunks for c in store_chunks]
    tier.submit_load(TransferJob(2, keys, np.array(load_chunks), True, ctx))
    tier.drain_jobs()
    assert all(r.success for r in tier.get_finished_jobs())
    tier.shutdown()

    # host -> new GPU blocks, after wiping the targets
    dst_blocks = [9, 7, 12, 14]
    for b in dst_blocks:
        slot_rows.packed_rows[b * bs : (b + 1) * bs] = -1
        kv[-1][b] = 0
    worker.submit_load(
        2,
        CPULoadStoreSpec(load_chunks),
        resolve_device_pointers(_spec(dst_blocks), caches),
    )
    _wait(worker, 2)

    dst_slots = torch.tensor(
        [b * bs + o for b in dst_blocks for o in range(bs)], device=dev
    )
    got = slot_rows.gather(slots=dst_slots, expected_token_ids=token_ids)
    torch.cuda.synchronize()
    assert torch.equal(got.view(torch.int32), scores.view(torch.int32))
    for s, d in zip(src_blocks, dst_blocks):
        assert torch.equal(kv[-1][s], kv[-1][d])
    del view
    worker.shutdown()


@needs_cuda
@torch.inference_mode()
def test_kv_moved_without_rows_is_refused():
    """A block whose KV came in without its rows fails the prompt-gather token id
    check; it never gathers stale rows."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    dev = torch.device("cuda")
    num_blocks, bs, n_out, kv_page = 8, 16, 3, 1024
    slot_rows = ProbeOutputScores(
        num_slots=num_blocks * bs, n_outputs=n_out, block_size=bs, device=dev
    )
    kv = [torch.randint(-128, 127, (num_blocks, kv_page), dtype=torch.int8, device=dev)
          for _ in range(2)]
    slots = torch.arange(2 * bs, 3 * bs, device=dev)
    token_ids = torch.randint(0, 150000, (bs,), device=dev)
    slot_rows.write(slots=slots, scores=torch.randn(bs, n_out, device=dev),
                    token_ids=token_ids)
    caches = _kv_caches(kv, [[0], [1]])  # KV only: no probe tensor
    _, worker = _make_offload_worker(
        caches, page_bytes=2 * kv_page, blocks_per_chunk=1, num_chunks=4
    )
    worker.submit_store(
        1, resolve_device_pointers(_spec([2]), caches), CPULoadStoreSpec([0])
    )
    _wait(worker, 1)
    worker.submit_load(
        2, CPULoadStoreSpec([0]), resolve_device_pointers(_spec([5]), caches)
    )
    _wait(worker, 2)
    worker.shutdown()
    # the token id check on the host copy of the rows (a device assert on CUDA)
    host = ProbeOutputScores(
        num_slots=num_blocks * bs, n_outputs=n_out, block_size=bs,
        device=torch.device("cpu"),
    )
    host.packed_rows.copy_(slot_rows.packed_rows.cpu())
    with pytest.raises(RuntimeError, match="do not belong to the reused prefix"):
        host.gather(
            slots=torch.arange(5 * bs, 6 * bs), expected_token_ids=token_ids.cpu()
        )
