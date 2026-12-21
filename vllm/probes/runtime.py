# SPDX-License-Identifier: Apache-2.0
"""GPU probe fold with decoupled checkpoint-based state storage:
- ``ProbeOutputScores`` stores scalar folded scores (``output_width``) per KV slot.
- ``ProbeCheckpointPool`` stores sparse fold states mirroring Mamba blocks (hybrid
  SSM models) or block-aligned KV pages (pure-attention models), eliminating prefix
  fold replay on cache hits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.probes.checkpoint_pool import (
    DISCARD_CKPT_SLOT,
    ProbeCheckpointPool,
)
from vllm.probes.pd import pack_probe_state, unpack_probe_state
from vllm.probes.rows import OPEN_ROW

if TYPE_CHECKING:
    from vllm.probes.loader import ProbePack

# Slots of the null KV block (block 0): the block pool never hands it to a request,
# so no cached prefix reads it. Padding rows write there.
DISCARD_SLOT = 0

# Rows are padded to 8 bytes, so a row copies as whole 8-byte words.
_ROW_ALIGN_BYTES = 8

_PROBE_GRAPH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)

# the fold cap of a request with no length budget
_NO_FOLD_CAP = 1 << 62


@dataclass
class _FoldGraph:
    graph: torch.cuda.CUDAGraph
    bucket_b: int
    stride: int
    # Static input buffers: (buffer, pad_fill_value_or_None, is_token_dim).
    inputs: dict[str, tuple[torch.Tensor, int | bool | None, bool]]
    constants: tuple[torch.Tensor, ...]
    output: torch.Tensor

    def replay(self, active_b: int, **values: torch.Tensor) -> torch.Tensor:
        active_rows = active_b * self.stride
        for name, (buf, pad_val, is_token_dim) in self.inputs.items():
            src = values[name]
            n = active_rows if is_token_dim else active_b
            buf[:n].copy_(src[:n] if src.shape[0] > n else src)
            if pad_val is not None and n < buf.shape[0]:
                buf[n:].fill_(pad_val)
        self.graph.replay()
        return self.output[:active_rows].clone()


def _packed_row_words(n_outputs: int) -> int:
    words_per_align = _ROW_ALIGN_BYTES // 4
    return -(-(n_outputs + 1) // words_per_align) * words_per_align


def packed_row_bytes(n_outputs: int) -> int:
    """Bytes of one stored output row: scalar scores, token id, padding."""
    return _packed_row_words(n_outputs) * 4


def _h2d_int64(values: Any, device: torch.device) -> torch.Tensor:
    """Stage a host int64 list/nested-list in pinned memory (CachingHostAllocator)
    and enqueue a non-blocking H2D DMA on the current CUDA stream."""
    pin = device.type == "cuda"
    return torch.tensor(values, dtype=torch.int64, pin_memory=pin).to(
        device, non_blocking=pin
    )


def _h2d_numpy_int64(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Move a host int64 NumPy array to ``device`` via pinned staging on CUDA."""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64))
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def _d2h_pinned(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a tensor to pinned host memory on CUDA so D2H stays async."""
    if tensor.device.type != "cuda":
        return tensor.to("cpu")
    return torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True).copy_(
        tensor, non_blocking=True
    )


def _masked_amax_rows(rows: torch.Tensor) -> torch.Tensor:
    """Exact ``[1, P]`` FP32 masked maximum over ``[N, P]`` rows (NaN when an
    entire column is non-finite)."""
    rows_f32 = rows.to(torch.float32)
    if rows_f32.shape[0] == 0:
        return rows_f32.new_full((1, rows_f32.shape[1]), float("nan"))
    finite = torch.isfinite(rows_f32)
    mx = torch.where(finite, rows_f32, float("-inf")).amax(dim=0, keepdim=True)
    return torch.where(finite.any(dim=0, keepdim=True), mx, float("nan"))


class ProbeOutputScores:
    """Per-KV-slot folded output scores (`[num_slots, aligned(P + 1)]`) with a
    token-ID guard that catches KV filled without the probe forward."""

    def __init__(
        self, *, num_slots: int, n_outputs: int, block_size: int, device: torch.device
    ) -> None:
        self.num_slots = int(num_slots)
        self.n_outputs = int(n_outputs)
        self.block_size = int(block_size)
        # words [0, P) are fp32 scalar scores, word P the token id; -1 matches no token
        self.packed_rows = torch.full(
            (self.num_slots, _packed_row_words(self.n_outputs)),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._scores = self.packed_rows.view(torch.float32)[:, : self.n_outputs]
        self._token_ids = self.packed_rows[:, self.n_outputs]

    def write(
        self, *, slots: torch.Tensor, scores: torch.Tensor, token_ids: torch.Tensor
    ) -> None:
        """Store row r's output scores and token id at KV slot ``slots[r]``; a
        negative slot (padding / rejected draft) goes to DISCARD_SLOT."""
        slots = slots.to(torch.int64)
        slots = torch.where(slots < 0, DISCARD_SLOT, slots)
        torch._assert_async(
            (slots < self.num_slots).all(), "probe slot write outside the KV slots"
        )
        self._scores.index_copy_(0, slots, scores.to(torch.float32))
        self._token_ids.index_copy_(0, slots, token_ids.to(torch.int32))

    def gather(
        self, *, slots: torch.Tensor, expected_token_ids: torch.Tensor
    ) -> torch.Tensor:
        """Scalar output scores ``[R, P]`` at ``slots`` with matching token ids."""
        slots = slots.to(torch.int64)
        torch._assert_async(
            ((slots >= self.block_size) & (slots < self.num_slots)).all(),
            "probe slot gather outside the KV slots",
        )
        stored = self._token_ids.index_select(0, slots)
        torch._assert_async(
            (stored == expected_token_ids.to(torch.int32)).all(),
            "probe output scores do not belong to the reused prefix: a path filled "
            "these KV slots without the probe forward",
        )
        return self._scores.index_select(0, slots)

    def copy_blocks(self, copies: Sequence[tuple[int, int]]) -> None:
        """Copy-on-write of partial prefix-hit blocks: the rows move with the KV."""
        if not copies:
            return
        pairs = np.asarray(copies, dtype=np.int64)
        offsets = np.arange(self.block_size, dtype=np.int64)
        src = (pairs[:, 0:1] * self.block_size + offsets).reshape(-1)
        dst = (pairs[:, 1:2] * self.block_size + offsets).reshape(-1)
        device = self.packed_rows.device
        idx = _h2d_numpy_int64(np.stack((src, dst), axis=0), device)
        src_t, dst_t = idx[0], idx[1]
        self.packed_rows.index_copy_(0, dst_t, self.packed_rows.index_select(0, src_t))


@dataclass
class _PendingPrefixLoad:
    req_index: int
    prefix_len: int
    last_token_id: int
    ckpt_block_id: int
    # Non-None only when prompt scores are requested (gathered from ProbeOutputScores).
    gather_token_ids: np.ndarray | None = None
    gather_slots: np.ndarray | None = None


@dataclass
class ProbeStep:
    """One forward's fold output, on the GPU until the async copy."""

    req_ids: list[str]
    # [num_reqs] first position of each request's rows, on the GPU
    start_positions: torch.Tensor
    # [num_reqs + 1] row offsets into aggregated (CPU)
    query_start_loc: np.ndarray
    # [T, P] folded values of this forward's rows
    aggregated: torch.Tensor
    # request id -> [n, P] (or [1, P] when reduced) scalar prompt scores gathered
    # from ProbeOutputScores
    prompt_gathers: dict[str, torch.Tensor] = field(default_factory=dict)
    # request id -> covered prefix span_len for GPU-reduced prompt_gathers
    prompt_gather_lens: dict[str, int] = field(default_factory=dict)
    # which requests return rows
    wanted: list[bool] = field(default_factory=list)
    # [num_reqs] committed rows of a verify, on the GPU; None when all rows commit
    commit_lens: torch.Tensor | None = None
    # GPU-reduced prompt chunks: req_id -> (start_pos, span_len, row_idx)
    reduced_prompt_meta: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    # [K, P] FP32 stacked reduced prompt chunks on GPU (None when none reduced)
    reduced_prompt_rows: torch.Tensor | None = None
    # When reduced_prompt_rows is set: req_id -> (lo, hi, start_offset) in
    # unreduced_rows for any remaining unreduced/output rows of wanted requests.
    unreduced_slices: dict[str, tuple[int, int, int]] | None = None
    unreduced_rows: torch.Tensor | None = None
    # PD prefill exports: req_id -> (prefix_len, last_token_id, prompt_len, state_row)
    pd_exports: dict[str, tuple[int, int, int, torch.Tensor | None]] = field(
        default_factory=dict
    )
    # [num_reqs, P] score of the span each request has open after this step, for
    # the end of the request; None when no span probe is loaded
    open_rows: torch.Tensor | None = None
    # which requests may report open_rows (not PD prefills, whose decode goes on)
    open_wanted: list[bool] = field(default_factory=list)
    # per request: the folded length where its length budget ends; open_rows are
    # read there when a verify run is accepted past it
    open_caps: list[int] = field(default_factory=list)


class ProbeRuntime:
    """Fold state per request slot plus decoupled sparse checkpoint pool and
    per-KV-slot scalar output scores."""

    def __init__(
        self,
        *,
        pack: ProbePack,
        max_num_reqs: int,
        num_slots: int,
        block_size: int,
        kv_group_id: int,
        device: torch.device,
        mamba_group_id: int | None = None,
        mamba_block_size: int | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        self.pack = pack
        self.device = device
        self.kv_group_id = kv_group_id
        self.block_size = int(block_size)
        self.num_blocks = int(num_slots) // self.block_size
        self._probe_set = pack.probe_set
        self.max_num_reqs = int(max_num_reqs)
        # Store scalar folded outputs (output_width), not raw projections.
        self.slot_scores = ProbeOutputScores(
            num_slots=num_slots,
            n_outputs=self._probe_set.output_width,
            block_size=self.block_size,
            device=device,
        )
        self.mamba_group_id = mamba_group_id
        self.mamba_block_size = (
            int(mamba_block_size) if mamba_block_size is not None else None
        )
        if self.mamba_group_id is not None:
            assert self.mamba_block_size is not None and self.mamba_block_size > 0
            self.ckpt_group_id = self.mamba_group_id
            self.ckpt_stride = self.mamba_block_size
        else:
            self.ckpt_group_id = self.kv_group_id
            self.ckpt_stride = self.block_size
        self.checkpoint_pool = ProbeCheckpointPool(
            num_slots=self.num_blocks,
            state_width=self._probe_set.state_width,
            device=device,
        )
        # Dedicated discard row past [0, max_num_reqs - 1] for padded CUDA-graph lanes.
        self._discard_req_idx = self.max_num_reqs
        self._slot_lengths = torch.full(
            (self.max_num_reqs + 1,), -1, dtype=torch.int64, device=device
        )
        self._slot_lengths[self._discard_req_idx] = 0
        self._state = self._probe_set.initial_state(self.max_num_reqs + 1)
        self._initial_state = self._probe_set.initial_state(1)
        self._use_cuda_graph = bool(use_cuda_graph)
        self._graph_buckets: tuple[int, ...] = _PROBE_GRAPH_BUCKETS
        self._graph_pool = None
        self._graph_stream: torch.cuda.Stream | None = None
        self._decode_graphs: dict[tuple, _FoldGraph] = {}
        self._verify_graphs: dict[tuple, _FoldGraph] = {}
        # Lazily allocated on first PD Decode restore (0 pinned bytes for non-PD).
        self._pd_state_pin: torch.Tensor | None = None
        self._pd_len_pin: torch.Tensor | None = None
        self._wants = np.zeros(self.max_num_reqs, dtype=bool)
        self._reduce_prompt = np.zeros(self.max_num_reqs, dtype=bool)
        self._prompt_lens = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pending_loads: list[_PendingPrefixLoad] = []
        # CPU-only live Mamba blocks per request: zeroes superseded columns on
        # speculative relocation so prefill checkpoints never race or clobber.
        self._mamba_blocks: list[list[int]] = [[] for _ in range(self.max_num_reqs)]
        self._mamba_block_col: list[dict[int, int]] = [
            {} for _ in range(self.max_num_reqs)
        ]
        # PD prefill export tracking per request slot (-1 = not exporting).
        self._pd_export_target = np.full(self.max_num_reqs, -1, dtype=np.int64)
        self._pd_prompt_len = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pd_export_last_token = np.full(self.max_num_reqs, -1, dtype=np.int64)
        # PD prefills hand their open span to the decode side instead of scoring it
        self._pd_prefill = np.zeros(self.max_num_reqs, dtype=bool)
        # prompt + max_tokens - 1: the folded length at which a request's budget ends
        self._fold_caps = np.full(self.max_num_reqs, _NO_FOLD_CAP, dtype=np.int64)
        self._open_spans = bool(getattr(self._probe_set, "scores_open_spans", False))
        # Warmup's synthetic requests claim computed KV no forward wrote;
        # skip while suspended.
        self.suspended = False

    @property
    def ckpt_offload_tensor(self) -> torch.Tensor:
        """Device checkpoint tensor for OffloadingConnector (1-to-1 with blocks)."""
        return self.checkpoint_pool.packed_rows

    def warm_up(
        self,
        *,
        max_rows: int,
        max_decode_batch: int,
        verify: bool,
        min_rows: int = 32768,
        verify_strides: Sequence[int] = (),
        ckpt_block_table: torch.Tensor | None = None,
    ) -> None:
        """Compile the fold's Triton kernels before serving via goodfire-inference
        and pre-capture decode/verify CUDA graphs when graph mode is enabled."""
        import goodfire_inference

        goodfire_inference.warm_up(
            self._probe_set,
            max_prefill_tokens=max_rows,
            max_decode_batch=max_decode_batch,
            verify=verify,
            checkpoints=True,
            input_id_dtypes=(torch.int32,),
            cu_seqlens_dtypes=(torch.int32,),
            fold_length_dtypes=(torch.int64,),
            min_prefill_tokens=min_rows,
        )
        # Compile the masked checkpoint write kernel with a no-op DISCARD_CKPT_SLOT.
        zero = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.checkpoint_pool.write(
            slots=zero,
            states=self._initial_state,
            prefix_lens=zero,
            last_token_ids=zero,
        )
        self.capture_graphs(
            max_decode_batch=max_decode_batch,
            verify_strides=verify_strides,
            ckpt_block_table=ckpt_block_table,
        )

    def capture_graphs(
        self,
        *,
        max_decode_batch: int,
        verify_strides: Sequence[int] = (),
        ckpt_block_table: torch.Tensor | None = None,
        scores_dtype: torch.dtype = torch.float32,
        input_ids_dtype: torch.dtype = torch.int32,
    ) -> None:
        """Pre-capture bucketed decode and verify CUDA graphs during startup."""
        if not self._can_use_cuda_graph() or max_decode_batch <= 0:
            return
        buckets: list[int] = []
        for b in self._graph_buckets:
            buckets.append(b)
            if b >= max_decode_batch:
                break
        ckpt_blk_div = (
            self.mamba_block_size
            if self.mamba_group_id is not None
            else self.block_size
        )
        assert ckpt_blk_div is not None
        tbl_key = (
            (int(ckpt_block_table.data_ptr()), tuple(ckpt_block_table.shape))
            if ckpt_block_table is not None
            else None
        )
        strides = tuple(
            dict.fromkeys(
                int(s) for s in verify_strides if 0 < int(s) <= self.ckpt_stride
            )
        )
        for bucket_b in buckets:
            d_key = (bucket_b, scores_dtype, input_ids_dtype, tbl_key)
            if d_key not in self._decode_graphs:
                self._decode_graphs[d_key] = self._build_decode_graph(
                    bucket_b=bucket_b,
                    scores_dtype=scores_dtype,
                    input_ids_dtype=input_ids_dtype,
                    ckpt_block_table=ckpt_block_table,
                    ckpt_blk_div=ckpt_blk_div,
                )
            for stride in strides:
                v_key = (bucket_b, stride, scores_dtype, input_ids_dtype, tbl_key)
                if v_key not in self._verify_graphs:
                    self._verify_graphs[v_key] = self._build_verify_graph(
                        bucket_b=bucket_b,
                        stride=stride,
                        scores_dtype=scores_dtype,
                        input_ids_dtype=input_ids_dtype,
                        ckpt_block_table=ckpt_block_table,
                        ckpt_blk_div=ckpt_blk_div,
                    )
        # Restore discard slots touched by warmup so warm_up() stays side-effect-free.
        self._state[self._discard_req_idx].copy_(self._initial_state[0])
        self.slot_scores.packed_rows[DISCARD_SLOT].fill_(-1)

    def _ckpt_block_id(
        self,
        n: int,
        block_ids: Sequence[int],
        mamba_block_ids: Sequence[int] | None,
    ) -> int:
        if self.mamba_group_id is not None:
            assert mamba_block_ids is not None and self.mamba_block_size is not None
            return int(mamba_block_ids[(n - 1) // self.mamba_block_size])
        return int(block_ids[(n - 1) // self.block_size])

    def add_request(
        self,
        *,
        req_index: int,
        wants_rows: bool,
        num_computed_tokens: int,
        token_ids: Sequence[int],
        block_ids: Sequence[int],
        wants_prompt_rows: bool = True,
        reduce_prompt_rows: bool = False,
        prompt_len: int | None = None,
        mamba_block_ids: Sequence[int] | None = None,
        pd_export_prefix_len: int | None = None,
        pd_handoff: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """New or resumed request: restores PD handoff state when provided, else
        loads 1 checkpoint row on prefix hit (no replay)."""
        p_len = len(token_ids) if prompt_len is None else int(prompt_len)
        self._wants[req_index] = wants_rows
        self._reduce_prompt[req_index] = bool(
            wants_rows and wants_prompt_rows and reduce_prompt_rows
        )
        self._prompt_lens[req_index] = p_len
        if self.mamba_group_id is not None and mamba_block_ids is not None:
            self._mamba_blocks[req_index] = []
            self._mamba_block_col[req_index] = {}
            self.append_mamba_blocks(req_index, mamba_block_ids)
        self._pd_prefill[req_index] = pd_export_prefix_len is not None
        self._fold_caps[req_index] = (
            _NO_FOLD_CAP if max_tokens is None else p_len + int(max_tokens) - 1
        )
        if pd_export_prefix_len is not None:
            target = int(pd_export_prefix_len)
            self._pd_export_target[req_index] = target
            self._pd_prompt_len[req_index] = len(token_ids)
            self._pd_export_last_token[req_index] = (
                int(token_ids[target - 1]) if target > 0 else -1
            )
        else:
            self._pd_export_target[req_index] = -1
            self._pd_prompt_len[req_index] = 0
            self._pd_export_last_token[req_index] = -1

        n = int(num_computed_tokens)
        if pd_handoff is not None:
            last_tok = int(token_ids[n - 1]) if n > 0 else None
            state_np = unpack_probe_state(
                pd_handoff,
                expected_hash=self.pack.identity.checkpoint_hash,
                expected_prefix_len=n,
                expected_last_token_id=last_tok,
                state_width=self._probe_set.state_width,
            )
            if state_np is not None:
                assert last_tok is not None
                if self._pd_state_pin is None or self._pd_len_pin is None:
                    pin = self.device.type == "cuda"
                    self._pd_state_pin = torch.empty(
                        (self.max_num_reqs, self._probe_set.state_width),
                        dtype=self._state.dtype,
                        pin_memory=pin,
                    )
                    self._pd_len_pin = torch.empty(
                        (self.max_num_reqs,), dtype=torch.int64, pin_memory=pin
                    )
                self._pd_state_pin[req_index].copy_(torch.from_numpy(state_np))
                self._state[req_index].copy_(
                    self._pd_state_pin[req_index], non_blocking=True
                )
                self._pd_len_pin[req_index] = n
                self._slot_lengths[req_index : req_index + 1].copy_(
                    self._pd_len_pin[req_index : req_index + 1], non_blocking=True
                )
                if (n % self.ckpt_stride) == 0:
                    ckpt_block_id = self._ckpt_block_id(n, block_ids, mamba_block_ids)
                    meta = _h2d_int64([ckpt_block_id, n, last_tok], self.device)
                    self.checkpoint_pool.write(
                        slots=meta[0:1],
                        states=self._state[req_index : req_index + 1],
                        prefix_lens=meta[1:2],
                        last_token_ids=meta[2:3],
                    )
            return

        if n <= 0:
            return
        ckpt_block_id = self._ckpt_block_id(n, block_ids, mamba_block_ids)
        gather_ids = None
        gather_slots = None
        if wants_rows and wants_prompt_rows:
            gather_n = min(n, p_len) if self._reduce_prompt[req_index] else n
            if gather_n > 0:
                positions = np.arange(gather_n, dtype=np.int64)
                blocks = np.asarray(block_ids, dtype=np.int64)
                gather_slots = blocks[positions // self.block_size] * self.block_size + (
                    positions % self.block_size
                )
                gather_ids = np.asarray(token_ids[:gather_n], dtype=np.int64)
        self._pending_loads.append(
            _PendingPrefixLoad(
                req_index=req_index,
                prefix_len=n,
                last_token_id=int(token_ids[n - 1]),
                ckpt_block_id=ckpt_block_id,
                gather_token_ids=gather_ids,
                gather_slots=gather_slots,
            )
        )

    def append_mamba_blocks(
        self, req_index: int, new_block_ids: Sequence[int]
    ) -> None:
        if self.mamba_group_id is None:
            return
        blocks = self._mamba_blocks[req_index]
        col_map = self._mamba_block_col[req_index]
        for raw_bid in new_block_ids:
            bid = int(raw_bid)
            new_col = len(blocks)
            blocks.append(bid)
            if bid > 0:
                if (old_col := col_map.get(bid)) is not None:
                    blocks[old_col] = 0
                col_map[bid] = new_col

    def copy_blocks(self, copies: Sequence[Any]) -> None:
        pairs = [(int(c.src_block_id), int(c.dst_block_id)) for c in copies]
        self.slot_scores.copy_blocks(pairs)
        self.checkpoint_pool.copy_blocks(pairs)

    def process(
        self,
        input_batch: Any,
        slot_mappings: torch.Tensor,
        num_computed_tokens_gpu: torch.Tensor,
        num_rejected: torch.Tensor | None = None,
        ckpt_block_table: torch.Tensor | None = None,
    ) -> ProbeStep:
        """Fold one forward: O(1) prefix checkpoint loads first, then fold this step's
        rows, write scalar output scores, and export any crossed checkpoints inline."""
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        idx_np = input_batch.idx_mapping_np[:num_reqs]
        req_index_of = {int(idx): b for b, idx in enumerate(idx_np)}
        prompt_gathers: dict[str, torch.Tensor] = {}
        prompt_gather_lens: dict[str, int] = {}
        if self._pending_loads:
            pending, self._pending_loads = self._pending_loads, []
            req_indices_l: list[int] = []
            prefix_lens_l: list[int] = []
            last_tokens_l: list[int] = []
            ckpt_blocks_l: list[int] = []
            for item in pending:
                batch_row = req_index_of.get(item.req_index)
                assert batch_row is not None, (
                    "probe prefix load for an unscheduled request"
                )
                req_indices_l.append(item.req_index)
                prefix_lens_l.append(item.prefix_len)
                last_tokens_l.append(item.last_token_id)
                ckpt_blocks_l.append(item.ckpt_block_id)
            meta = _h2d_int64(
                [req_indices_l, prefix_lens_l, last_tokens_l, ckpt_blocks_l],
                self.device,
            )
            req_t, pref_t, tok_t, blk_t = meta[0], meta[1], meta[2], meta[3]
            loaded = self.checkpoint_pool.load(
                slots=blk_t,
                expected_prefix_lens=pref_t,
                expected_last_token_ids=tok_t,
            )
            self._state.index_copy_(0, req_t, loaded)
            self._slot_lengths.index_copy_(0, req_t, pref_t)

            # Gather scalar prompt scores only for requests that ask for them (no fold).
            for item in pending:
                if item.gather_token_ids is not None and item.gather_slots is not None:
                    batch_row = req_index_of[item.req_index]
                    gathered_meta = _h2d_numpy_int64(
                        np.stack((item.gather_token_ids, item.gather_slots), axis=0),
                        self.device,
                    )
                    tids, gslots = gathered_meta[0], gathered_meta[1]
                    gathered = self.slot_scores.gather(
                        slots=gslots, expected_token_ids=tids
                    )
                    req_id = input_batch.req_ids[batch_row]
                    if self._reduce_prompt[item.req_index]:
                        gathered = _masked_amax_rows(gathered)
                        prompt_gather_lens[req_id] = int(item.gather_token_ids.shape[0])
                    prompt_gathers[req_id] = gathered

        scores = self.pack.assemble(num_tokens)
        input_ids = input_batch.input_ids[:num_tokens]
        slots = slot_mappings[self.kv_group_id, :num_tokens]
        cu_seqlens = input_batch.query_start_loc[: num_reqs + 1]
        commit_lens = None
        if num_rejected is not None and input_batch.num_draft_tokens > 0:
            commit_lens, slots = self._committed(
                cu_seqlens, num_rejected[:num_reqs], slots, num_tokens
            )
        idx = input_batch.idx_mapping[:num_reqs].to(torch.int64)
        prefix = num_computed_tokens_gpu.index_select(0, idx).to(torch.int64)
        qsl_np = input_batch.query_start_loc_np[: num_reqs + 1]

        batch_computed_np = getattr(input_batch, "num_computed_tokens_np", None)
        pd_exports: dict[str, tuple[int, int, int, torch.Tensor | None]] = {}
        mid_fold_exports: list[tuple[str, int, int, int, int]] = []
        post_fold_exports: list[tuple[str, int, int, int, int]] = []
        if num_reqs > 0 and bool((self._pd_export_target[idx_np] >= 0).any()):
            prefix_cpu = (
                batch_computed_np[:num_reqs]
                if batch_computed_np is not None
                else prefix.cpu().numpy()
            )
            for b, req_index_raw in enumerate(idx_np):
                req_index = int(req_index_raw)
                target = int(self._pd_export_target[req_index])
                if target < 0:
                    continue
                start = int(prefix_cpu[b])
                qlen = int(qsl_np[b + 1] - qsl_np[b])
                end = start + qlen
                prompt_len = int(self._pd_prompt_len[req_index])
                if end < prompt_len:
                    continue
                req_id = input_batch.req_ids[b]
                last_tok = int(self._pd_export_last_token[req_index])
                if target == 0:
                    pd_exports[req_id] = (0, -1, prompt_len, None)
                elif target == start:
                    pd_exports[req_id] = (
                        target,
                        last_tok,
                        prompt_len,
                        self._state[req_index].clone(),
                    )
                elif target < end:
                    assert target > start, (target, start)
                    mid_fold_exports.append(
                        (
                            req_id,
                            target,
                            last_tok,
                            prompt_len,
                            int(qsl_np[b]) + (target - start) - 1,
                        )
                    )
                else:
                    assert target == end, (target, end)
                    post_fold_exports.append(
                        (req_id, req_index, target, last_tok, prompt_len)
                    )
                self._pd_export_target[req_index] = -1

        all_continuing = (
            bool((batch_computed_np[:num_reqs] > 0).all())
            if batch_computed_np is not None
            else not input_batch.has_prefill
        )
        decode_only = (
            num_reqs > 0
            and commit_lens is None
            and all_continuing
            and not mid_fold_exports
            and num_tokens == num_reqs
            and bool((np.diff(qsl_np) == 1).all())
        )
        ckpt_blk_div = (
            self.mamba_block_size
            if self.mamba_group_id is not None
            else self.block_size
        )
        assert ckpt_blk_div is not None

        open_rows = None
        # A verify run past the length budget folds tokens the request drops, so read
        # its open span at the budget (rare).
        open_from: torch.Tensor | None = None
        if self._open_spans and commit_lens is not None and num_reqs > 0:
            caps_np = self._fold_caps[idx_np]
            ends_np = (
                batch_computed_np[:num_reqs] + np.diff(qsl_np)
                if batch_computed_np is not None
                else None
            )
            if ends_np is None or bool((ends_np > caps_np).any()):
                open_from = torch.where(
                    (prefix == 0)[:, None],
                    self._initial_state,
                    self._state.index_select(0, idx),
                )
        if decode_only:
            aggregated = self._dispatch_decode(
                scores=scores,
                input_ids=input_ids,
                idx=idx,
                prefix=prefix,
                slots=slots,
                ckpt_block_table=ckpt_block_table,
                ckpt_blk_div=ckpt_blk_div,
            )
            if self._open_spans:
                width = self._probe_set.output_width
                aggregated, open_rows = aggregated[:, :width].contiguous(), aggregated[:, width:]
        else:
            # Verify-only (no prefill) and ckpt_stride >= max query len: zero host sync!
            qlens_v = np.diff(qsl_np) if num_reqs > 0 else np.empty(0, dtype=np.int64)
            max_qlen = int(qlens_v.max()) if num_reqs > 0 else 0
            sync_free_verify = (
                commit_lens is not None
                and not input_batch.has_prefill
                and not mid_fold_exports
                and self.ckpt_stride >= max_qlen
            )
            if sync_free_verify:
                assert commit_lens is not None
                uniform_stride = (
                    max_qlen
                    if max_qlen > 0 and bool((qlens_v == max_qlen).all())
                    else 0
                )
                aggregated = self._dispatch_verify(
                    scores=scores,
                    input_ids=input_ids,
                    idx=idx,
                    prefix=prefix,
                    slots=slots,
                    cu_seqlens=cu_seqlens,
                    commit_lens=commit_lens,
                    ckpt_block_table=ckpt_block_table,
                    ckpt_blk_div=ckpt_blk_div,
                    uniform_stride=uniform_stride,
                )
            else:
                # Prefill or mixed batch: plan prefill boundaries on CPU and
                # decode/verify boundaries on GPU (-1 sentinel) with zero host
                # sync whenever CPU start positions are available.
                is_prefilling_np = getattr(input_batch, "is_prefilling_np", None)
                num_draft_per_req = getattr(
                    input_batch, "num_draft_tokens_per_req", None
                )
                qlens_np = np.diff(qsl_np)
                can_plan_zero_sync = False
                pref_b_list: list[int] = []
                dec_b_list: list[int] = []
                if batch_computed_np is not None:
                    if is_prefilling_np is not None:
                        can_plan_zero_sync = True
                        for b in range(num_reqs):
                            has_draft = (
                                num_draft_per_req is not None
                                and int(num_draft_per_req[b]) > 0
                            )
                            if bool(is_prefilling_np[b]) and not has_draft:
                                pref_b_list.append(b)
                            else:
                                if int(qlens_np[b]) > self.ckpt_stride:
                                    can_plan_zero_sync = False
                                    break
                                dec_b_list.append(b)
                    elif commit_lens is None:
                        can_plan_zero_sync = True
                        pref_b_list = list(range(num_reqs))

                if can_plan_zero_sync:
                    assert batch_computed_np is not None
                    stride = self.ckpt_stride
                    pref_rows_cpu: list[int] = []
                    pref_lens_cpu: list[int] = []
                    pref_reqs_cpu: list[int] = []
                    for b in pref_b_list:
                        start = int(batch_computed_np[b])
                        qlen = int(qlens_np[b])
                        row_offset = int(qsl_np[b])
                        req_idx = int(idx_np[b])
                        first_mult = ((start // stride) + 1) * stride
                        end_pos = start + qlen
                        for m in range(first_mult, end_pos + 1, stride):
                            pref_rows_cpu.append(row_offset + (m - start) - 1)
                            pref_lens_cpu.append(m)
                            pref_reqs_cpu.append(req_idx)

                    pref_count = len(pref_rows_cpu)
                    use_cpu_mamba_blks = (
                        pref_count > 0
                        and self.mamba_group_id is not None
                        and all(self._mamba_blocks[r] for r in pref_reqs_cpu)
                    )
                    pref_rows: torch.Tensor | None = None
                    pref_lens: torch.Tensor | None = None
                    pref_reqs: torch.Tensor | None = None
                    pref_blks: torch.Tensor | None = None
                    if pref_count > 0:
                        if use_cpu_mamba_blks:
                            pref_blks_cpu = [
                                self._mamba_blocks[r][c]
                                if c < len(self._mamba_blocks[r])
                                else 0
                                for r, m in zip(pref_reqs_cpu, pref_lens_cpu)
                                for c in ((m - 1) // ckpt_blk_div,)
                            ]
                            pref_meta = _h2d_int64(
                                [pref_rows_cpu, pref_lens_cpu, pref_blks_cpu],
                                self.device,
                            )
                            pref_rows, pref_lens, pref_blks = (
                                pref_meta[0],
                                pref_meta[1],
                                pref_meta[2],
                            )
                        elif ckpt_block_table is not None:
                            pref_meta = _h2d_int64(
                                [pref_rows_cpu, pref_lens_cpu, pref_reqs_cpu],
                                self.device,
                            )
                            pref_rows, pref_lens, pref_reqs = (
                                pref_meta[0],
                                pref_meta[1],
                                pref_meta[2],
                            )
                        else:
                            pref_meta = _h2d_int64(
                                [pref_rows_cpu, pref_lens_cpu], self.device
                            )
                            pref_rows, pref_lens = pref_meta[0], pref_meta[1]

                    dec_b: torch.Tensor | None = None
                    dec_rows: torch.Tensor | None = None
                    dec_crossed: torch.Tensor | None = None
                    dec_boundary: torch.Tensor | None = None
                    if dec_b_list:
                        dec_b = _h2d_int64(dec_b_list, self.device)
                        dec_prefix = prefix.index_select(0, dec_b)
                        if commit_lens is not None:
                            dec_eff_len = commit_lens.index_select(0, dec_b)
                        else:
                            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
                            dec_eff_len = lengths.index_select(0, dec_b)
                        dec_post = dec_prefix + dec_eff_len
                        dec_crossed = (dec_prefix // stride) != (dec_post // stride)
                        dec_boundary = (dec_post // stride) * stride
                        dec_step = (dec_boundary - dec_prefix - 1).clamp(min=0)
                        dec_starts = cu_seqlens[:-1].to(torch.int64).index_select(
                            0, dec_b
                        )
                        dec_rows = torch.where(dec_crossed, dec_starts + dec_step, -1)

                    export_rows = (
                        _h2d_int64(
                            [row for _, _, _, _, row in mid_fold_exports], self.device
                        )
                        if mid_fold_exports
                        else None
                    )
                    row_parts = [
                        p for p in (pref_rows, dec_rows, export_rows) if p is not None
                    ]
                    all_ckpt_rows = (
                        row_parts[0]
                        if len(row_parts) == 1
                        else (torch.cat(row_parts) if row_parts else None)
                    )
                    aggregated, _, checkpoints = self._fold_with_checkpoints(
                        scores=scores,
                        req_indices=idx,
                        cu_seqlens=cu_seqlens,
                        prefix=prefix,
                        input_ids=input_ids,
                        fold_lens=commit_lens,
                        checkpoint_rows=all_ckpt_rows,
                    )
                    self.slot_scores.write(
                        slots=slots, scores=aggregated, token_ids=input_ids
                    )
                    cursor = 0
                    if pref_count > 0:
                        assert pref_rows is not None and pref_lens is not None
                        b_tokens = input_ids.index_select(0, pref_rows)
                        if pref_blks is not None:
                            blk_ids = pref_blks
                        elif ckpt_block_table is not None:
                            assert pref_reqs is not None
                            blk_col = ((pref_lens - 1) // ckpt_blk_div).clamp(min=0)
                            blk_ids = ckpt_block_table[pref_reqs, blk_col].to(
                                torch.int64
                            )
                        else:
                            blk_ids = (
                                slots.index_select(0, pref_rows).to(torch.int64)
                                // self.block_size
                            )
                        self.checkpoint_pool.write(
                            slots=blk_ids,
                            states=checkpoints[:pref_count],
                            prefix_lens=pref_lens,
                            last_token_ids=b_tokens,
                        )
                        cursor = pref_count
                    if dec_b_list:
                        assert (
                            dec_b is not None
                            and dec_rows is not None
                            and dec_crossed is not None
                            and dec_boundary is not None
                        )
                        dec_count = len(dec_b_list)
                        safe_dec_rows = dec_rows.clamp(min=0)
                        if ckpt_block_table is not None:
                            dec_reqs = idx.index_select(0, dec_b)
                            dec_blk_col = ((dec_boundary - 1) // ckpt_blk_div).clamp(
                                min=0
                            )
                            dec_blk_ids = ckpt_block_table[dec_reqs, dec_blk_col].to(
                                torch.int64
                            )
                        else:
                            dec_blk_ids = (
                                slots.index_select(0, safe_dec_rows).to(torch.int64)
                                // self.block_size
                            )
                        dec_dst = torch.where(
                            dec_crossed, dec_blk_ids, DISCARD_CKPT_SLOT
                        )
                        self.checkpoint_pool.write(
                            slots=dec_dst,
                            states=checkpoints[cursor : cursor + dec_count],
                            prefix_lens=dec_boundary,
                            last_token_ids=input_ids.index_select(0, safe_dec_rows),
                        )
                        cursor += dec_count
                    for i, (req_id, target, last_tok, prompt_len, _) in enumerate(
                        mid_fold_exports
                    ):
                        pd_exports[req_id] = (
                            target,
                            last_tok,
                            prompt_len,
                            checkpoints[cursor + i],
                        )
                else:
                    # Fallback when CPU start positions are unavailable or a
                    # decode/verify query spans more than one checkpoint stride.
                    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
                    owner = torch.repeat_interleave(
                        torch.arange(num_reqs, dtype=torch.int64, device=self.device),
                        lengths,
                        output_size=num_tokens,
                    )
                    offset = (
                        torch.arange(num_tokens, dtype=torch.int64, device=self.device)
                        - cu_seqlens[:-1].to(torch.int64)[owner]
                    )
                    pos_after = prefix[owner] + offset + 1
                    is_boundary = (pos_after % self.ckpt_stride) == 0
                    if commit_lens is not None:
                        is_boundary = is_boundary & (offset < commit_lens[owner])
                    ckpt_rows = is_boundary.nonzero(as_tuple=False).squeeze(-1)
                    boundary_count = int(ckpt_rows.numel())
                    if mid_fold_exports:
                        export_rows = _h2d_int64(
                            [row for _, _, _, _, row in mid_fold_exports], self.device
                        )
                        all_ckpt_rows = (
                            torch.cat((ckpt_rows, export_rows))
                            if boundary_count > 0
                            else export_rows
                        )
                    else:
                        all_ckpt_rows = ckpt_rows
                    has_ckpts = int(all_ckpt_rows.numel()) > 0
                    aggregated, _, checkpoints = self._fold_with_checkpoints(
                        scores=scores,
                        req_indices=idx,
                        cu_seqlens=cu_seqlens,
                        prefix=prefix,
                        input_ids=input_ids,
                        fold_lens=commit_lens,
                        checkpoint_rows=all_ckpt_rows if has_ckpts else None,
                    )
                    self.slot_scores.write(
                        slots=slots, scores=aggregated, token_ids=input_ids
                    )
                    if boundary_count > 0:
                        b_lens = pos_after.index_select(0, ckpt_rows)
                        b_tokens = input_ids.index_select(0, ckpt_rows)
                        blk_ids = None
                        if (
                            self.mamba_group_id is not None
                            or ckpt_block_table is not None
                        ):
                            b_reqs = idx.index_select(
                                0, owner.index_select(0, ckpt_rows)
                            )
                            blk_col = ((b_lens - 1) // ckpt_blk_div).clamp(min=0)
                            if self.mamba_group_id is not None:
                                reqs = b_reqs.tolist()
                                if all(self._mamba_blocks[r] for r in reqs):
                                    blk_ids = _h2d_int64(
                                        [
                                            self._mamba_blocks[r][c]
                                            if c < len(self._mamba_blocks[r])
                                            else 0
                                            for r, c in zip(reqs, blk_col.tolist())
                                        ],
                                        self.device,
                                    )
                            if blk_ids is None and ckpt_block_table is not None:
                                blk_ids = ckpt_block_table[b_reqs, blk_col].to(
                                    torch.int64
                                )
                        if blk_ids is None:
                            blk_ids = (
                                slots.index_select(0, ckpt_rows).to(torch.int64)
                                // self.block_size
                            )
                        self.checkpoint_pool.write(
                            slots=blk_ids,
                            states=checkpoints[:boundary_count],
                            prefix_lens=b_lens,
                            last_token_ids=b_tokens,
                        )
                    for i, (req_id, target, last_tok, prompt_len, _) in enumerate(
                        mid_fold_exports
                    ):
                        pd_exports[req_id] = (
                            target,
                            last_tok,
                            prompt_len,
                            checkpoints[boundary_count + i],
                        )

        for req_id, req_index, target, last_tok, prompt_len in post_fold_exports:
            pd_exports[req_id] = (
                target,
                last_tok,
                prompt_len,
                self._state[req_index].clone(),
            )

        req_ids = list(input_batch.req_ids[:num_reqs])
        wanted = [bool(self._wants[i]) for i in idx_np]
        reduced_prompt_meta: dict[str, tuple[int, int, int]] = {}
        reduced_prompt_rows: torch.Tensor | None = None
        unreduced_slices: dict[str, tuple[int, int, int]] | None = None
        unreduced_rows: torch.Tensor | None = None
        if (
            num_reqs > 0
            and commit_lens is None
            and bool((self._wants[idx_np] & self._reduce_prompt[idx_np]).any())
        ):
            prefix_cpu = (
                batch_computed_np[:num_reqs]
                if batch_computed_np is not None
                else prefix.cpu().numpy()
            )
            red_tensors: list[torch.Tensor] = []
            for b, req_index_raw in enumerate(idx_np):
                req_index = int(req_index_raw)
                if not (self._wants[req_index] and self._reduce_prompt[req_index]):
                    continue
                start = int(prefix_cpu[b])
                p_len = int(self._prompt_lens[req_index])
                if start >= p_len:
                    continue
                lo, hi = int(qsl_np[b]), int(qsl_np[b + 1])
                n_prompt = min(hi - lo, p_len - start)
                if n_prompt <= 0:
                    continue
                reduced_prompt_meta[req_ids[b]] = (start, n_prompt, len(red_tensors))
                red_tensors.append(_masked_amax_rows(aggregated[lo : lo + n_prompt]))
            if red_tensors:
                reduced_prompt_rows = (
                    red_tensors[0]
                    if len(red_tensors) == 1
                    else torch.cat(red_tensors, dim=0)
                )
                unreduced_slices = {}
                kept_parts: list[torch.Tensor] = []
                cursor = 0
                for b, req_id in enumerate(req_ids):
                    if not wanted[b]:
                        continue
                    lo, hi = int(qsl_np[b]), int(qsl_np[b + 1])
                    red = reduced_prompt_meta.get(req_id)
                    offset = red[1] if red is not None else 0
                    lo += offset
                    if hi > lo:
                        n_kept = hi - lo
                        kept_parts.append(aggregated[lo:hi])
                        unreduced_slices[req_id] = (cursor, cursor + n_kept, offset)
                        cursor += n_kept
                if kept_parts:
                    unreduced_rows = (
                        kept_parts[0]
                        if len(kept_parts) == 1
                        else torch.cat(kept_parts, dim=0)
                    )

        open_wanted = [w and not bool(self._pd_prefill[i]) for w, i in zip(wanted, idx_np)]
        open_caps = [int(c) for c in self._fold_caps[idx_np]]
        if not any(open_wanted):
            open_rows = None
        elif open_from is not None:
            assert commit_lens is not None
            caps = _h2d_int64(open_caps, self.device)
            open_lens = torch.minimum(
                (caps - prefix).clamp(min=0), commit_lens.to(torch.int64)
            )
            import goodfire_inference

            _, capped, _ = goodfire_inference.probe_fold_continual_prefill(
                self._probe_set,
                scores.contiguous(),
                input_ids,
                cu_seqlens.contiguous(),
                open_from.contiguous(),
                fold_lengths=open_lens,
            )
            open_rows = self._open_rows(capped)
        elif self._open_spans and open_rows is None:
            open_rows = self._open_rows(self._state.index_select(0, idx))

        return ProbeStep(
            req_ids=req_ids,
            start_positions=prefix,
            query_start_loc=np.asarray(qsl_np, dtype=np.int64),
            aggregated=aggregated,
            prompt_gathers=prompt_gathers,
            prompt_gather_lens=prompt_gather_lens,
            wanted=wanted,
            commit_lens=commit_lens,
            reduced_prompt_meta=reduced_prompt_meta,
            reduced_prompt_rows=reduced_prompt_rows,
            unreduced_slices=unreduced_slices,
            unreduced_rows=unreduced_rows,
            pd_exports=pd_exports,
            open_rows=open_rows,
            open_wanted=open_wanted,
            open_caps=open_caps,
        )

    @staticmethod
    def _committed(
        cu_seqlens: torch.Tensor,
        num_rejected: torch.Tensor,
        slots: torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Committed rows per request, and the KV slots with rejected rows sent
        to DISCARD_SLOT, so the store keeps only scores of committed tokens."""
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
        commit_lens = lengths - num_rejected.to(torch.int64)
        owner = torch.repeat_interleave(
            torch.arange(lengths.shape[0], device=lengths.device),
            lengths,
            output_size=num_tokens,
        )
        starts = cu_seqlens[owner].to(torch.int64)
        offset = torch.arange(num_tokens, device=lengths.device) - starts
        committed = offset < commit_lens[owner]
        return commit_lens, torch.where(committed, slots.to(torch.int64), -1)

    def _pick_graph_bucket(self, active_b: int) -> int | None:
        if active_b <= 0:
            return None
        return next((b for b in self._graph_buckets if active_b <= b), None)

    def _can_use_cuda_graph(self) -> bool:
        return (
            self._use_cuda_graph
            and self.device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
        )

    def _capture_graph(
        self,
        *,
        bucket_b: int,
        stride: int,
        inputs: dict[str, tuple[torch.Tensor, int | bool | None, bool]],
        body: Callable[[], torch.Tensor],
        constants: tuple[torch.Tensor, ...] = (),
    ) -> _FoldGraph:
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        if self._graph_stream is None:
            self._graph_stream = torch.cuda.Stream(device=self.device)
        current_stream = torch.cuda.current_stream(self.device)
        self._graph_stream.wait_stream(current_stream)
        with torch.cuda.stream(self._graph_stream):
            static_out = torch.empty_like(body())
        current_stream.wait_stream(self._graph_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph,
            pool=self._graph_pool,
            stream=self._graph_stream,
            capture_error_mode="thread_local",
        ):
            static_out.copy_(body())
        return _FoldGraph(
            graph=graph,
            bucket_b=bucket_b,
            stride=stride,
            inputs=inputs,
            constants=constants,
            output=static_out,
        )

    def _build_decode_graph(
        self,
        *,
        bucket_b: int,
        scores_dtype: torch.dtype,
        input_ids_dtype: torch.dtype,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
    ) -> _FoldGraph:
        dev = self.device
        inputs: dict[str, tuple[torch.Tensor, int | bool | None, bool]] = {
            "scores": (torch.zeros((bucket_b, self._probe_set.intermediate_width), dtype=scores_dtype, device=dev), None, True),
            "input_ids": (torch.zeros((bucket_b,), dtype=input_ids_dtype, device=dev), None, True),
            "idx": (torch.full((bucket_b,), self._discard_req_idx, dtype=torch.int64, device=dev), self._discard_req_idx, False),
            "prefix": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0, False),
            "slots": (torch.full((bucket_b,), DISCARD_SLOT, dtype=torch.int64, device=dev), DISCARD_SLOT, True),
        }
        bufs = {k: v[0] for k, v in inputs.items()}
        return self._capture_graph(
            bucket_b=bucket_b,
            stride=1,
            inputs=inputs,
            body=lambda: self._run_decode_body(
                scores=bufs["scores"],
                input_ids=bufs["input_ids"],
                idx=bufs["idx"],
                prefix=bufs["prefix"],
                slots=bufs["slots"],
                ckpt_block_table=ckpt_block_table,
                ckpt_blk_div=ckpt_blk_div,
                allow_discard_rows=True,
            ),
        )

    def _dispatch_decode(
        self,
        *,
        scores: torch.Tensor,
        input_ids: torch.Tensor,
        idx: torch.Tensor,
        prefix: torch.Tensor,
        slots: torch.Tensor,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
    ) -> torch.Tensor:
        batch = int(idx.shape[0])
        bucket_b = self._pick_graph_bucket(batch)
        if bucket_b is not None and self._can_use_cuda_graph():
            tbl_key = (
                (int(ckpt_block_table.data_ptr()), tuple(ckpt_block_table.shape))
                if ckpt_block_table is not None
                else None
            )
            key = (bucket_b, scores.dtype, input_ids.dtype, tbl_key)
            entry = self._decode_graphs.get(key)
            if entry is not None or torch.cuda.get_sync_debug_mode() == 0:
                if entry is None:
                    entry = self._build_decode_graph(
                        bucket_b=bucket_b,
                        scores_dtype=scores.dtype,
                        input_ids_dtype=input_ids.dtype,
                        ckpt_block_table=ckpt_block_table,
                        ckpt_blk_div=ckpt_blk_div,
                    )
                    self._decode_graphs[key] = entry
                return entry.replay(
                    batch,
                    scores=scores,
                    input_ids=input_ids,
                    idx=idx,
                    prefix=prefix,
                    slots=slots,
                )
        return self._run_decode_body(
            scores=scores,
            input_ids=input_ids,
            idx=idx,
            prefix=prefix,
            slots=slots,
            ckpt_block_table=ckpt_block_table,
            ckpt_blk_div=ckpt_blk_div,
            allow_discard_rows=False,
        )

    def _run_decode_body(
        self,
        *,
        scores: torch.Tensor,
        input_ids: torch.Tensor,
        idx: torch.Tensor,
        prefix: torch.Tensor,
        slots: torch.Tensor,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
        allow_discard_rows: bool = False,
    ) -> torch.Tensor:
        aggregated, new_state = self._decode_with_state(
            scores, input_ids, idx, prefix, allow_discard_rows=allow_discard_rows
        )
        self.slot_scores.write(slots=slots, scores=aggregated, token_ids=input_ids)
        post = prefix + 1
        at_boundary = (post % self.ckpt_stride) == 0
        if allow_discard_rows:
            at_boundary = at_boundary & (idx != self._discard_req_idx)
        if ckpt_block_table is not None:
            blk_col = ((post - 1) // ckpt_blk_div).clamp(min=0)
            safe_idx = idx.clamp(max=self.max_num_reqs - 1) if allow_discard_rows else idx
            blk_ids = ckpt_block_table[safe_idx, blk_col].to(torch.int64)
        else:
            blk_ids = slots.to(torch.int64) // self.block_size
        dst = torch.where(at_boundary, blk_ids, DISCARD_CKPT_SLOT)
        self.checkpoint_pool.write(
            slots=dst,
            states=new_state,
            prefix_lens=post,
            last_token_ids=input_ids,
        )
        if self._open_spans:
            # one row per request: the open-span scores ride the graph as extra columns
            return torch.cat((aggregated, self._open_rows(new_state)), dim=1)
        return aggregated

    def _open_rows(self, states: torch.Tensor) -> torch.Tensor:
        import goodfire_inference

        return goodfire_inference.probe_score_open_spans(self._probe_set, states)

    def _build_verify_graph(
        self,
        *,
        bucket_b: int,
        stride: int,
        scores_dtype: torch.dtype,
        input_ids_dtype: torch.dtype,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
    ) -> _FoldGraph:
        dev = self.device
        rows = bucket_b * stride
        inputs: dict[str, tuple[torch.Tensor, int | bool | None, bool]] = {
            "scores": (torch.zeros((rows, self._probe_set.intermediate_width), dtype=scores_dtype, device=dev), None, True),
            "input_ids": (torch.zeros((rows,), dtype=input_ids_dtype, device=dev), None, True),
            "idx": (torch.full((bucket_b,), self._discard_req_idx, dtype=torch.int64, device=dev), self._discard_req_idx, False),
            "prefix": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0, False),
            "slots": (torch.full((rows,), DISCARD_SLOT, dtype=torch.int64, device=dev), DISCARD_SLOT, True),
            "commit_lens": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0, False),
        }
        static_cu = torch.arange(
            0, (bucket_b + 1) * stride, stride, dtype=torch.int32, device=dev
        )
        bufs = {k: v[0] for k, v in inputs.items()}
        return self._capture_graph(
            bucket_b=bucket_b,
            stride=stride,
            inputs=inputs,
            constants=(static_cu,),
            body=lambda: self._run_verify_body(
                scores=bufs["scores"],
                input_ids=bufs["input_ids"],
                idx=bufs["idx"],
                prefix=bufs["prefix"],
                slots=bufs["slots"],
                cu_seqlens=static_cu,
                commit_lens=bufs["commit_lens"],
                ckpt_block_table=ckpt_block_table,
                ckpt_blk_div=ckpt_blk_div,
                allow_discard_rows=True,
            ),
        )

    def _dispatch_verify(
        self,
        *,
        scores: torch.Tensor,
        input_ids: torch.Tensor,
        idx: torch.Tensor,
        prefix: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
        commit_lens: torch.Tensor,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
        uniform_stride: int,
    ) -> torch.Tensor:
        batch = int(idx.shape[0])
        bucket_b = self._pick_graph_bucket(batch)
        if uniform_stride > 0 and bucket_b is not None and self._can_use_cuda_graph():
            tbl_key = (
                (int(ckpt_block_table.data_ptr()), tuple(ckpt_block_table.shape))
                if ckpt_block_table is not None
                else None
            )
            key = (bucket_b, uniform_stride, scores.dtype, input_ids.dtype, tbl_key)
            entry = self._verify_graphs.get(key)
            if entry is not None or torch.cuda.get_sync_debug_mode() == 0:
                if entry is None:
                    entry = self._build_verify_graph(
                        bucket_b=bucket_b,
                        stride=uniform_stride,
                        scores_dtype=scores.dtype,
                        input_ids_dtype=input_ids.dtype,
                        ckpt_block_table=ckpt_block_table,
                        ckpt_blk_div=ckpt_blk_div,
                    )
                    self._verify_graphs[key] = entry
                return entry.replay(
                    batch,
                    scores=scores,
                    input_ids=input_ids,
                    idx=idx,
                    prefix=prefix,
                    slots=slots,
                    commit_lens=commit_lens,
                )
        return self._run_verify_body(
            scores=scores,
            input_ids=input_ids,
            idx=idx,
            prefix=prefix,
            slots=slots,
            cu_seqlens=cu_seqlens,
            commit_lens=commit_lens,
            ckpt_block_table=ckpt_block_table,
            ckpt_blk_div=ckpt_blk_div,
            allow_discard_rows=False,
        )

    def _run_verify_body(
        self,
        *,
        scores: torch.Tensor,
        input_ids: torch.Tensor,
        idx: torch.Tensor,
        prefix: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
        commit_lens: torch.Tensor,
        ckpt_block_table: torch.Tensor | None,
        ckpt_blk_div: int,
        allow_discard_rows: bool = False,
    ) -> torch.Tensor:
        post = prefix + commit_lens
        crossed = (prefix // self.ckpt_stride) != (post // self.ckpt_stride)
        boundary = (post // self.ckpt_stride) * self.ckpt_stride
        step = (boundary - prefix - 1).clamp(min=0)
        ckpt_rows = torch.where(crossed, cu_seqlens[:-1].to(torch.int64) + step, -1)
        aggregated, _, checkpoints = self._fold_with_checkpoints(
            scores=scores,
            req_indices=idx,
            cu_seqlens=cu_seqlens,
            prefix=prefix,
            input_ids=input_ids,
            fold_lens=commit_lens,
            checkpoint_rows=ckpt_rows,
            allow_discard_rows=allow_discard_rows,
        )
        self.slot_scores.write(slots=slots, scores=aggregated, token_ids=input_ids)
        safe_rows = ckpt_rows.clamp(min=0)
        if ckpt_block_table is not None:
            blk_col = ((boundary - 1) // ckpt_blk_div).clamp(min=0)
            safe_idx = idx.clamp(max=self.max_num_reqs - 1) if allow_discard_rows else idx
            blk_ids = ckpt_block_table[safe_idx, blk_col].to(torch.int64)
        else:
            blk_ids = slots.index_select(0, safe_rows).to(torch.int64) // self.block_size
        dst = torch.where(crossed, blk_ids, DISCARD_CKPT_SLOT)
        self.checkpoint_pool.write(
            slots=dst,
            states=checkpoints,
            prefix_lens=boundary,
            last_token_ids=input_ids.index_select(0, safe_rows),
        )
        return aggregated

    def _fold_with_checkpoints(
        self,
        *,
        scores: torch.Tensor,
        req_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        prefix: torch.Tensor,
        input_ids: torch.Tensor,
        fold_lens: torch.Tensor | None = None,
        checkpoint_rows: torch.Tensor | None = None,
        allow_discard_rows: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import goodfire_inference

        rows = int(scores.shape[0])
        slots = req_indices.to(torch.int64)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
        max_slot = self._discard_req_idx if allow_discard_rows else self.max_num_reqs - 1
        torch._assert_async(
            (cu_seqlens[0] == 0)
            & (cu_seqlens[-1] == rows)
            & (lengths >= 0).all()
            & ((slots >= 0) & (slots <= max_slot)).all()
            & (prefix >= 0).all(),
            "probe fold geometry does not match its rows or slots",
        )
        folded = lengths
        if fold_lens is not None:
            folded = fold_lens.to(torch.int64)
            folded_ok = (
                torch.where(slots == self._discard_req_idx, folded == 0, (folded > 0) & (folded <= lengths))
                if allow_discard_rows
                else ((folded > 0) & (folded <= lengths))
            )
            torch._assert_async(
                folded_ok.all(),
                "probe fold_lens must fold between 1 and all of each request's rows",
            )
        self._assert_at_prefix(slots, prefix)
        incoming = torch.where(
            (prefix == 0)[:, None],
            self._initial_state,
            self._state.index_select(0, slots),
        )
        aggregated, state, checkpoints = (
            goodfire_inference.probe_fold_continual_prefill(
                self._probe_set,
                scores.contiguous(),
                input_ids,
                cu_seqlens.contiguous(),
                incoming.contiguous(),
                checkpoint_rows=checkpoint_rows,
                fold_lengths=None if fold_lens is None else folded.contiguous(),
            )
        )
        self._state.index_copy_(0, slots, state)
        self._slot_lengths.index_copy_(0, slots, prefix + folded)
        return aggregated, state, checkpoints

    def _decode_with_state(
        self,
        scores: torch.Tensor,
        input_ids: torch.Tensor,
        slots: torch.Tensor,
        prefix: torch.Tensor,
        allow_discard_rows: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import goodfire_inference

        is_discard = (slots == self._discard_req_idx) if allow_discard_rows else None
        max_slot = self._discard_req_idx if allow_discard_rows else self.max_num_reqs - 1
        prefix_ok = (
            torch.where(is_discard, prefix == 0, prefix > 0)
            if is_discard is not None
            else (prefix > 0)
        )
        torch._assert_async(
            ((slots >= 0) & (slots <= max_slot)).all() & prefix_ok.all(),
            "probe decode continues a sequence in a live slot",
        )
        self._assert_at_prefix(slots, prefix)
        incoming = self._state.index_select(0, slots)
        if is_discard is not None:
            incoming = torch.where(is_discard[:, None], self._initial_state, incoming)
        aggregated, state = goodfire_inference.probe_fold_decode(
            self._probe_set,
            scores.contiguous(),
            input_ids,
            incoming.contiguous(),
        )
        self._state.index_copy_(0, slots, state)
        next_len = (
            torch.where(is_discard, 0, prefix + 1)
            if is_discard is not None
            else (prefix + 1)
        )
        self._slot_lengths.index_copy_(0, slots, next_len)
        return aggregated, state

    def _assert_at_prefix(self, slots: torch.Tensor, prefix: torch.Tensor) -> None:
        at = self._slot_lengths.index_select(0, slots)
        torch._assert_async(
            ((prefix == 0) | (at == prefix)).all(),
            "probe fold state is not at the forward's prefix: a request continued "
            "without its fold state (missing checkpoint load or out-of-order fold)",
        )


class ProbeHostStep:
    """A ProbeStep copied to the host on the output copy stream."""

    def __init__(self, step: ProbeStep) -> None:
        self.req_ids = step.req_ids
        self.query_start_loc = step.query_start_loc
        self.wanted = step.wanted
        self.start_positions = _d2h_pinned(step.start_positions)
        self.commit_lens = (
            None if step.commit_lens is None else _d2h_pinned(step.commit_lens)
        )
        self.prompt_gather_lens = step.prompt_gather_lens
        self.prompt_gathers = {
            req_id: _d2h_pinned(rows) for req_id, rows in step.prompt_gathers.items()
        }
        self._reduced_meta = step.reduced_prompt_meta
        self._unreduced_slices = step.unreduced_slices
        if step.reduced_prompt_rows is not None:
            self._reduced_rows: torch.Tensor | None = _d2h_pinned(
                step.reduced_prompt_rows
            )
            self.aggregated = (
                _d2h_pinned(step.unreduced_rows)
                if step.unreduced_rows is not None
                else torch.empty((0, step.aggregated.shape[1]), dtype=torch.float32)
            )
        else:
            self._reduced_rows = None
            self.aggregated = _d2h_pinned(step.aggregated)
        self.open_rows = None if step.open_rows is None else _d2h_pinned(step.open_rows)
        self.open_wanted = step.open_wanted
        self.open_caps = step.open_caps
        self.pd_export_meta: list[tuple[str, int, int, int, int]] = []
        export_tensors: list[torch.Tensor] = []
        for req_id, (prefix_len, last_tok, prompt_len, state) in step.pd_exports.items():
            if state is None:
                self.pd_export_meta.append((req_id, prefix_len, last_tok, prompt_len, -1))
            else:
                self.pd_export_meta.append(
                    (req_id, prefix_len, last_tok, prompt_len, len(export_tensors))
                )
                export_tensors.append(state)
        self.pd_export_states = (
            _d2h_pinned(torch.stack(export_tensors, dim=0))
            if export_tensors
            else None
        )

    def pd_handoffs(self, checkpoint_hash: str) -> dict[str, dict[str, Any]] | None:
        """Pack completed PD prefill states into ``goodfire_probe`` dicts."""
        if not self.pd_export_meta:
            return None
        states_np = (
            None if self.pd_export_states is None else self.pd_export_states.numpy()
        )
        return {
            req_id: pack_probe_state(
                None if row_idx < 0 else states_np[row_idx],
                checkpoint_hash=checkpoint_hash,
                prefix_len=prefix_len,
                last_token_id=last_tok,
                prompt_tokens=prompt_len,
            )
            for req_id, prefix_len, last_tok, prompt_len, row_idx in self.pd_export_meta
        }

    def request_rows(
        self,
    ) -> dict[str, list[tuple[int, np.ndarray] | tuple[int, np.ndarray, int]]]:
        """Per wanting request: ``(first_pos, [N, P] float32 ndarray)`` segments
        (or ``(first_pos, [1, P] float32 ndarray, span_len)`` for GPU-reduced
        prompt chunks), gathered prompt scores first. Call after copy completes."""
        out: dict[
            str, list[tuple[int, np.ndarray] | tuple[int, np.ndarray, int]]
        ] = {}
        starts = self.start_positions.tolist()
        commits = None if self.commit_lens is None else self.commit_lens.tolist()
        aggregated = np.ascontiguousarray(self.aggregated.numpy(), dtype=np.float32)
        reduced = (
            None
            if self._reduced_rows is None
            else np.ascontiguousarray(self._reduced_rows.numpy(), dtype=np.float32)
        )
        open_rows = (
            None
            if self.open_rows is None
            else np.ascontiguousarray(self.open_rows.numpy(), dtype=np.float32)
        )
        for b, req_id in enumerate(self.req_ids):
            if not self.wanted[b]:
                continue
            segments: list[tuple[int, np.ndarray] | tuple[int, np.ndarray, int]] = []
            gathered = self.prompt_gathers.get(req_id)
            if gathered is not None:
                g_arr = np.ascontiguousarray(gathered.numpy(), dtype=np.float32).copy()
                g_span = self.prompt_gather_lens.get(req_id)
                segments.append((0, g_arr, g_span) if g_span is not None else (0, g_arr))
            if self._unreduced_slices is not None:
                red_info = self._reduced_meta.get(req_id)
                if red_info is not None:
                    assert reduced is not None
                    start_pos, count, row_idx = red_info
                    segments.append(
                        (start_pos, reduced[row_idx : row_idx + 1].copy(), count)
                    )
                sl = self._unreduced_slices.get(req_id)
                if sl is not None:
                    u_lo, u_hi, start_off = sl
                    segments.append(
                        (int(starts[b]) + start_off, aggregated[u_lo:u_hi].copy())
                    )
            else:
                lo, hi = int(self.query_start_loc[b]), int(self.query_start_loc[b + 1])
                if commits is not None:
                    hi = lo + int(commits[b])
                segments.append((int(starts[b]), aggregated[lo:hi].copy()))
            if open_rows is not None and self.open_wanted[b]:
                folded = int(self.query_start_loc[b + 1]) - int(self.query_start_loc[b])
                if commits is not None:
                    folded = int(commits[b])
                # read at the length budget when the step folded past it
                at = min(int(starts[b]) + folded, max(self.open_caps[b], int(starts[b])))
                segments.append((at, open_rows[b : b + 1].copy(), OPEN_ROW))
            out[req_id] = segments
        return out
