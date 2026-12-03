# SPDX-License-Identifier: Apache-2.0
"""Sparse GPU fold-state checkpoint pool for prefix-cache resume without replay.

Each checkpoint slot stores one contiguous packed row:
  - ``state_width`` FP32 values of the probe fold state,
  - padded to 8-byte alignment,
  - 2 int64 guard values ``(prefix_len, last_token_id)`` so stale or unwritten
    slots fail closed on load.

The pool mirrors the checkpoint KV cache group 1-to-1 by physical block ID
(``num_blocks`` rows): the Mamba group on hybrid SSM models, or the full-attention
group on non-SSM models.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

# Block 0 is vLLM's null KV block, never handed to a request.
DISCARD_CKPT_SLOT = 0


def checkpoint_row_layout(state_width: int) -> tuple[int, int]:
    """``(guard_word_offset, total_int32_words)`` with 8-byte alignment."""
    guard_word_offset = (int(state_width) + 1) & ~1
    return guard_word_offset, guard_word_offset + 4


def checkpoint_row_bytes(state_width: int) -> int:
    _, row_words = checkpoint_row_layout(state_width)
    return row_words * 4


def _get_masked_write_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _masked_write_ckpt_kernel(
        slots_ptr,
        states_ptr,
        prefix_lens_ptr,
        last_tokens_ptr,
        dst_states_ptr,
        dst_guards_ptr,
        src_state_stride,
        dst_state_stride,
        dst_guard_stride,
        state_width,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slots_ptr + row).to(tl.int64)
        # Skip DISCARD_CKPT_SLOT (<= 0) without reading or writing state HBM.
        if slot <= 0:
            return
        col_block = tl.program_id(1)
        offs = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < state_width
        vals = tl.load(
            states_ptr + row.to(tl.int64) * src_state_stride + offs, mask=mask
        )
        tl.store(dst_states_ptr + slot * dst_state_stride + offs, vals, mask=mask)
        if col_block == 0:
            pl = tl.load(prefix_lens_ptr + row).to(tl.int64)
            lt = tl.load(last_tokens_ptr + row).to(tl.int64)
            tl.store(dst_guards_ptr + slot * dst_guard_stride, pl)
            tl.store(dst_guards_ptr + slot * dst_guard_stride + 1, lt)

    return _masked_write_ckpt_kernel


_MASKED_WRITE_KERNEL = None


class ProbeCheckpointPool:
    """Sparse GPU pool of probe fold checkpoints, indexed by physical block ID."""

    def __init__(
        self,
        *,
        num_slots: int,
        state_width: int,
        device: torch.device | str,
    ) -> None:
        self.num_slots = int(num_slots)
        self.state_width = int(state_width)
        self.device = torch.device(device)
        self.guard_word_offset, self.row_words = checkpoint_row_layout(self.state_width)
        self.packed_rows = torch.zeros(
            (self.num_slots, self.row_words), dtype=torch.int32, device=self.device
        )
        self._states = self.packed_rows.view(torch.float32)[:, : self.state_width]
        self._guards = self.packed_rows[:, self.guard_word_offset :].view(torch.int64)
        self._guards.fill_(-1)

    @property
    def row_bytes(self) -> int:
        return self.row_words * 4

    def nbytes(self) -> int:
        return self.packed_rows.numel() * self.packed_rows.element_size()

    def write(
        self,
        *,
        slots: torch.Tensor,
        states: torch.Tensor,
        prefix_lens: torch.Tensor,
        last_token_ids: torch.Tensor,
    ) -> None:
        """Write ``states [K, state_width]`` into ``slots [K]``, skipping
        ``slot <= DISCARD_CKPT_SLOT`` on device with zero host sync."""
        k = int(slots.numel())
        if k == 0:
            return
        slots = slots.to(torch.int64).contiguous()
        slots = torch.where(slots < 0, DISCARD_CKPT_SLOT, slots)
        torch._assert_async(
            (slots < self.num_slots).all(),
            "probe checkpoint write outside the checkpoint pool range",
        )
        states_f32 = states.to(torch.float32).contiguous()
        prefix64 = prefix_lens.to(torch.int64).contiguous()
        last64 = last_token_ids.to(torch.int64).contiguous()
        if self.device.type == "cuda":
            global _MASKED_WRITE_KERNEL
            if _MASKED_WRITE_KERNEL is None:
                _MASKED_WRITE_KERNEL = _get_masked_write_kernel()
            import triton

            block = 1024
            grid = (k, max(1, triton.cdiv(self.state_width, block)))
            _MASKED_WRITE_KERNEL[grid](
                slots,
                states_f32,
                prefix64,
                last64,
                self._states,
                self._guards,
                states_f32.stride(0),
                self._states.stride(0),
                self._guards.stride(0),
                self.state_width,
                BLOCK=block,
            )
            return
        valid = slots > DISCARD_CKPT_SLOT
        if not bool(valid.any()):
            return
        v_slots = slots[valid]
        self._states.index_copy_(0, v_slots, states_f32[valid])
        guards = torch.stack((prefix64[valid], last64[valid]), dim=1)
        self._guards.index_copy_(0, v_slots, guards)

    def load(
        self,
        *,
        slots: torch.Tensor,
        expected_prefix_lens: torch.Tensor,
        expected_last_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        slots = slots.to(torch.int64)
        torch._assert_async(
            ((slots > DISCARD_CKPT_SLOT) & (slots < self.num_slots)).all(),
            "probe checkpoint load outside the checkpoint pool range",
        )
        stored = self._guards.index_select(0, slots)
        expected = torch.stack(
            (
                expected_prefix_lens.to(torch.int64),
                expected_last_token_ids.to(torch.int64),
            ),
            dim=1,
        )
        torch._assert_async(
            (stored == expected).all(),
            "probe checkpoint guard mismatch: checkpoint slot does not match "
            "the reused prefix (prefix_len, last_token_id)",
        )
        return self._states.index_select(0, slots)

    def copy_blocks(self, copies: Sequence[tuple[int, int]]) -> None:
        """Copy-on-write of physical blocks: checkpoint rows move with the block."""
        if not copies:
            return
        pairs = np.ascontiguousarray(np.asarray(copies, dtype=np.int64).T)
        t = torch.from_numpy(pairs)
        if self.device.type == "cuda":
            t = t.pin_memory().to(self.device, non_blocking=True)
        else:
            t = t.to(self.device)
        src, dst = t[0], t[1]
        self.packed_rows.index_copy_(0, dst, self.packed_rows.index_select(0, src))
