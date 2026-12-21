# SPDX-License-Identifier: Apache-2.0
"""Engine-core side of the probe fold: file each step's per-position rows into a
request's prompt and output rows, and hand out the rows since its last output."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Segment = tuple[int, np.ndarray] | tuple[int, np.ndarray, int]

# The third value of a segment that holds no folded rows but the [1, P] score of the
# span open before its position: the row of that position if the request ends there.
OPEN_ROW = -1


def _masked_max_2d(rows: np.ndarray) -> np.ndarray:
    """``[N, P]`` -> ``[1, P]`` float32 masked max (NaN for all-non-finite cols)."""
    arr = np.ascontiguousarray(rows, dtype=np.float32)
    if arr.shape[0] == 0:
        return np.full((1, arr.shape[1]), np.nan, dtype=np.float32)
    finite = np.isfinite(arr)
    mx = np.where(finite, arr, -np.inf).max(axis=0, keepdims=True)
    return np.ascontiguousarray(
        np.where(finite.any(axis=0, keepdims=True), mx, np.nan), dtype=np.float32
    )


def masked_max_rows(a: np.ndarray | None, b: np.ndarray) -> np.ndarray:
    """Elementwise masked max of two ``[1, P]`` float32 arrays."""
    b_f32 = np.ascontiguousarray(b, dtype=np.float32)
    if a is None:
        return b_f32.copy()
    fin_a, fin_b = np.isfinite(a), np.isfinite(b_f32)
    va = np.where(fin_a, a, -np.inf)
    vb = np.where(fin_b, b_f32, -np.inf)
    return np.ascontiguousarray(
        np.where(fin_a | fin_b, np.maximum(va, vb), np.nan), dtype=np.float32
    )


class _ArrayBuffer:
    """Chunked ``[N, P]`` float32 buffer with O(1)-amortized delta consumption."""

    __slots__ = ("_chunks", "_head_offset", "_consumed", "_total")

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._head_offset = 0
        self._consumed = 0
        self._total = 0

    def __len__(self) -> int:
        return self._total

    def append(self, arr: np.ndarray) -> None:
        if arr.shape[0] > 0:
            self._chunks.append(np.ascontiguousarray(arr, dtype=np.float32))
            self._total += int(arr.shape[0])

    def take_delta(self, end: int) -> np.ndarray | None:
        count = end - self._consumed
        if count <= 0:
            return None
        parts: list[np.ndarray] = []
        rem = count
        while rem > 0:
            head = self._chunks[0]
            avail = head.shape[0] - self._head_offset
            if avail <= rem:
                parts.append(
                    head if self._head_offset == 0 else head[self._head_offset :]
                )
                self._chunks.pop(0)
                self._head_offset = 0
                rem -= avail
            else:
                parts.append(head[self._head_offset : self._head_offset + rem])
                self._head_offset += rem
                rem = 0
        self._consumed = end
        if len(parts) == 1:
            return np.ascontiguousarray(parts[0], dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    def truncate(self, end: int) -> np.ndarray | None:
        """Drop and return the rows from ``end`` on; none of them is consumed yet."""
        end = max(end, self._consumed)
        if end >= self._total or not self._chunks:
            return None
        rest = np.concatenate(self._chunks, axis=0)[self._head_offset :]
        keep = end - self._consumed
        self._chunks = [rest[:keep]] if keep > 0 else []
        self._head_offset = 0
        self._total = end
        return rest[keep:]

    def take_all(self, end: int) -> np.ndarray | None:
        if end <= 0 or not self._chunks:
            return None
        if len(self._chunks) > 1:
            self._chunks = [
                np.ascontiguousarray(
                    np.concatenate(self._chunks, axis=0), dtype=np.float32
                )
            ]
        return np.ascontiguousarray(self._chunks[0][:end], dtype=np.float32)


class RequestProbeRows:
    """The folded rows of one request. Rows arrive per position; positions before
    the prompt's end are prompt rows, the rest output rows (output token k is
    position prompt_len + k). A recomputed position (prefix replay after
    preemption) is already held and is skipped."""

    def __init__(
        self,
        *,
        prompt_len: int,
        return_prompt_rows: bool,
        prompt_offset: int = 0,
        reduce_prompt_rows: bool = False,
    ) -> None:
        self.prompt_len = prompt_len
        self.return_prompt_rows = return_prompt_rows
        self.reduce_prompt_rows = bool(return_prompt_rows and reduce_prompt_rows)
        # positions [0, filed) are filed (or already evaluated remotely under PD)
        self.filed = int(prompt_offset)
        self._prompt = _ArrayBuffer()
        self._output = _ArrayBuffer()
        self._prompt_max: np.ndarray | None = None
        self._sent_reduced_prompt = False
        # (position, [1, P]) the latest open-span score, for the end of the request
        self._open: tuple[int, np.ndarray] | None = None

    def file(self, segments: Sequence[Segment]) -> None:
        for seg in segments:
            if len(seg) == 3 and seg[2] == OPEN_ROW:
                self._open = (int(seg[0]), seg[1])
                continue
            if len(seg) == 3:
                start, rows, span_len = seg
                reduced = True
            else:
                start, rows = seg
                reduced = False
                span_len = int(rows.shape[0])
            if not self.return_prompt_rows and self.filed < start <= self.prompt_len:
                # Cached prompt prefix skipped when prompt rows are not requested.
                self.filed = start
            if start > self.filed:
                raise RuntimeError(
                    f"probe rows are not contiguous: next row is position {start}, "
                    f"held rows cover [0, {self.filed})"
                )
            end = start + span_len
            if end <= self.filed:
                continue
            if reduced:
                if end > self.prompt_len:
                    raise RuntimeError(
                        f"reduced prompt segment [{start}, {end}) exceeds "
                        f"prompt_len {self.prompt_len}"
                    )
                if self.return_prompt_rows:
                    self._prompt_max = masked_max_rows(self._prompt_max, rows)
                self.filed = end
                continue
            pos = self.filed
            prompt_end = min(end, self.prompt_len)
            if pos < prompt_end and self.return_prompt_rows:
                p_slice = rows[pos - start : prompt_end - start]
                if self.reduce_prompt_rows:
                    self._prompt_max = masked_max_rows(
                        self._prompt_max, _masked_max_2d(p_slice)
                    )
                else:
                    self._prompt.append(p_slice)
            out_from = max(pos, self.prompt_len)
            if out_from < end:
                self._output.append(rows[out_from - start :])
            self.filed = end

    def take(
        self, *, num_output_tokens: int, finished: bool
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The output and prompt rows since the previous take. Output row k scores
        output token k. No forward pass folds a finished request's last token: its
        row is the score of the span left open, when one is."""
        end = len(self._output)
        open_row = None
        if finished:
            end = min(end, max(num_output_tokens - 1, 0))
            last = self.prompt_len + num_output_tokens - 1
            # a verify run accepted past max_tokens files rows of dropped tokens
            # (filed > last); the open span was read at the budget all the same
            if (
                num_output_tokens > 0
                and end == num_output_tokens - 1
                and self.filed >= last
                and self._open is not None
                and self._open[0] == last
                and bool(np.isfinite(self._open[1]).any())
            ):
                open_row = self._open[1]
            self._open = None
        out = self._output.take_delta(end)
        if open_row is not None:
            out = (
                np.ascontiguousarray(open_row, dtype=np.float32)
                if out is None
                else np.concatenate((out, open_row), axis=0)
            )
        prompt: np.ndarray | None = None
        if self.return_prompt_rows:
            if self.reduce_prompt_rows:
                if not self._sent_reduced_prompt and (
                    self.filed >= self.prompt_len or finished
                ):
                    prompt = self._prompt_max
                    self._prompt_max = None
                    self._sent_reduced_prompt = True
            else:
                prompt = self._prompt.take_delta(len(self._prompt))
        return out, prompt

    def take_open(self, *, num_output_tokens: int) -> np.ndarray | None:
        """``[1, P]`` score of the span open before the latest output token, if any:
        that token's row should the front end stop the request on it (stop strings)."""
        if self._open is None or num_output_tokens <= 0:
            return None
        pos, row = self._open
        if pos != self.prompt_len + num_output_tokens - 1 or not np.isfinite(row).any():
            return None
        return row


def last_finite_rows(rows: np.ndarray) -> np.ndarray:
    """``[1, P]``: per column, the last finite value of ``rows [N, P]``, else NaN."""
    finite = np.isfinite(rows)
    at = rows.shape[0] - 1 - np.argmax(finite[::-1], axis=0)
    out = rows[at, np.arange(rows.shape[1])]
    return np.where(finite.any(axis=0), out, np.nan).astype(np.float32)[None]


class ProbeRowsState:
    """Front-end accumulation of a request's probe rows across engine outputs."""

    def __init__(self) -> None:
        self.enabled = False
        self.return_prompt = False
        self.reduce_prompt = False
        self._output = _ArrayBuffer()
        self._prompt = _ArrayBuffer()
        self._prompt_max: np.ndarray | None = None
        self._sent_reduced_prompt = False
        # the latest output's open-span row (RequestProbeRows.take_open)
        self._open: np.ndarray | None = None

    def enable(self, return_prompt: bool, *, reduce_prompt: bool = False) -> None:
        self.enabled = True
        self.return_prompt = return_prompt
        self.reduce_prompt = bool(return_prompt and reduce_prompt)

    def add(
        self,
        output: np.ndarray | None,
        prompt: np.ndarray | None,
        open_row: np.ndarray | None = None,
    ) -> None:
        if not self.enabled:
            return
        self._open = open_row
        if output is not None:
            self._output.append(output)
        if prompt is not None:
            if self.reduce_prompt:
                row = prompt if prompt.shape[0] == 1 else _masked_max_2d(prompt)
                self._prompt_max = masked_max_rows(self._prompt_max, row)
            else:
                self._prompt.append(prompt)

    def take_output(
        self, *, delta: bool, num_output_tokens: int, finished: bool
    ) -> np.ndarray | None:
        """Rows of output tokens. A finished output has a row for its last token only
        when the engine scored the span it left open."""
        if not self.enabled:
            return None
        end = len(self._output)
        if finished:
            end = min(end, max(num_output_tokens, 0))
        return (
            self._output.take_delta(end) if delta else self._output.take_all(end)
        )

    def stop(self, *, num_output_tokens: int) -> None:
        """A stop string ended the request on output token ``n - 1``, which no forward
        folded: its row is the open span read before it. When the step accepted tokens
        past it, the open span read after them, or the span they closed, stands in."""
        if not self.enabled or num_output_tokens <= 0:
            return
        rows = self._output.truncate(num_output_tokens - 1)
        if self._open is not None:
            rows = self._open if rows is None else np.concatenate((rows, self._open))
        self._open = None
        if rows is not None:
            row = last_finite_rows(rows)
            if np.isfinite(row).any():
                self._output.append(row)

    def take_prompt(self, *, delta: bool) -> np.ndarray | None:
        if not (self.enabled and self.return_prompt):
            return None
        if self.reduce_prompt:
            if self._prompt_max is None:
                return None
            if delta:
                if self._sent_reduced_prompt:
                    return None
                self._sent_reduced_prompt = True
                out = self._prompt_max
                self._prompt_max = None
                return out
            return self._prompt_max
        end = len(self._prompt)
        return (
            self._prompt.take_delta(end) if delta else self._prompt.take_all(end)
        )
