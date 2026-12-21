# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the probe tap op and the probe fold runtime (needs CUDA and
goodfire-inference)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

goodfire_inference = pytest.importorskip("goodfire_inference")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from vllm.probes.loader import ProbePack, install_probe_inference  # noqa: E402
from vllm.probes.rows import OPEN_ROW, ProbeRowsState, RequestProbeRows  # noqa: E402
from vllm.probes.runtime import ProbeHostStep, ProbeRuntime  # noqa: E402
from vllm.probes.tap import TapPoint, resolve_taps  # noqa: E402

H, P = 64, 2
DEV = torch.device("cuda")


def _probe(window: int = 4):
    g = torch.Generator().manual_seed(0)
    ckpt = {
        "weight": torch.randn(P, H, generator=g),
        "bias": torch.randn(P, generator=g),
        "aggregation": {"type": "meanmax", "window": window, "reset": "never"},
    }
    return goodfire_inference.Probe.from_checkpoint(ckpt, DEV)


def _reference(probe, hidden_rows: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The fold of one whole sequence in a single prefill."""
    inter = goodfire_inference.score_linear_probe(hidden_rows, probe.weight, probe.bias)
    cu = torch.tensor([0, hidden_rows.shape[0]], dtype=torch.int32, device=DEV)
    out, _, _ = goodfire_inference.probe_fold_continual_prefill(
        probe, inter, ids, cu, probe.initial_state(1)
    )
    return out


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [TapPoint(site=f"model.layers.{i}@output", hidden_size=H) for i in range(2)]
        )

    def forward(self, x):
        self.layers[1].capture(x * 2)
        return x + 1


@pytest.mark.parametrize("mode", ["eager", "compile", "cudagraph"])
def test_tap_writes_static_buffer(mode):
    import vllm.probes.tap  # noqa: F401  (registers the op)

    model = _Model().to(DEV)
    tap = resolve_taps(model, ["model.layers.1"])["model.layers.1"]
    probe = _probe()
    buf = torch.zeros(16, P, device=DEV)
    tap.enable_projection(probe.weight, probe.bias, buf)
    x = torch.randn(8, H, device=DEV)
    want = goodfire_inference.score_linear_probe(x * 2, probe.weight, probe.bias)
    if mode == "eager":
        model(x)
    elif mode == "compile":
        torch.compile(model, fullgraph=True)(x)
    else:
        static = x.clone()
        model(static)  # warm up
        buf.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model(static)
        buf.zero_()
        static.copy_(x)
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(buf[:8], want, rtol=0, atol=0)


def _runtime(probe, num_slots=4096, block_size=16, max_reqs=8):
    pack = ProbePack(
        sites=(SimpleNamespace(logits=torch.zeros(1024, P, device=DEV)),),
        identity=goodfire_inference.ProbeIdentity(
            checkpoint_hash="x", names=("a", "b")
        ),
        concatenated=torch.zeros(1024, P, device=DEV),
        probe_set=goodfire_inference.ProbeSet([probe]),
    )
    return pack, ProbeRuntime(
        pack=pack,
        max_num_reqs=max_reqs,
        num_slots=num_slots,
        block_size=block_size,
        kv_group_id=0,
        device=DEV,
    )


def _batch(req_ids, req_indices, lens, starts, input_ids, has_prefill, drafts=0):
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    return SimpleNamespace(
        num_draft_tokens=drafts,
        num_reqs=len(req_ids),
        num_tokens=int(qsl[-1]),
        req_ids=list(req_ids),
        idx_mapping_np=np.asarray(req_indices),
        idx_mapping=torch.tensor(req_indices, device=DEV),
        query_start_loc=torch.from_numpy(qsl).to(DEV),
        query_start_loc_np=qsl,
        input_ids=input_ids,
        has_prefill=has_prefill,
    )


def test_fold_chunks_decode_and_prefix_resume_match_one_prefill():
    """Chunked prefill, decode steps and a prefix-cache resume give the rows of one
    single-shot fold over the whole sequence."""
    probe = _probe()
    pack, rt = _runtime(probe)
    bs = 16
    n = 70
    hidden = torch.randn(n, H, device=DEV)
    ids = torch.randint(5, 1000, (n,), device=DEV)
    want = _reference(probe, hidden, ids)
    blocks = [3, 7, 11, 2, 9]  # block table of request A
    num_computed = torch.zeros(8, dtype=torch.int64, device=DEV)

    def step(req_index, start, length, req_id="A", blk=blocks):
        rows = slice(start, start + length)
        pack.sites[0].logits[:length].copy_(
            goodfire_inference.score_linear_probe(
                hidden[rows], probe.weight, probe.bias
            )
        )
        pos = np.arange(start, start + length)
        slots = torch.tensor(
            np.asarray(blk)[pos // bs] * bs + pos % bs, device=DEV
        )[None, :]
        num_computed[req_index] = start
        b = _batch([req_id], [req_index], [length], [start], ids[rows], length > 1)
        out = rt.process(b, slots, num_computed)
        host = ProbeHostStep(out)
        torch.cuda.synchronize()
        return host

    rt.add_request(req_index=0, wants_rows=True, num_computed_tokens=0,
                   token_ids=ids.tolist(), block_ids=blocks)
    got = []
    for start, length in ((0, 30), (30, 25)):  # two prefill chunks
        got.append(step(0, start, length).aggregated)
    for start in range(55, n):  # decode steps
        got.append(step(0, start, 1).aggregated)
    torch.testing.assert_close(torch.cat(got).to(DEV), want, rtol=1e-5, atol=1e-5)

    # request B reuses A's first 48 positions (3 blocks), then prefills the rest
    rt.add_request(req_index=1, wants_rows=True, num_computed_tokens=48,
                   token_ids=ids.tolist(), block_ids=blocks)
    host = step(1, 48, n - 48, req_id="B")
    gathered = host.prompt_gathers["B"]
    torch.testing.assert_close(
        torch.cat([gathered, host.aggregated]).to(DEV), want, rtol=1e-5, atol=1e-5
    )
    rows = host.request_rows()["B"]
    assert [start for start, _ in rows] == [0, 48]


def test_prefix_checkpoint_refuses_rows_of_other_tokens():
    """A device-side assert ends the CUDA context, so this runs in a subprocess."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys, torch
        sys.path.insert(0, %r)
        import test_probe_runtime as t
        pack, rt = t._runtime(t._probe())
        rt.add_request(req_index=0, wants_rows=True, num_computed_tokens=16,
                       token_ids=list(range(16)), block_ids=[5])
        b = t._batch(["A"], [0], [1], [16], torch.tensor([3], device=t.DEV), False)
        rt.process(b, torch.tensor([[5 * 16 + 1]], device=t.DEV),
                   torch.full((8,), 16, device=t.DEV))
        torch.cuda.synchronize()
        """
    ) % (__import__("os").path.dirname(__file__),)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode != 0
    assert "probe checkpoint guard mismatch" in done.stderr + done.stdout


def test_request_rows_filing_and_trim():
    col = lambda vs: np.asarray(vs, dtype=np.float32).reshape(-1, 1)  # noqa: E731
    rows = RequestProbeRows(prompt_len=3, return_prompt_rows=True)
    rows.file([(0, col([0.0, 1.0]))])
    rows.file([(2, col([2.0, 3.0]))])  # last prompt row, first output row
    rows.file([(0, col([0.0, 1.0, 2.0])), (3, col([3.0]))])  # replay: dedupe
    rows.file([(4, col([4.0]))])
    out, prompt = rows.take(num_output_tokens=3, finished=False)
    np.testing.assert_array_equal(prompt, col([0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(out, col([3.0, 4.0]))
    with pytest.raises(RuntimeError):
        rows.file([(9, col([9.0]))])
    front = ProbeRowsState()
    front.enable(True)
    front.add(col([3.0, 4.0, 5.0]), col([0.0, 1.0, 2.0]))
    # the engine sends at most a row per output token: a finished output keeps them
    np.testing.assert_array_equal(
        front.take_output(delta=True, num_output_tokens=2, finished=True),
        col([3.0, 4.0]),
    )


def test_a_finished_request_scores_its_open_span_on_its_last_token():
    """The end of a request scores the span still open. No forward folds the last
    token, so the open span's score becomes its row."""
    col = lambda vs: np.asarray(vs, dtype=np.float32).reshape(-1, 1)  # noqa: E731

    def held(open_at, value, *, outputs=3):
        rows = RequestProbeRows(prompt_len=3, return_prompt_rows=False)
        rows.file([(0, col([0.0, 1.0, 2.0, 3.0, 4.0])), (5, col([9.0]), OPEN_ROW)])
        rows.file([(open_at, col([value]), OPEN_ROW)])
        return rows.take(num_output_tokens=outputs, finished=True)[0]

    np.testing.assert_array_equal(held(5, 7.0), col([3.0, 4.0, 7.0]))
    # no span open, an open row of another position, or more tokens than rows: none
    np.testing.assert_array_equal(held(5, np.nan), col([3.0, 4.0]))
    np.testing.assert_array_equal(held(4, 7.0), col([3.0, 4.0]))
    np.testing.assert_array_equal(held(5, 7.0, outputs=4), col([3.0, 4.0]))
    # an unfinished request never sends it
    rows = RequestProbeRows(prompt_len=3, return_prompt_rows=False)
    rows.file([(0, col([0.0, 1.0, 2.0, 3.0, 4.0])), (5, col([7.0]), OPEN_ROW)])
    np.testing.assert_array_equal(
        rows.take(num_output_tokens=3, finished=False)[0], col([3.0, 4.0])
    )


def test_a_stop_string_scores_the_open_span_on_the_last_kept_token():
    """The front end matches stop strings after the engine core sent the step. Each
    unfinished output carries the open row of its last token, which becomes that
    token's row. When a verify run accepted tokens past the stop, the open row read
    after them, or per column the score of a span they closed, stands in."""
    col = lambda vs: np.asarray(vs, dtype=np.float32).reshape(-1, 1)  # noqa: E731
    nan = float("nan")
    rows = RequestProbeRows(prompt_len=3, return_prompt_rows=False)
    rows.file([(0, col([0.0, 1.0, 2.0, 3.0, 4.0])), (5, col([7.0]), OPEN_ROW)])
    np.testing.assert_array_equal(rows.take_open(num_output_tokens=3), col([7.0]))
    assert rows.take_open(num_output_tokens=4) is None  # read before another token
    rows.file([(5, col([5.0])), (6, col([nan]), OPEN_ROW)])
    assert rows.take_open(num_output_tokens=4) is None  # no span open

    def stopped(outputs, kept, *, delta=True):
        front = ProbeRowsState()
        front.enable(False)
        sent = []
        for out, open_row, stop in outputs:
            front.add(col(out), None, None if open_row is None else col([open_row]))
            if stop:
                front.stop(num_output_tokens=kept)
            got = front.take_output(delta=delta, num_output_tokens=kept, finished=stop)
            if got is not None:
                sent.append(got)
        return np.concatenate(sent) if delta else sent[-1]

    exact = [([1.0, 2.0], 9.0, True)]
    np.testing.assert_array_equal(stopped(exact, 3), col([1.0, 2.0, 9.0]))
    np.testing.assert_array_equal(stopped(exact, 3, delta=False), col([1.0, 2.0, 9.0]))
    trimmed = [([1.0], 5.0, False), ([2.0, 3.0, 4.0], 9.0, True)]
    np.testing.assert_array_equal(stopped(trimmed, 3), col([1.0, 2.0, 9.0]))
    closed = [([1.0, 2.0, nan, 33.0], nan, True)]
    np.testing.assert_array_equal(stopped(closed, 3), col([1.0, 2.0, 33.0]))
    none_open = [([1.0, 2.0], None, True)]
    np.testing.assert_array_equal(stopped(none_open, 3), col([1.0, 2.0]))


def _open_span_runtime():
    """A runtime over one covariance span probe whose span never closes."""
    g = torch.Generator().manual_seed(5)
    d, opener, closer = 8, [20, 21], [22, 21]
    probe = goodfire_inference.Probe.from_checkpoint(
        {
            "weight": torch.randn(2 * d, H, generator=g) * 0.2,
            "bias": torch.randn(2 * d, generator=g) * 0.1,
            "aggregation": {
                "type": "covariance",
                "readout": torch.randn(2, d, d, generator=g) * 0.2,
                "bias": torch.randn(2, generator=g) * 0.1,
                "positive": [1],
                "span_patterns": {"opening": opener, "closing": closer},
            },
        },
        DEV,
    )
    assert probe.scores_open_spans
    width = probe.intermediate_width
    tap = SimpleNamespace(logits=torch.zeros((64, width), device=DEV))
    pack = ProbePack(
        sites=(tap,),
        identity=goodfire_inference.ProbeIdentity(checkpoint_hash="open", names=("c",)),
        concatenated=torch.zeros((64, width), device=DEV),
        probe_set=goodfire_inference.ProbeSet([probe]),
    )
    rt = ProbeRuntime(
        pack=pack, max_num_reqs=4, num_slots=64 * 16, block_size=16, kv_group_id=0,
        device=DEV,
    )
    hidden = torch.randn(24, H, generator=g).to(DEV)
    ids = torch.tensor([5, 6] + opener + list(range(30, 50)), device=DEV)
    num_computed = torch.zeros(4, dtype=torch.int64, device=DEV)

    def step(r_idx, start, length, blocks=(1, 2), rejected=None):
        rows = slice(start, start + length)
        tap.logits[:length].copy_(
            goodfire_inference.score_linear_probe(hidden[rows], probe.weight, probe.bias)
        )
        num_computed[r_idx] = start
        drafts = 0 if rejected is None else length - 1
        b = _batch(["A"], [r_idx], [length], [start], ids[rows], rejected is None and length > 1,
                   drafts=drafts)
        pos = np.arange(start, start + length)
        slots = torch.tensor(np.asarray(blocks)[pos // 16] * 16 + pos % 16, device=DEV)[None, :]
        num_rejected = None if rejected is None else torch.tensor([rejected], device=DEV)
        host = ProbeHostStep(rt.process(b, slots, num_computed, num_rejected=num_rejected))
        torch.cuda.synchronize()
        return host.request_rows()["A"]

    def reference(through):
        cu = torch.tensor([0, through], dtype=torch.int32, device=DEV)
        _, state, _ = goodfire_inference.probe_fwd_prefill(
            probe, hidden[:through], ids[:through], cu
        )
        return goodfire_inference.probe_score_open_spans(probe, state).cpu().numpy()

    return rt, ids, step, reference


def test_runtime_reports_the_open_span_after_each_step():
    """A span probe: each step's open row is probe_score_open_spans of the
    state after the step, at the position after its rows; PD prefills report none."""
    rt, ids, step, reference = _open_span_runtime()
    rt.add_request(req_index=0, wants_rows=True, num_computed_tokens=0,
                   token_ids=ids.tolist(), block_ids=[1, 2])
    segments = step(0, 0, 12)
    assert segments[-1][0] == 12 and segments[-1][2] == OPEN_ROW
    np.testing.assert_allclose(segments[-1][1], reference(12), rtol=1e-4, atol=1e-4)
    for start in range(12, 16):  # decode steps, through the CUDA graph
        segments = step(0, start, 1)
        assert segments[-1][0] == start + 1 and segments[-1][2] == OPEN_ROW
        np.testing.assert_allclose(segments[-1][1], reference(start + 1), rtol=1e-4, atol=1e-4)
        assert np.isnan(segments[0][1]).all()  # no span closes: no folded score
    # a PD prefill hands its state to decode: no open row
    rt.add_request(req_index=1, wants_rows=True, num_computed_tokens=0,
                   token_ids=ids.tolist(), block_ids=[3, 4], pd_export_prefix_len=12)
    assert all(len(seg) == 2 for seg in step(1, 0, 12, blocks=(3, 4)))


@pytest.mark.parametrize("rejected", [0, 1, 2, 3])
def test_a_verify_run_past_max_tokens_reads_the_open_span_at_the_budget(rejected):
    """Speculative decoding accepts whole runs, so the last step can fold rows of
    tokens past max_tokens. The open row is read where the budget ends (prompt +
    max_tokens - 1 folded positions), so the request's last token gets the score of
    the span before it, as without speculation."""
    rt, ids, step, reference = _open_span_runtime()
    prompt, max_tokens = 12, 3  # budget ends at 14 folded positions
    rt.add_request(req_index=0, wants_rows=True, num_computed_tokens=0, prompt_len=prompt,
                   token_ids=ids[:prompt].tolist(), block_ids=[1, 2], max_tokens=max_tokens)
    step(0, 0, prompt)  # prefill samples output token 0
    # verify output token 0 plus 3 drafts: commits 4 - rejected rows, positions 12..
    segments = step(0, prompt, 4, rejected=rejected)
    committed = 4 - rejected
    at = min(prompt + committed, prompt + max_tokens - 1)
    assert segments[-1][0] == at and segments[-1][2] == OPEN_ROW
    np.testing.assert_allclose(segments[-1][1], reference(at), rtol=1e-4, atol=1e-4)

    # the engine core files them and sends the open row as the last token's row
    rows = RequestProbeRows(prompt_len=prompt, return_prompt_rows=False)
    rows.file([(0, np.zeros((prompt, 1), np.float32))])
    rows.file(segments)
    outputs = min(1 + committed, max_tokens)
    out, _ = rows.take(num_output_tokens=outputs, finished=True)
    assert out.shape == (outputs, 1)
    np.testing.assert_allclose(out[-1], reference(prompt + outputs - 1)[0], rtol=1e-4, atol=1e-4)


def test_verify_folds_only_committed_rows():
    """Chain verifies of two requests in one batch: each keeps its first
    query_len - num_rejected rows, which match one prefill over the committed
    tokens; rejected rows reach neither the fold state nor the slot store."""
    probe = _probe()
    pack, rt = _runtime(probe)
    bs, k = 16, 4
    n = 60
    hidden = {r: torch.randn(n, H, device=DEV) for r in "AB"}
    ids = {r: torch.randint(5, 1000, (n,), device=DEV) for r in "AB"}
    want = {r: _reference(probe, hidden[r], ids[r]) for r in "AB"}
    blocks = {"A": [3, 7, 11, 2], "B": [5, 9, 13, 6]}
    req_index = {"A": 0, "B": 1}
    num_computed = torch.zeros(8, dtype=torch.int64, device=DEV)

    def slots_of(r, pos):
        return np.asarray(blocks[r])[pos // bs] * bs + pos % bs

    def run(parts, drafts):
        """parts: (req, start, committed rows, query rows); rows past the
        committed ones carry another token and hidden state, as a rejected
        draft does."""
        rows, tok, slot, lens, names = [], [], [], [], []
        for r, start, commit, q in parts:
            pos = np.arange(start, start + q)
            h = torch.randn(q, H, device=DEV)
            t = torch.randint(5, 1000, (q,), device=DEV)
            h[:commit] = hidden[r][start : start + commit]
            t[:commit] = ids[r][start : start + commit]
            rows.append(h)
            tok.append(t)
            slot.append(slots_of(r, pos))
            lens.append(q)
            names.append(r)
            num_computed[req_index[r]] = start
        h = torch.cat(rows)
        pack.sites[0].logits[: h.shape[0]].copy_(
            goodfire_inference.score_linear_probe(h, probe.weight, probe.bias)
        )
        b = _batch(names, [req_index[r] for r in names], lens, None, torch.cat(tok),
                   False, drafts=drafts)
        rejected = torch.tensor(
            [q - c for _, _, c, q in parts], dtype=torch.int32, device=DEV
        )
        host = ProbeHostStep(
            rt.process(b, torch.tensor(np.concatenate(slot), device=DEV)[None, :],
                       num_computed, rejected)
        )
        torch.cuda.synchronize()
        return host

    for r in "AB":
        rt.add_request(req_index=req_index[r], wants_rows=True, num_computed_tokens=0,
                       token_ids=ids[r].tolist(), block_ids=blocks[r])
    got = {r: [] for r in "AB"}
    host = run([("A", 0, 20, 20), ("B", 0, 20, 20)], drafts=0)
    for r, ((_, rows),) in host.request_rows().items():
        got[r].append(rows)
    # (A committed, B committed) per verify of 1 + k rows each
    pos = {"A": 20, "B": 20}
    for ca, cb in ((1, 5), (3, 2), (5, 1), (2, 4), (4, 3)):
        host = run([("A", pos["A"], ca, 1 + k), ("B", pos["B"], cb, 1 + k)],
                   drafts=2 * k)
        segs = host.request_rows()
        for r, c in (("A", ca), ("B", cb)):
            (start, rows), = segs[r]
            assert start == pos[r] and rows.shape == (c, P)
            got[r].append(rows)
            pos[r] += c
    for r in "AB":
        torch.testing.assert_close(
            torch.from_numpy(np.concatenate(got[r])).to(DEV),
            want[r][: pos[r]],
            rtol=1e-5,
            atol=1e-5,
        )
    # the last verify's rejected rows lie past every committed position
    for r in "AB":
        tail = torch.tensor(slots_of(r, np.arange(pos[r], pos[r] + k)), device=DEV)
        stored = rt.slot_scores._token_ids.index_select(0, tail)
        assert bool((stored == -1).all()), "a rejected row reached the slot store"
    # a new request reusing A's block-aligned prefix (crossed inside verify!) resumes
    # from the exported checkpoint and gathers the exact stored scalar rows.
    hit_len = (pos["A"] // bs) * bs
    rt.add_request(
        req_index=2,
        wants_rows=True,
        wants_prompt_rows=True,
        num_computed_tokens=hit_len,
        token_ids=ids["A"].tolist(),
        block_ids=blocks["A"],
    )
    tail_pos = np.arange(hit_len, pos["A"])
    h_tail = hidden["A"][hit_len : pos["A"]]
    t_tail = ids["A"][hit_len : pos["A"]]
    pack.sites[0].logits[: h_tail.shape[0]].copy_(
        goodfire_inference.score_linear_probe(h_tail, probe.weight, probe.bias)
    )
    num_computed[2] = hit_len
    b_reuse = _batch(["C"], [2], [len(tail_pos)], [hit_len], t_tail, True)
    host_reuse = ProbeHostStep(
        rt.process(
            b_reuse,
            torch.tensor(slots_of("A", tail_pos), device=DEV)[None, :],
            num_computed,
        )
    )
    torch.cuda.synchronize()
    segs = host_reuse.request_rows()["C"]
    got_c = np.concatenate([r for _, r in segs])
    torch.testing.assert_close(
        torch.from_numpy(got_c).to(DEV), want["A"][: pos["A"]], rtol=1e-5, atol=1e-5
    )


def test_warm_up_preserves_state_and_runs_without_sync():
    """warm_up compiles fold buckets without touching request state or stored rows,
    so subsequent decode steps (including checkpoint boundary crossings) run
    without host-device sync."""
    probe = _probe()
    pack, rt = _runtime(probe)
    state, lengths = rt._state.clone(), rt._slot_lengths.clone()
    rows = rt.slot_scores.packed_rows.clone()
    rt.warm_up(max_rows=64, max_decode_batch=4, verify=True, min_rows=0)
    assert torch.equal(rt._state, state) and torch.equal(rt._slot_lengths, lengths)
    assert torch.equal(rt.slot_scores.packed_rows, rows) and not rt._pending_loads

    n = 15
    ids = torch.arange(1, n + 3, dtype=torch.int64, device=DEV)
    prefill_slots = torch.arange(16, 16 + n, dtype=torch.int64, device=DEV)[None, :]
    num_computed = torch.zeros(8, dtype=torch.int64, device=DEV)
    rt.add_request(
        req_index=0, wants_rows=True, num_computed_tokens=0,
        token_ids=ids[:n].tolist(), block_ids=[1, 2],
    )
    rt.process(_batch(["A"], [0], [n], [0], ids[:n], True), prefill_slots, num_computed)
    torch.cuda.synchronize()

    for pos, slot in ((15, 31), (16, 32)):
        num_computed[0] = pos
        dec_slots = torch.tensor([[slot]], dtype=torch.int64, device=DEV)
        b = _batch(["A"], [0], [1], [pos], ids[pos : pos + 1], False)
        torch.cuda.set_sync_debug_mode("error")
        try:
            rt.process(b, dec_slots, num_computed)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


def test_mixed_probe_set_checkpoint_and_prefix_reuse():
    """Mixed ProbeSet (MeanMax + span Covariance) matches one-shot reference across
    checkpoint export, prefix reuse with a straddling span, output-only reuse,
    and decode."""
    g = torch.Generator().manual_seed(321)
    opening, closing = (20, 21, 22), (23, 24)
    d = 8
    mm_probe = goodfire_inference.Probe.from_checkpoint(
        {
            "format_version": 2,
            "serving": {
                "weight": torch.randn(2, H, generator=g) * 0.2,
                "bias": torch.randn(2, generator=g) * 0.1,
                "aggregation": {"type": "meanmax", "window": 4},
            },
        },
        DEV,
    )
    cov_probe = goodfire_inference.Probe.from_checkpoint(
        {
            "format_version": 2,
            "serving": {
                "weight": torch.randn(2 * d, H, generator=g) * 0.2,
                "bias": torch.randn(2 * d, generator=g) * 0.1,
                "aggregation": {
                    "type": "covariance",
                    "readout": torch.randn(2, d, d, generator=g) * 0.2,
                    "bias": torch.randn(2, generator=g) * 0.1,
                    "positive": [1],
                    "span_patterns": {
                        "opening": list(opening),
                        "closing": list(closing),
                    },
                },
            },
        },
        DEV,
    )
    members = [mm_probe, cov_probe]
    probe_set = goodfire_inference.ProbeSet(members)
    names = tuple(f"p{i}" for i in range(probe_set.output_width))
    cap, bs = 128, 64
    tap = SimpleNamespace(
        logits=torch.zeros(
            (cap, probe_set.intermediate_width), dtype=torch.float32, device=DEV
        )
    )
    pack = ProbePack(
        sites=(tap,),
        identity=goodfire_inference.ProbeIdentity(
            checkpoint_hash="mixed-span", names=names
        ),
        concatenated=torch.zeros(
            (cap, probe_set.intermediate_width), dtype=torch.float32, device=DEV
        ),
        probe_set=probe_set,
    )
    rt = ProbeRuntime(
        pack=pack,
        max_num_reqs=8,
        num_slots=32 * bs,
        block_size=bs,
        kv_group_id=0,
        device=DEV,
    )
    rt.warm_up(max_rows=128, max_decode_batch=4, verify=True, min_rows=128)

    # Sequence of length 80 with one span inside [0..63] and one straddling boundary 64.
    n = 80
    hidden = torch.randn(n, H, generator=g).to(DEV)
    ids_list = [int(x) for x in torch.randint(0, 15, (n,), generator=g).tolist()]
    ids_list[2:5] = list(opening)
    ids_list[8:10] = list(closing)
    ids_list[50:53] = list(opening)  # opens before block boundary 64
    ids_list[70:72] = list(closing)  # closes after block boundary 64
    ids = torch.tensor(ids_list, dtype=torch.int64, device=DEV)

    cu_ref = torch.tensor([0, n], dtype=torch.int32, device=DEV)
    want, _, _ = goodfire_inference.probe_fwd_prefill(probe_set, hidden, ids, cu_ref)

    blocks = [3, 7]
    slots = np.concatenate([np.arange(b * bs, (b + 1) * bs) for b in blocks])[:n]
    num_computed = torch.zeros(8, dtype=torch.int64, device=DEV)

    def _run_step(req_id, r_idx, start, length, *, is_prefill):
        h = hidden[start : start + length]
        inter = torch.cat(
            [
                goodfire_inference.score_linear_probe(h, p.weight, p.bias)
                for p in members
            ],
            dim=1,
        )
        tap.logits[:length].copy_(inter)
        num_computed[r_idx] = start
        b = _batch(
            [req_id], [r_idx], [length], [start] if is_prefill else None,
            ids[start : start + length], is_prefill,
        )
        host = ProbeHostStep(
            rt.process(
                b,
                torch.tensor(slots[start : start + length], device=DEV)[None, :],
                num_computed,
            )
        )
        torch.cuda.synchronize()
        return host

    def folded(segments):
        """The folded rows; a span probe adds an OPEN_ROW segment after them."""
        assert all(len(seg) == 2 or seg[2] == OPEN_ROW for seg in segments)
        return [seg[1] for seg in segments if len(seg) == 2]

    def _collect(req_id, r_idx, start_pos):
        host = _run_step(req_id, r_idx, start_pos, 76 - start_pos, is_prefill=True)
        out = folded(host.request_rows()[req_id])
        for pos in range(76, 80):
            hd = _run_step(req_id, r_idx, pos, 1, is_prefill=False)
            out.extend(folded(hd.request_rows()[req_id]))
        return torch.from_numpy(np.concatenate(out)).to(DEV)

    # 1. Cold prefill [0..76) + 4 decode tokens [76..80)
    rt.add_request(
        req_index=0, wants_rows=True, wants_prompt_rows=True,
        num_computed_tokens=0, token_ids=ids_list, block_ids=blocks,
    )
    torch.testing.assert_close(
        _collect("cold", 0, 0), want, equal_nan=True, rtol=1e-4, atol=1e-4
    )

    # 2. Prefix hit reusing 64 tokens (straddling span open across boundary 64)
    rt.add_request(
        req_index=1, wants_rows=True, wants_prompt_rows=True,
        num_computed_tokens=64, token_ids=ids_list, block_ids=blocks,
    )
    torch.testing.assert_close(
        _collect("hit", 1, 64), want, equal_nan=True, rtol=1e-4, atol=1e-4
    )

    # 3. Output-only prefix hit (wants_prompt_rows=False skips prompt scalar gather)
    rt.add_request(
        req_index=2, wants_rows=True, wants_prompt_rows=False,
        num_computed_tokens=64, token_ids=ids_list, block_ids=blocks,
    )
    h_out = _run_step("out", 2, 64, 12, is_prefill=True)
    segs_out = h_out.request_rows()["out"]
    assert len(segs_out) == 2 and segs_out[0][0] == 64
    assert segs_out[1][0] == 76 and segs_out[1][2] == OPEN_ROW
    got_tail = segs_out[0][1]
    torch.testing.assert_close(
        torch.from_numpy(got_tail).to(DEV),
        want[64:76], equal_nan=True, rtol=1e-4, atol=1e-4,
    )


def test_install_probe_inference_from_toml_manifest(tmp_path):
    """install_probe_inference loads a TOML manifest and binds its tap projection."""
    g = torch.Generator().manual_seed(7)
    ckpt = {
        "format_version": 2,
        "serving": {
            "weight": torch.randn(P, H, generator=g) * 0.2,
            "bias": torch.randn(P, generator=g) * 0.1,
            "aggregation": {"type": "meanmax", "window": 4},
        },
    }
    torch.save(ckpt, tmp_path / "mm.probe.pt")
    manifest = tmp_path / "probes.toml"
    manifest.write_text(
        '[[probes]]\nname = "mm"\npath = "mm.probe.pt"\n'
        'hook_path = "model.layers.1"\n',
        encoding="utf-8",
    )
    model = _Model().to(DEV)
    pack = install_probe_inference(
        model=model,
        manifest_path=str(manifest),
        mmp_config=None,
        max_forward_rows=32,
        device=DEV,
    )
    assert pack.identity.names == ("mm_0", "mm_1")
    x = torch.randn(6, H, device=DEV)
    model(x)
    scores = pack.assemble(6)
    cu = torch.tensor([0, 6], dtype=torch.int32, device=DEV)
    ids = torch.arange(6, dtype=torch.int32, device=DEV)
    got, _, _ = goodfire_inference.probe_fold_prefill(pack.probe_set, scores, ids, cu)
    want, _, _ = goodfire_inference.probe_fwd_prefill(pack.probe_set, x * 2, ids, cu)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("num_spec_blocks", "prompt_len", "chunks", "expected_ckpts"),
    [
        (5, 8598, [1024, 8598], [(7, 8192)]),  # Case A1: col 1 -> col 7
        (5, 8609, [2048, 8609], [(7, 8192)]),  # Case A2: col 2 -> col 7
        (5, 8609, [3072, 7168, 8609], [(7, 8192)]),  # Case B: future cols 8..10
        (1, 8609, [6144, 8192, 8609], [(7, 8192)]),  # Case C1: S=1 col 6 -> 7
        (5, 8192, [2048, 8192], [(6, 7168), (7, 8192)]),  # Case C2: exact mult
    ],
)
def test_mamba_speculative_relocation_preserves_checkpoints(
    num_spec_blocks, prompt_len, chunks, expected_ckpts
):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.block_table import BlockTables

    bs, max_tokens = 1024, 9216
    g = torch.Generator().manual_seed(17)
    probe = goodfire_inference.Probe.from_checkpoint(
        {
            "weight": torch.randn(4096, H, generator=g) * 0.1,
            "bias": torch.randn(4096, generator=g) * 0.05,
            "aggregation": {"type": "meanmax", "window": 4, "reset": "never"},
        },
        DEV,
    )
    pset = goodfire_inference.ProbeSet([probe])
    w = pset.intermediate_width
    tap = SimpleNamespace(logits=torch.zeros(max_tokens, w, device=DEV))
    names = tuple(f"p{i}" for i in range(pset.output_width))
    pack = ProbePack(
        (tap,),
        goodfire_inference.ProbeIdentity("mamba-reloc", names),
        torch.zeros(max_tokens, w, device=DEV),
        pset,
    )
    ids = torch.randint(10, 50000, (prompt_len,), dtype=torch.int32, device=DEV)
    scores_all = torch.randn(prompt_len, w, generator=g).to(DEV)
    cu = torch.tensor([0, prompt_len], dtype=torch.int32, device=DEV)
    want_full, _, _ = goodfire_inference.probe_fold_continual_prefill(
        pset, scores_all, ids, cu, pset.initial_state(1)
    )
    spec = MambaManager.layer_config(
        MambaSpec(block_size=bs, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=num_spec_blocks,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16,
    )
    mgr = MambaManager(
        KVCacheGroup.from_layers({"mamba0": spec}),
        BlockPool(128, enable_caching=True, hash_block_size=bs),
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=bs,
    )
    bt = BlockTables([bs], 4, max_tokens, [32], DEV)
    rt = ProbeRuntime(
        pack=pack,
        max_num_reqs=4,
        num_slots=128 * bs,
        block_size=bs,
        kv_group_id=0,
        device=DEV,
        mamba_group_id=0,
        mamba_block_size=bs,
    )
    num_comp = torch.zeros(4, dtype=torch.int64, device=DEV)
    attn = np.arange(1, (prompt_len + bs - 1) // bs + 1)

    def attn_slots(s: int, e: int) -> torch.Tensor:
        p = np.arange(s, e)
        vals = attn[p // bs] * bs + p % bs
        return torch.tensor(vals, dtype=torch.int64, device=DEV)[None, :]

    prev = 0
    for step, end in enumerate(chunks):
        mgr.get_num_blocks_to_allocate(
            "reqA", end, (), prev, prev, end, prefill_end=prompt_len
        )
        new_m = [b.block_id for b in mgr.allocate_new_blocks("reqA", end, end)]
        bt.append_block_ids(0, (new_m,), overwrite=(step == 0))
        bt.apply_staged_writes()
        if step == 0:
            rt.add_request(
                req_index=0,
                wants_rows=False,
                num_computed_tokens=0,
                token_ids=ids.tolist(),
                block_ids=attn.tolist(),
                mamba_block_ids=new_m,
            )
        else:
            rt.append_mamba_blocks(0, new_m)
        tap.logits[: end - prev].copy_(scores_all[prev:end])
        num_comp[0] = prev
        rt.process(
            _batch(["reqA"], [0], [end - prev], [prev], ids[prev:end], True),
            attn_slots(prev, end),
            num_comp,
            ckpt_block_table=bt.block_tables[0].gpu,
        )
        torch.cuda.synchronize()
        if end == 7168 and num_spec_blocks == 5:
            live = [b.block_id for b in mgr.req_to_blocks["reqA"]]
            for c in (8, 9, 10):
                assert rt.checkpoint_pool._guards[live[c]].tolist() == [-1, -1]
        prev = end

    final = [b.block_id for b in mgr.req_to_blocks["reqA"]]
    for col, pos in expected_ckpts:
        got_guard = rt.checkpoint_pool._guards[final[col]].tolist()
        assert got_guard == [pos, int(ids[pos - 1])]
    if prompt_len > 8192:
        rt.add_request(
            req_index=1,
            wants_rows=True,
            wants_prompt_rows=False,
            num_computed_tokens=8192,
            token_ids=ids.tolist(),
            block_ids=attn.tolist(),
            mamba_block_ids=[0] * 7 + [final[7], 100, 101, 102, 103, 104, 105],
        )
        tap.logits[: prompt_len - 8192].copy_(scores_all[8192:])
        num_comp[1] = 8192
        b_hit = _batch(["reqHit"], [1], [prompt_len - 8192], [8192], ids[8192:], True)
        hit = rt.process(
            b_hit,
            attn_slots(8192, prompt_len),
            num_comp,
            ckpt_block_table=bt.block_tables[0].gpu,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(hit.aggregated, want_full[8192:], rtol=1e-4, atol=1e-4)  # noqa: E501

    # Verify append_mamba_blocks + decode process triggers zero GPU syncs.
    rt.warm_up(max_rows=64, max_decode_batch=4, verify=True, min_rows=0)
    num_comp[0] = prompt_len
    dec_batch = _batch(["reqA"], [0], [1], [prompt_len], ids[-1:].clone(), False)
    dec_slots = torch.tensor([[bs]], dtype=torch.int64, device=DEV)
    torch.cuda.set_sync_debug_mode("error")
    try:
        rt.append_mamba_blocks(0, [final[-1], 120])
        rt.process(dec_batch, dec_slots, num_comp, ckpt_block_table=bt.block_tables[0].gpu)  # noqa: E501
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


def test_pure_attention_8k_extend_with_checkpoints_zero_sync():
    """Pure-attention (block_size=64) 8K-token multi-request prefill exporting
    128 checkpoints + mixed prefix-hit/decode step run with zero host sync."""
    bs, n_reqs, req_len = 64, 4, 2048
    total_tokens = n_reqs * req_len  # 8192 tokens -> 128 checkpoints
    probe = _probe()
    pset = goodfire_inference.ProbeSet([probe])
    tap = SimpleNamespace(logits=torch.zeros(total_tokens, P, device=DEV))
    pack = ProbePack(
        sites=(tap,),
        identity=goodfire_inference.ProbeIdentity(
            checkpoint_hash="zsync8k", names=("a", "b")
        ),
        concatenated=torch.zeros(total_tokens, P, device=DEV),
        probe_set=pset,
    )
    num_blocks = 512
    rt = ProbeRuntime(
        pack=pack,
        max_num_reqs=12,
        num_slots=num_blocks * bs,
        block_size=bs,
        kv_group_id=0,
        device=DEV,
    )
    rt.warm_up(max_rows=total_tokens, max_decode_batch=8, verify=False, min_rows=0)

    g = torch.Generator().manual_seed(2026)
    hidden = torch.randn(total_tokens, H, generator=g).to(DEV)
    ids = torch.randint(1, 50000, (total_tokens,), generator=g, dtype=torch.int32).to(DEV)
    proj = goodfire_inference.score_linear_probe(hidden, probe.weight, probe.bias)
    cu_ref = torch.arange(0, total_tokens + 1, req_len, dtype=torch.int32, device=DEV)
    want, _, _ = goodfire_inference.probe_fwd_prefill(pset, hidden, ids, cu_ref)

    blks_per_req = (req_len + bs) // bs  # 33 blocks per req
    req_blocks = {
        r: list(range(1 + r * blks_per_req, 1 + (r + 1) * blks_per_req))
        for r in range(10)
    }
    num_computed = torch.zeros(12, dtype=torch.int64, device=DEV)

    def _make_sync_batch(req_ids, req_indices, lens, starts, is_pref, tok):
        b = _batch(req_ids, req_indices, lens, starts, tok, any(is_pref))
        b.num_computed_tokens_np = np.asarray(starts, dtype=np.int32)
        b.is_prefilling_np = np.asarray(is_pref, dtype=np.bool_)
        return b

    def _slots_for(req_indices, starts, lens):
        parts = []
        for r, s, ln in zip(req_indices, starts, lens):
            pos = np.arange(s, s + ln)
            parts.append(np.asarray(req_blocks[r])[pos // bs] * bs + pos % bs)
        return torch.tensor(np.concatenate(parts), dtype=torch.int64, device=DEV)[None, :]

    # 1 warmup 8K prefill call (requests 0..3) to compile kernels and warm pinned pool.
    for i in range(n_reqs):
        rt.add_request(
            req_index=i,
            wants_rows=True,
            num_computed_tokens=0,
            token_ids=ids[i * req_len : (i + 1) * req_len].tolist(),
            block_ids=req_blocks[i],
        )
    tap.logits[:total_tokens].copy_(proj)
    warm_b = _make_sync_batch(
        [f"w{i}" for i in range(n_reqs)],
        list(range(n_reqs)),
        [req_len] * n_reqs,
        [0] * n_reqs,
        [True] * n_reqs,
        ids,
    )
    rt.process(warm_b, _slots_for(range(n_reqs), [0] * n_reqs, [req_len] * n_reqs), num_computed)
    torch.cuda.synchronize()

    # Timed 8K multi-request prefill (requests 4..7, 128 checkpoints) under sync-error mode.
    ext_indices = [4, 5, 6, 7]
    for i, r in enumerate(ext_indices):
        rt.add_request(
            req_index=r,
            wants_rows=True,
            num_computed_tokens=0,
            token_ids=ids[i * req_len : (i + 1) * req_len].tolist(),
            block_ids=req_blocks[r],
        )
    tap.logits[:total_tokens].copy_(proj)
    ext_b = _make_sync_batch(
        [f"r{r}" for r in ext_indices],
        ext_indices,
        [req_len] * n_reqs,
        [0] * n_reqs,
        [True] * n_reqs,
        ids,
    )
    ext_slots = _slots_for(ext_indices, [0] * n_reqs, [req_len] * n_reqs)
    torch.cuda.set_sync_debug_mode("error")
    try:
        ext_step = rt.process(ext_b, ext_slots, num_computed)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    torch.testing.assert_close(ext_step.aggregated, want, rtol=1e-4, atol=1e-4)
    for i, r in enumerate(ext_indices):
        last_blk = req_blocks[r][(req_len - 1) // bs]
        assert rt.checkpoint_pool._guards[last_blk].tolist() == [
            req_len,
            int(ids[(i + 1) * req_len - 1].item()),
        ]

    # Mixed step: 2 prefix-hit prefills (requests 8, 9 with prompt gather + new ckpts)
    # + 2 decode tokens (requests 4, 5) under sync-error mode.
    hit_len, tail_len = 1024, 128
    hit_blks = hit_len // bs
    for dst_r, src_r, seq_i in ((8, 4, 0), (9, 5, 1)):
        req_blocks[dst_r][:hit_blks] = req_blocks[src_r][:hit_blks]
        rt.add_request(
            req_index=dst_r,
            wants_rows=True,
            wants_prompt_rows=True,
            num_computed_tokens=hit_len,
            token_ids=ids[seq_i * req_len : (seq_i + 1) * req_len].tolist(),
            block_ids=req_blocks[dst_r],
        )
        num_computed[dst_r] = hit_len
    num_computed[4] = req_len
    num_computed[5] = req_len
    mix_tok = torch.cat(
        [
            ids[hit_len : hit_len + tail_len],
            ids[req_len + hit_len : req_len + hit_len + tail_len],
            ids[0:1],
            ids[req_len : req_len + 1],
        ]
    )
    mix_proj = torch.cat(
        [
            proj[hit_len : hit_len + tail_len],
            proj[req_len + hit_len : req_len + hit_len + tail_len],
            proj[0:1],
            proj[req_len : req_len + 1],
        ]
    )
    tap.logits[: mix_tok.shape[0]].copy_(mix_proj)
    mix_b = _make_sync_batch(
        ["h8", "h9", "r4", "r5"],
        [8, 9, 4, 5],
        [tail_len, tail_len, 1, 1],
        [hit_len, hit_len, req_len, req_len],
        [True, True, False, False],
        mix_tok,
    )
    mix_slots = _slots_for([8, 9, 4, 5], [hit_len, hit_len, req_len, req_len], [tail_len, tail_len, 1, 1])
    torch.cuda.set_sync_debug_mode("error")
    try:
        mix_step = rt.process(mix_b, mix_slots, num_computed)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    torch.testing.assert_close(mix_step.prompt_gathers["h8"], want[:hit_len], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        mix_step.prompt_gathers["h9"], want[req_len : req_len + hit_len], rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        mix_step.aggregated[:tail_len], want[hit_len : hit_len + tail_len], rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        mix_step.aggregated[tail_len : 2 * tail_len],
        want[req_len + hit_len : req_len + hit_len + tail_len],
        rtol=1e-4,
        atol=1e-4,
    )


def test_gpu_prompt_max_reduction_parity_and_zero_sync():
    """GPU [1, P] masked-amax prompt reduction matches full rows across negative
    logits, all-NaN columns, chunked prefill, and prefix hits with zero sync."""
    from vllm.probes.runtime import _masked_amax_rows

    # Direct negative + all-NaN column check.
    raw = torch.tensor([[-5.0, float("nan")], [-2.5, float("nan")], [float("nan"), float("nan")]], device=DEV)
    red_raw = _masked_amax_rows(raw).cpu().numpy()
    assert red_raw.shape == (1, 2) and red_raw[0, 0] == pytest.approx(-2.5) and np.isnan(red_raw[0, 1])

    bs, prompt_len, hit_len = 16, 40, 32
    g = torch.Generator().manual_seed(9)
    probe = goodfire_inference.Probe.from_checkpoint(
        {"weight": torch.randn(P, H, generator=g) * 0.1, "bias": torch.full((P,), -4.0),
         "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}},
        DEV,
    )
    pack, rt = _runtime(probe, block_size=bs)
    rt.warm_up(max_rows=64, max_decode_batch=4, verify=False, min_rows=0)
    hidden = torch.randn(prompt_len + 2, H, generator=g).to(DEV)
    ids = torch.randint(5, 1000, (prompt_len + 2,), generator=g, dtype=torch.int32).to(DEV)
    want = _reference(probe, hidden, ids)
    want_max = want[:prompt_len].amax(dim=0, keepdim=True).cpu().numpy()
    blocks = [2, 5, 8]
    num_computed = torch.zeros(8, dtype=torch.int64, device=DEV)

    def _run(req_id, r_idx, start, length, is_pref, *, check_sync=False):
        pack.sites[0].logits[:length].copy_(
            goodfire_inference.score_linear_probe(hidden[start : start + length], probe.weight, probe.bias)
        )
        pos = np.arange(start, start + length)
        slots = torch.tensor(np.asarray(blocks)[pos // bs] * bs + pos % bs, device=DEV)[None, :]
        num_computed[r_idx] = start
        b = _batch([req_id], [r_idx], [length], [start], ids[start : start + length], is_pref)
        b.num_computed_tokens_np = np.asarray([start], dtype=np.int32)
        b.is_prefilling_np = np.asarray([is_pref], dtype=np.bool_)
        if check_sync:
            torch.cuda.set_sync_debug_mode("error")
        try:
            host = ProbeHostStep(rt.process(b, slots, num_computed))
        finally:
            if check_sync:
                torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        return host

    # Warm once, then chunked prefill [0..24) + [24..40) + 1 decode token.
    rt.add_request(req_index=0, wants_rows=True, wants_prompt_rows=True, reduce_prompt_rows=True,
                   prompt_len=prompt_len, num_computed_tokens=0, token_ids=ids[:prompt_len].tolist(), block_ids=blocks)
    h1 = _run("A", 0, 0, 24, True)
    h2 = _run("A", 0, 24, 16, True, check_sync=True)
    assert h1.aggregated.shape == (0, P) and h2.aggregated.shape == (0, P)
    assert h2._reduced_rows is not None and h2._reduced_rows.is_pinned() and h2.start_positions.is_pinned()
    req_rows = RequestProbeRows(prompt_len=prompt_len, return_prompt_rows=True, reduce_prompt_rows=True)
    req_rows.file(h1.request_rows()["A"])
    assert req_rows.take(num_output_tokens=0, finished=False) == (None, None)
    req_rows.file(h2.request_rows()["A"])
    out0, p0 = req_rows.take(num_output_tokens=1, finished=False)
    assert out0 is None and p0 is not None and p0.shape == (1, P)
    np.testing.assert_allclose(p0, want_max, rtol=1e-5, atol=1e-5)
    # Prefix cache hit [0..32) + tail [32..40) under zero-sync.
    rt.add_request(req_index=1, wants_rows=True, wants_prompt_rows=True, reduce_prompt_rows=True,
                   prompt_len=prompt_len, num_computed_tokens=hit_len, token_ids=ids[:prompt_len].tolist(), block_ids=blocks)
    hh = _run("B", 1, hit_len, prompt_len - hit_len, True, check_sync=True)
    assert hh.prompt_gathers["B"].shape == (1, P) and hh.aggregated.shape == (0, P)
    assert hh.prompt_gathers["B"].is_pinned()
    hit_rows = RequestProbeRows(prompt_len=prompt_len, return_prompt_rows=True, reduce_prompt_rows=True)
    hit_rows.file(hh.request_rows()["B"])
    _, p_hit = hit_rows.take(num_output_tokens=1, finished=False)
    np.testing.assert_allclose(p_hit, want_max, rtol=1e-5, atol=1e-5)
    front = ProbeRowsState()
    front.enable(True, reduce_prompt=True)
    front.add(None, p0)
    np.testing.assert_allclose(front.take_prompt(delta=True), want_max, rtol=1e-5, atol=1e-5)
    assert front.take_prompt(delta=True) is None


def test_decode_and_verify_cuda_graph_parity_and_zero_sync():
    """Probe CUDA graph matches eager bit-for-bit across decode and speculative
    verify (pure-attention and ckpt_block_table), including req_index=0 padded
    into a larger bucket, shrinking batches, overlap-safe cloned outputs, and
    zero-sync replay."""
    bs, stride, max_reqs = 16, 4, 6
    g = torch.Generator().manual_seed(41)
    opening, closing = [20, 21], [22, 23]
    mm = goodfire_inference.Probe.from_checkpoint(
        {
            "weight": torch.randn(2, H, generator=g) * 0.2,
            "bias": torch.randn(2, generator=g) * 0.1,
            "aggregation": {"type": "meanmax", "window": 4, "reset": "never"},
        },
        DEV,
    )
    cov = goodfire_inference.Probe.from_checkpoint(
        {
            "weight": torch.randn(16, H, generator=g) * 0.2,
            "bias": torch.randn(16, generator=g) * 0.1,
            "aggregation": {
                "type": "covariance",
                "readout": torch.randn(2, 8, 8, generator=g) * 0.2,
                "bias": torch.randn(2, generator=g) * 0.1,
                "positive": [1],
                "span_patterns": {"opening": opening, "closing": closing},
            },
        },
        DEV,
    )
    ps = goodfire_inference.ProbeSet([mm, cov])
    W = ps.intermediate_width

    for use_table in (False, True):
        blocks = [[1 + r * 4 + c for c in range(4)] for r in range(4)]
        blk_table = torch.zeros((max_reqs, 8), dtype=torch.int32, device=DEV)
        for r in range(4):
            blk_table[r, :4] = torch.tensor(blocks[r], dtype=torch.int32, device=DEV)

        def _mk_rt(*, use_cuda_graph: bool):
            pack = ProbePack(
                sites=(SimpleNamespace(logits=torch.zeros(512, W, device=DEV)),),
                identity=goodfire_inference.ProbeIdentity(checkpoint_hash="cg", names=("m0", "m1", "c0")),
                concatenated=torch.zeros(512, W, device=DEV),
                probe_set=ps,
            )
            rt = ProbeRuntime(
                pack=pack, max_num_reqs=max_reqs, num_slots=2048, block_size=bs,
                kv_group_id=0, device=DEV,
                mamba_group_id=1 if use_table else None,
                mamba_block_size=bs if use_table else None,
                use_cuda_graph=use_cuda_graph,
            )
            if use_cuda_graph:
                rt._graph_buckets = (4, 8, 16)
            rt.warm_up(
                max_rows=64, max_decode_batch=4, verify=True, min_rows=0,
                verify_strides=(stride,),
                ckpt_block_table=blk_table if use_table else None,
            )
            return pack, rt

        pack_e, rt_e = _mk_rt(use_cuda_graph=False)
        pack_g, rt_g = _mk_rt(use_cuda_graph=True)
        # Eager mode skips startup pre-capture; graph mode pre-captures decode + verify before step 0.
        assert len(rt_e._decode_graphs) == 0 and len(rt_e._verify_graphs) == 0
        assert len(rt_g._decode_graphs) == 1 and len(rt_g._verify_graphs) == 1

        # Build per-request token streams & KV blocks (starting at block 1; 0 is discard).
        seq_len = 48
        scores_all = torch.randn(4, seq_len, W, generator=g).to(DEV)
        toks_all = torch.randint(1, 18, (4, seq_len), generator=g, dtype=torch.int32).to(DEV)
        toks_all[:, 2:4] = torch.tensor(opening, dtype=torch.int32, device=DEV)
        toks_all[:, 6:8] = torch.tensor(closing, dtype=torch.int32, device=DEV)
        toks_all[:, 14:16] = torch.tensor(opening, dtype=torch.int32, device=DEV)
        toks_all[:, 20:22] = torch.tensor(closing, dtype=torch.int32, device=DEV)

        init_lens = [14, 15, 13, 12]
        pos = list(init_lens)
        num_comp_e = torch.zeros(max_reqs, dtype=torch.int64, device=DEV)
        num_comp_g = torch.zeros(max_reqs, dtype=torch.int64, device=DEV)
        for r, n0 in enumerate(init_lens):
            p_arr = np.arange(n0)
            sl = torch.tensor(np.asarray(blocks[r])[p_arr // bs] * bs + p_arr % bs, device=DEV)[None, :]
            for pack, rt, nc in ((pack_e, rt_e, num_comp_e), (pack_g, rt_g, num_comp_g)):
                rt.add_request(
                    req_index=r, wants_rows=True, num_computed_tokens=0,
                    token_ids=toks_all[r, :n0].tolist(), block_ids=blocks[r],
                    mamba_block_ids=blocks[r] if use_table else None,
                )
                pack.sites[0].logits[:n0].copy_(scores_all[r, :n0])
                b = _batch([f"r{r}"], [r], [n0], [0], toks_all[r, :n0], has_prefill=True)
                b.num_computed_tokens_np = np.asarray([0], dtype=np.int32)
                rt.process(b, sl, nc, ckpt_block_table=blk_table if use_table else None)
                nc[r] = n0

        # 1) Decode steps (active_b=1..4 -> bucket 4).
        prev_out, prev_snap = None, None
        for step_i, active in enumerate(([0], [0, 1, 2], [0, 2], [0, 1, 2, 3], [0])):
            n = len(active)
            sc = torch.stack([scores_all[r, pos[r]] for r in active], dim=0)
            tids = torch.stack([toks_all[r, pos[r]] for r in active], dim=0)
            sl = torch.tensor([blocks[r][pos[r] // bs] * bs + pos[r] % bs for r in active], device=DEV)[None, :]
            starts = [pos[r] for r in active]
            b = _batch([f"r{r}" for r in active], active, [1] * n, starts, tids, has_prefill=False)
            b.num_computed_tokens_np = np.asarray(starts, dtype=np.int32)
            pack_e.sites[0].logits[:n].copy_(sc)
            pack_g.sites[0].logits[:n].copy_(sc)
            step_e = rt_e.process(b, sl, num_comp_e, ckpt_block_table=blk_table if use_table else None)
            torch.cuda.set_sync_debug_mode("error")
            try:
                step_g = rt_g.process(b, sl, num_comp_g, ckpt_block_table=blk_table if use_table else None)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            if prev_out is not None:
                assert prev_out.data_ptr() != step_g.aggregated.data_ptr()
                torch.testing.assert_close(prev_out, prev_snap, atol=0.0, rtol=0.0, equal_nan=True)
            prev_out, prev_snap = step_g.aggregated, step_g.aggregated.clone()
            torch.testing.assert_close(step_g.aggregated, step_e.aggregated, atol=0.0, rtol=0.0, equal_nan=True)
            for r in active:
                pos[r] += 1
                num_comp_e[r] = num_comp_g[r] = pos[r]
        assert len(rt_e._decode_graphs) == 0 and len(rt_g._decode_graphs) == 1

        # 2) Speculative verify steps (stride=4, bucket 4).
        prev_out, prev_snap = None, None
        verify_plan = [
            ([0], [3]),
            ([0, 1, 2], [4, 2, 3]),
            ([0, 2], [1, 4]),
            ([0, 1, 2, 3], [2, 3, 1, 4]),
            ([0], [2]),
        ]
        for step_i, (active, commits) in enumerate(verify_plan):
            n = len(active)
            sc = torch.cat([scores_all[r, pos[r] : pos[r] + stride] for r in active], dim=0)
            tids = torch.cat([toks_all[r, pos[r] : pos[r] + stride] for r in active], dim=0)
            sl_list = [blocks[r][(pos[r] + k) // bs] * bs + (pos[r] + k) % bs for r in active for k in range(stride)]
            sl = torch.tensor(sl_list, device=DEV)[None, :]
            starts = [pos[r] for r in active]
            b = _batch([f"r{r}" for r in active], active, [stride] * n, starts, tids, has_prefill=False, drafts=stride - 1)
            b.num_computed_tokens_np = np.asarray(starts, dtype=np.int32)
            num_rej = torch.tensor([stride - c for c in commits], dtype=torch.int32, device=DEV)
            pack_e.sites[0].logits[: n * stride].copy_(sc)
            pack_g.sites[0].logits[: n * stride].copy_(sc)
            step_e = rt_e.process(b, sl, num_comp_e, num_rejected=num_rej, ckpt_block_table=blk_table if use_table else None)
            torch.cuda.set_sync_debug_mode("error")
            try:
                step_g = rt_g.process(b, sl, num_comp_g, num_rejected=num_rej, ckpt_block_table=blk_table if use_table else None)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            if prev_out is not None:
                assert prev_out.data_ptr() != step_g.aggregated.data_ptr()
                torch.testing.assert_close(prev_out, prev_snap, atol=0.0, rtol=0.0, equal_nan=True)
            prev_out, prev_snap = step_g.aggregated, step_g.aggregated.clone()
            for i, c in enumerate(commits):
                torch.testing.assert_close(
                    step_g.aggregated[i * stride : i * stride + c],
                    step_e.aggregated[i * stride : i * stride + c],
                    atol=0.0, rtol=0.0, equal_nan=True,
                )
            for r, c in zip(active, commits):
                pos[r] += c
                num_comp_e[r] = num_comp_g[r] = pos[r]
        assert len(rt_e._verify_graphs) == 0 and len(rt_g._verify_graphs) == 1
        assert rt_g._slot_lengths[:max_reqs].tolist() == rt_e._slot_lengths[:max_reqs].tolist()
        assert int(rt_g._slot_lengths[max_reqs].item()) == 0
        assert rt_g.checkpoint_pool._guards[0].tolist() == [-1, -1]
        torch.testing.assert_close(
            rt_g.slot_scores._scores[bs:], rt_e.slot_scores._scores[bs:], atol=0.0, rtol=0.0, equal_nan=True
        )
        assert rt_g.slot_scores._token_ids[bs:].tolist() == rt_e.slot_scores._token_ids[bs:].tolist()



