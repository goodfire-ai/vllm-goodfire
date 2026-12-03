# SPDX-License-Identifier: Apache-2.0
"""Prefill/Decode (PD) disaggregation handoff for probe monitoring.

Transfers the post-prefill fold state (FP32 bytes) and prompt-side
MMP evaluation through vLLM's backend-agnostic ``kv_transfer_params`` channel
(under the ``"goodfire_probe"`` key), working across all ``KVConnectorBase_V1``
PD backends without RDMA KV layout changes.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.probes.mmp import (
    make_choice_monitor,
    needs_prompt_scores,
    non_stream_monitoring,
)

if TYPE_CHECKING:
    import torch
    from goodfire_inference.mmp import MonitorConfig, PlatformProbe

PD_PROBE_KEY = "goodfire_probe"


def is_remote_decode_request(kv_transfer_params: Mapping[str, Any] | None) -> bool:
    """True on a Prefill worker handling a PD request (``do_remote_decode``)."""
    return bool(
        isinstance(kv_transfer_params, Mapping)
        and kv_transfer_params.get("do_remote_decode")
    )


def get_pd_probe_handoff(
    kv_transfer_params: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract ``kv_transfer_params['goodfire_probe']`` when present."""
    if not isinstance(kv_transfer_params, Mapping):
        return None
    handoff = kv_transfer_params.get(PD_PROBE_KEY)
    return handoff if isinstance(handoff, dict) else None


def get_decode_probe_handoff(
    kv_transfer_params: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract ``goodfire_probe`` for a Decode worker request (requires
    ``do_remote_prefill`` and not ``do_remote_decode``)."""
    if (
        not isinstance(kv_transfer_params, Mapping)
        or not kv_transfer_params.get("do_remote_prefill")
        or kv_transfer_params.get("do_remote_decode")
    ):
        return None
    return get_pd_probe_handoff(kv_transfer_params)


def pack_probe_state(
    state: np.ndarray | torch.Tensor | None,
    *,
    checkpoint_hash: str,
    prefix_len: int,
    last_token_id: int,
    prompt_tokens: int,
) -> dict[str, Any]:
    """Serialize a post-prefill FP32 probe fold state for ``kv_transfer_params``."""
    prefix_len = int(prefix_len)
    prompt_tokens = int(prompt_tokens)
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be non-negative, got {prefix_len}")
    if prefix_len == 0:
        state_b64 = ""
        last_token_id = -1
    else:
        if state is None:
            raise ValueError("state is required when prefix_len > 0")
        arr = (
            state.detach().to("cpu", dtype=None).numpy()
            if hasattr(state, "detach")
            else np.asarray(state)
        )
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        state_b64 = base64.b64encode(arr_f32).decode("ascii")
        last_token_id = int(last_token_id)
    return {
        "hash": checkpoint_hash,
        "prefix_len": prefix_len,
        "last_token_id": last_token_id,
        "state_b64": state_b64,
        "prompt_tokens": prompt_tokens,
    }


def unpack_probe_state(
    handoff: Mapping[str, Any],
    *,
    expected_hash: str,
    expected_prefix_len: int,
    expected_last_token_id: int | None,
    state_width: int,
) -> np.ndarray | None:
    """Validate and decode ``goodfire_probe``; fails closed on any mismatch."""
    if not isinstance(handoff, Mapping):
        raise ValueError("goodfire_probe handoff must be a mapping")
    got_hash = handoff.get("hash")
    if got_hash != expected_hash:
        raise ValueError(
            f"probe checkpoint hash mismatch between Prefill and Decode: "
            f"got {got_hash!r}, expected {expected_hash!r}"
        )
    raw_prefix = handoff.get("prefix_len")
    if not isinstance(raw_prefix, int) or isinstance(raw_prefix, bool):
        raise ValueError(f"goodfire_probe invalid prefix_len: {raw_prefix!r}")
    if raw_prefix != int(expected_prefix_len):
        raise ValueError(
            f"goodfire_probe prefix_len mismatch: handoff has {raw_prefix}, "
            f"Decode expects {expected_prefix_len}"
        )
    state_b64 = handoff.get("state_b64")
    if not isinstance(state_b64, str):
        raise ValueError("goodfire_probe missing string state_b64")
    if expected_prefix_len == 0:
        if state_b64 != "":
            raise ValueError(
                "goodfire_probe must have empty state_b64 when prefix_len == 0"
            )
        return None
    raw_tok = handoff.get("last_token_id")
    if not isinstance(raw_tok, int) or isinstance(raw_tok, bool):
        raise ValueError(f"goodfire_probe invalid last_token_id: {raw_tok!r}")
    if expected_last_token_id is None or raw_tok != int(expected_last_token_id):
        raise ValueError(
            f"goodfire_probe last_token_id mismatch: handoff has {raw_tok}, "
            f"Decode expects {expected_last_token_id}"
        )
    try:
        raw_bytes = base64.b64decode(state_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"goodfire_probe corrupt state_b64 payload: {exc}") from exc
    expected_bytes = int(state_width) * 4
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"goodfire_probe state size mismatch: got {len(raw_bytes)} bytes, "
            f"expected {expected_bytes} ({state_width} FP32 values)"
        )
    return np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32, copy=True)


def evaluate_prompt_monitoring(
    monitors: tuple[MonitorConfig, ...],
    probes: tuple[PlatformProbe, ...],
    *,
    prompt_probe_scores: np.ndarray | None,
    prompt_tokens: int,
    probe_names: Sequence[str],
    aborted: bool = False,
    prompt_reduced: bool = False,
) -> tuple[dict[str, float], list[str]]:
    """Evaluate prompt-reading monitors via public ``goodfire_inference.mmp``
    APIs. Returns ``(prompt_events, fired_once_monitor_names)``."""
    if not any(m.on != "output" for m in monitors):
        return {}, []
    cm = make_choice_monitor(
        monitors,
        probes,
        prompt_rows=True,
        prompt_scores=False,
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    )
    role_mon, _ = cm.step(
        new_tokens=0,
        probe_scores=None,
        prompt_probe_scores=prompt_probe_scores,
        prompt_tokens=prompt_tokens,
        finished=False,
        aborted=aborted,
    )
    events = dict((role_mon or {}).get("events", {}))
    fired = [m.name for m in monitors if m.repeat == "once" and m.name in events]
    return events, fired


def attach_prompt_monitoring(
    handoff: dict[str, Any],
    *,
    prompt_events: Mapping[str, float],
    fired: Sequence[str],
) -> dict[str, Any]:
    """Attach prompt MMP results onto a ``goodfire_probe`` handoff dict."""
    updated = dict(handoff)
    if prompt_events:
        updated["prompt_events"] = dict(prompt_events)
    if fired:
        updated["fired"] = list(fired)
    return updated


def decode_monitors_for_handoff(
    monitors: tuple[MonitorConfig, ...],
    handoff: Mapping[str, Any],
) -> tuple[tuple[MonitorConfig, ...], dict[str, float]]:
    """Filter out ``repeat='once'`` monitors already fired on Prefill and
    return ``(decode_monitors, prompt_events)``."""
    raw_events = handoff.get("prompt_events")
    prompt_events = (
        {str(k): float(v) for k, v in raw_events.items()}
        if isinstance(raw_events, Mapping)
        else {}
    )
    raw_fired = handoff.get("fired")
    fired = (
        {str(name) for name in raw_fired}
        if isinstance(raw_fired, Sequence) and not isinstance(raw_fired, (str, bytes))
        else set()
    )
    decode_monitors = tuple(
        m for m in monitors if not (m.repeat == "once" and m.name in fired)
    )
    return decode_monitors, prompt_events


def merge_prompt_events(
    monitoring: dict[str, Any],
    prompt_events: Mapping[str, float],
) -> dict[str, Any]:
    """Merge precomputed prompt events into a monitoring dict's ``events``."""
    if not prompt_events:
        return monitoring
    merged = dict(prompt_events)
    for name, value in (monitoring.get("events") or {}).items():
        merged[name] = max(merged.get(name, value), value)
    monitoring["events"] = merged
    return monitoring


def attach_tail_prompt_scores(
    monitoring: dict[str, Any],
    tail_prompt_scores: np.ndarray | None,
    *,
    first_position: int,
    probes: tuple[PlatformProbe, ...],
    probe_names: Sequence[str],
) -> dict[str, Any]:
    """Prepend Decode-computed tail prompt scores (hybrid-SSM ``_p_side_truncated``)
    so Prefill ``[0..L')`` + Decode ``[L'..end)`` cover every token contiguously."""
    if tail_prompt_scores is None or tail_prompt_scores.shape[0] == 0 or not probes:
        return monitoring
    col_idx = {name: i for i, name in enumerate(probe_names)}
    tail_by_name = {
        p.name: [
            None if v != v else v
            for v in tail_prompt_scores[:, col_idx[p.name]].tolist()
        ]
        for p in probes
    }
    scores_obj = monitoring.get("scores")
    if isinstance(scores_obj, dict):
        for p in probes:
            tail = tail_by_name[p.name]
            entry = scores_obj.get(p.name)
            if isinstance(entry, dict):
                entry["first_position"] = first_position
                entry["values"] = tail + list(entry.get("values", ()))
            else:
                scores_obj[p.name] = {"first_position": first_position, "values": tail}
    else:
        monitoring["scores"] = {
            p.name: {"first_position": first_position, "values": tail_by_name[p.name]}
            for p in probes
        }
    return monitoring


def _apply_tail_prompt_monitoring(
    decode_monitors: tuple[MonitorConfig, ...],
    probes: tuple[PlatformProbe, ...],
    prompt_events: dict[str, float],
    *,
    prompt_probe_scores: np.ndarray | None,
    tail_tokens: int,
    aborted: bool,
    probe_names: Sequence[str],
    prompt_reduced: bool = False,
) -> tuple[tuple[MonitorConfig, ...], bool]:
    """Evaluate Decode-computed tail prompt tokens (``_p_side_truncated``) and
    return ``(remaining_decode_monitors, monitor_list_changed)``."""
    if tail_tokens <= 0 or not decode_monitors or prompt_probe_scores is None:
        return decode_monitors, False
    tail_events, tail_fired = evaluate_prompt_monitoring(
        decode_monitors,
        probes,
        prompt_probe_scores=prompt_probe_scores,
        prompt_tokens=tail_tokens,
        aborted=aborted,
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    )
    for k, v in tail_events.items():
        prompt_events[k] = max(prompt_events.get(k, v), v)
    if not tail_fired:
        return decode_monitors, False
    filtered = tuple(
        m for m in decode_monitors if not (m.repeat == "once" and m.name in tail_fired)
    )
    return filtered, True


def needs_pd_prompt_scores(
    monitors: tuple[MonitorConfig, ...],
    kv_transfer_params: Mapping[str, Any] | None,
    *,
    prompt_len: int,
    return_probe_scores: bool,
) -> bool:
    """Whether the engine needs prompt probe scores for a monitored request,
    skipping prompt scores already evaluated on Prefill under PD."""
    if not needs_prompt_scores(monitors, return_probe_scores=return_probe_scores):
        return False
    handoff = get_decode_probe_handoff(kv_transfer_params)
    if handoff is None:
        return True
    return int(handoff.get("prompt_tokens", prompt_len)) < prompt_len


class PDStreamMonitor:
    """Streaming chat-completion MMP monitor with PD Prefill/Decode support."""

    def __init__(
        self,
        monitors: tuple[MonitorConfig, ...],
        probes: tuple[PlatformProbe, ...],
        *,
        kv_transfer_params: Mapping[str, Any] | None,
        return_probe_scores: bool,
        probe_names: Sequence[str],
        prompt_reduced: bool = False,
    ) -> None:
        self._monitors = monitors
        self._probes = probes
        self._probe_names = tuple(probe_names)
        self._return_probe_scores = bool(return_probe_scores)
        self._prompt_reduced = bool(prompt_reduced)
        self._is_remote_decode = is_remote_decode_request(kv_transfer_params)
        self._pd_handoff = get_decode_probe_handoff(kv_transfer_params)
        self._pd_prompt_events: dict[str, float] = {}
        self._decode_monitors = monitors
        if self._pd_handoff is not None:
            self._decode_monitors, self._pd_prompt_events = decode_monitors_for_handoff(
                monitors, self._pd_handoff
            )
            self._monitor = make_choice_monitor(
                self._decode_monitors,
                probes,
                prompt_rows=False,
                prompt_scores=False,
                probe_names=self._probe_names,
            )
        else:
            prompt_rows = needs_prompt_scores(
                monitors, return_probe_scores=self._return_probe_scores
            )
            self._monitor = make_choice_monitor(
                monitors,
                probes,
                prompt_rows=prompt_rows,
                prompt_scores=self._return_probe_scores,
                probe_names=self._probe_names,
                prompt_reduced=prompt_rows and self._prompt_reduced,
            )
        self._prefill_prompt_events: dict[str, float] = {}
        self._prefill_fired: list[str] = []
        self._first = True

    def step(
        self, res: Any, num_prompt_tokens: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Advance monitoring by one engine ``RequestOutput`` (``n = 1``)."""
        out0 = res.outputs[0]
        first, self._first = self._first, False
        finished = out0.finish_reason is not None
        aborted = out0.finish_reason == "abort"

        if self._pd_handoff is not None:
            prefill_prompt_tokens = int(
                self._pd_handoff.get("prompt_tokens", num_prompt_tokens)
            )
            tail_tokens = max(num_prompt_tokens - prefill_prompt_tokens, 0)
            if first:
                self._decode_monitors, changed = _apply_tail_prompt_monitoring(
                    self._decode_monitors,
                    self._probes,
                    self._pd_prompt_events,
                    prompt_probe_scores=res.prompt_probe_scores,
                    tail_tokens=tail_tokens,
                    aborted=aborted,
                    probe_names=self._probe_names,
                    prompt_reduced=self._prompt_reduced,
                )
                if changed:
                    self._monitor = make_choice_monitor(
                        self._decode_monitors,
                        self._probes,
                        prompt_rows=False,
                        prompt_scores=False,
                        probe_names=self._probe_names,
                    )
            role_mon, seg_mon = self._monitor.step(
                new_tokens=len(out0.token_ids),
                probe_scores=out0.probe_scores,
                prompt_probe_scores=None,
                prompt_tokens=num_prompt_tokens,
                finished=finished,
                aborted=aborted,
            )
            if role_mon is not None:
                merge_prompt_events(role_mon, self._pd_prompt_events)
                if (
                    self._return_probe_scores
                    and tail_tokens > 0
                    and res.prompt_probe_scores is not None
                ):
                    attach_tail_prompt_scores(
                        role_mon,
                        res.prompt_probe_scores,
                        first_position=prefill_prompt_tokens,
                        probes=self._probes,
                        probe_names=self._probe_names,
                    )
            return role_mon, seg_mon

        exported = (
            get_pd_probe_handoff(res.kv_transfer_params)
            if self._is_remote_decode
            else None
        )
        step_prompt_tokens = (
            int(exported.get("prompt_tokens", num_prompt_tokens))
            if exported is not None
            else num_prompt_tokens
        )
        role_mon, seg_mon = self._monitor.step(
            new_tokens=len(out0.token_ids),
            probe_scores=out0.probe_scores,
            prompt_probe_scores=res.prompt_probe_scores,
            prompt_tokens=step_prompt_tokens,
            finished=finished,
            aborted=aborted,
        )
        if self._is_remote_decode:
            if role_mon and role_mon.get("events"):
                self._prefill_prompt_events = dict(role_mon["events"])
                self._prefill_fired = [
                    m.name
                    for m in self._monitors
                    if m.repeat == "once" and m.name in self._prefill_prompt_events
                ]
            if (
                exported is not None
                and res.kv_transfer_params is not None
                and (self._prefill_prompt_events or self._prefill_fired)
            ):
                res.kv_transfer_params = {
                    **res.kv_transfer_params,
                    PD_PROBE_KEY: attach_prompt_monitoring(
                        exported,
                        prompt_events=self._prefill_prompt_events,
                        fired=self._prefill_fired,
                    ),
                }
        return role_mon, seg_mon


def pd_non_stream_monitoring(
    monitors: tuple[MonitorConfig, ...],
    probes: tuple[PlatformProbe, ...],
    *,
    request_kv_transfer_params: Mapping[str, Any] | None,
    response_kv_transfer_params: dict[str, Any] | None,
    return_probe_scores: bool,
    probe_scores: np.ndarray | None,
    prompt_probe_scores: np.ndarray | None,
    prompt_tokens: int,
    aborted: bool,
    probe_names: Sequence[str],
    prompt_reduced: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Non-streaming chat-completion MMP monitoring with PD support. Returns
    ``(monitoring_dict, updated_response_kv_transfer_params)``."""
    pd_handoff = get_decode_probe_handoff(request_kv_transfer_params)
    if pd_handoff is not None:
        decode_monitors, pd_prompt_events = decode_monitors_for_handoff(
            monitors, pd_handoff
        )
        prefill_prompt_tokens = int(pd_handoff.get("prompt_tokens", prompt_tokens))
        tail_tokens = max(prompt_tokens - prefill_prompt_tokens, 0)
        decode_monitors, _ = _apply_tail_prompt_monitoring(
            decode_monitors,
            probes,
            pd_prompt_events,
            prompt_probe_scores=prompt_probe_scores,
            tail_tokens=tail_tokens,
            aborted=aborted,
            probe_names=probe_names,
            prompt_reduced=prompt_reduced,
        )
        monitoring = merge_prompt_events(
            non_stream_monitoring(
                decode_monitors,
                probes,
                prompt_rows=False,
                prompt_scores=False,
                probe_scores=probe_scores,
                prompt_probe_scores=None,
                prompt_tokens=prompt_tokens,
                aborted=aborted,
                probe_names=probe_names,
            ),
            pd_prompt_events,
        )
        if return_probe_scores and tail_tokens > 0 and prompt_probe_scores is not None:
            attach_tail_prompt_scores(
                monitoring,
                prompt_probe_scores,
                first_position=prefill_prompt_tokens,
                probes=probes,
                probe_names=probe_names,
            )
        return monitoring, response_kv_transfer_params

    is_remote_decode = is_remote_decode_request(request_kv_transfer_params)
    exported = (
        get_pd_probe_handoff(response_kv_transfer_params) if is_remote_decode else None
    )
    eval_prompt_tokens = (
        int(exported.get("prompt_tokens", prompt_tokens))
        if exported is not None
        else prompt_tokens
    )
    prompt_rows = needs_prompt_scores(
        monitors, return_probe_scores=bool(return_probe_scores)
    )
    use_reduced = prompt_rows and bool(prompt_reduced)
    monitoring = non_stream_monitoring(
        monitors,
        probes,
        prompt_rows=prompt_rows,
        prompt_scores=bool(return_probe_scores),
        probe_scores=probe_scores,
        prompt_probe_scores=prompt_probe_scores,
        prompt_tokens=eval_prompt_tokens,
        aborted=aborted,
        probe_names=probe_names,
        prompt_reduced=use_reduced,
    )
    updated_kv = response_kv_transfer_params
    if (
        is_remote_decode
        and exported is not None
        and response_kv_transfer_params is not None
        and any(m.on != "output" for m in monitors)
    ):
        # Prefill (max_tokens=1) has no scored output tokens, so monitoring["events"]
        # already holds the exact prompt events when probe_scores is empty.
        if probe_scores is not None and probe_scores.shape[0] > 0:
            p_events, p_fired = evaluate_prompt_monitoring(
                monitors,
                probes,
                prompt_probe_scores=prompt_probe_scores,
                prompt_tokens=eval_prompt_tokens,
                aborted=aborted,
                probe_names=probe_names,
                prompt_reduced=use_reduced,
            )
        else:
            p_events = dict((monitoring or {}).get("events", {}))
            p_fired = [
                m.name for m in monitors if m.repeat == "once" and m.name in p_events
            ]
        updated_kv = {
            **response_kv_transfer_params,
            PD_PROBE_KEY: attach_prompt_monitoring(
                exported, prompt_events=p_events, fired=p_fired
            ),
        }
    return monitoring, updated_kv


def should_force_pd_recompute(
    *,
    num_local_computed_tokens: int,
    pd_prefix_len: int,
    ckpt_stride: int,
) -> bool:
    """True when resuming a non-SSM PD request without a handoff at
    ``num_local_computed_tokens`` would hit an unpopulated intermediate
    externally pulled block (which has no probe checkpoint in Decode's pool)."""
    if num_local_computed_tokens <= 0 or num_local_computed_tokens > pd_prefix_len:
        return False
    if num_local_computed_tokens == pd_prefix_len and pd_prefix_len % ckpt_stride == 0:
        return False
    return True


def should_recompute_pd_local_hit(
    request: Any,
    num_local_computed_tokens: int,
    *,
    has_probes: bool,
    has_mamba_layers: bool,
    ckpt_stride: int,
) -> bool:
    """Scheduler guard: force recompute from token 0 when a preempted or
    failed-load non-SSM PD request hits an uncheckpointed externally pulled block."""
    if (
        not has_probes
        or has_mamba_layers
        or request.pd_probe_handoff is not None
        or request.pd_probe_prefix_len is None
    ):
        return False
    return should_force_pd_recompute(
        num_local_computed_tokens=num_local_computed_tokens,
        pd_prefix_len=request.pd_probe_prefix_len,
        ckpt_stride=ckpt_stride,
    )


def probe_pd_export_target(request: Any) -> int | None:
    """Target prefix_len to export on Prefill completion, or None if not PD Prefill."""
    params = request.kv_transfer_params
    if not params or not params.get("do_remote_decode"):
        return None
    if params.get("_p_side_truncated"):
        return request.num_prompt_tokens
    return max(request.num_prompt_tokens - 1, 0)


def take_probe_pd_handoff(request: Any) -> dict[str, Any] | None:
    """Consume a Decode request's ``goodfire_probe`` handoff on initial admission;
    returns None when the request skips external KV reads."""
    handoff = request.pd_probe_handoff
    request.pd_probe_handoff = None
    return None if request.skip_reading_external_kv else handoff


def attach_exported_probe_handoff(
    request: Any,
    kv_transfer_params: dict[str, Any] | None,
    *,
    finished_ok: bool,
) -> dict[str, Any] | None:
    """Attach a Prefill-exported ``goodfire_probe`` dict to ``kv_transfer_params``
    when the request completed normally, always clearing the request slot."""
    handoff = request._exported_probe_handoff
    request._exported_probe_handoff = None
    if handoff is None or not finished_ok:
        return kv_transfer_params
    return {**(kv_transfer_params or {}), PD_PROBE_KEY: handoff}


def sanitize_kv_transfer_params(
    kv_transfer_params: dict[str, Any] | None,
    *,
    keep_probe_handoff: bool,
) -> dict[str, Any] | None:
    """Strip internal ``goodfire_probe`` from client-visible Decode responses."""
    if (
        kv_transfer_params is None
        or keep_probe_handoff
        or PD_PROBE_KEY not in kv_transfer_params
    ):
        return kv_transfer_params
    cleaned = {k: v for k, v in kv_transfer_params.items() if k != PD_PROBE_KEY}
    return cleaned or None
