# SPDX-License-Identifier: Apache-2.0
"""vLLM chat-completions binding for the model monitoring protocol (mmp):
lazy import and version check for ``goodfire_inference.mmp``, vLLM request
validation (``n == 1``), and thin re-exports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from goodfire_inference.mmp import (
        ChoiceMonitor,
        MmpConfig,
        MonitorConfig,
        PlatformProbe,
    )

# The mmp version this engine serves (GET /monitors).
MMP_VERSION = 1


def _mmp():
    from goodfire_inference import mmp

    if mmp.MMP_VERSION != MMP_VERSION:
        raise ImportError(
            f"goodfire-inference implements mmp version {mmp.MMP_VERSION}; "
            f"this engine serves version {MMP_VERSION}"
        )
    return mmp


def load_mmp_config(path: str) -> MmpConfig:
    return _mmp().load_mmp_config(path)


def load_probe_names(manifest_path: str) -> tuple[str, ...]:
    """Probe output column names in ``ProbeSet`` order, read on CPU."""
    from goodfire_inference import probe_manifest_metadata

    from vllm.probes.loader import canonical_probe_hook_path

    return probe_manifest_metadata(
        manifest_path, canonicalize_hook=canonical_probe_hook_path
    ).identity.names


def validate_reported_probes(config: MmpConfig, names: Sequence[str]) -> None:
    _mmp().validate_reported_probes(config, names)


def capabilities_payload(config: MmpConfig | None) -> dict[str, Any]:
    """``GET /monitors`` payload; works even when no ``--mmp-config`` is loaded."""
    if config is None:
        return {"version": MMP_VERSION, "monitors": []}
    return _mmp().capabilities_payload(config)


def select_monitors(
    deployed: tuple[MonitorConfig, ...] | None, request: Any
) -> tuple[MonitorConfig, ...] | None:
    """The monitors that run for a chat request, or None when it is not monitored:
    it names no `requested_monitors` and no monitor is always-on."""
    if deployed is None:
        if request.requested_monitors is None:
            return None
        raise ValueError(
            "requested_monitors requires a server that deploys monitors "
            "([mmp.monitors] in --mmp-config)"
        )
    selected = _mmp().select_monitors(deployed, request.requested_monitors)
    if selected is not None and (request.n or 1) != 1:
        raise ValueError("monitored requests take n = 1 on this server")
    return selected


def needs_prompt_scores(
    monitors: tuple[MonitorConfig, ...], *, return_probe_scores: bool
) -> bool:
    """Whether a monitored request needs the prompt's probe rows: a monitor scores
    the prompt, or the client asked for the prompt's scores."""
    return _mmp().needs_prompt_scores(
        monitors, return_probe_scores=return_probe_scores
    )


def can_reduce_prompt_max(
    monitors: tuple[MonitorConfig, ...], *, return_probe_scores: bool
) -> bool:
    """Whether prompt probe rows can be reduced on-device to ``[1, P]``."""
    return _mmp().can_reduce_prompt_max(
        monitors, return_probe_scores=return_probe_scores
    )


def make_choice_monitor(
    monitors: tuple[MonitorConfig, ...],
    probes: tuple[PlatformProbe, ...],
    *,
    prompt_rows: bool,
    prompt_scores: bool,
    probe_names: Sequence[str],
    prompt_reduced: bool = False,
) -> ChoiceMonitor:
    return _mmp().ChoiceMonitor(
        monitors,
        probes,
        prompt_rows=prompt_rows,
        prompt_scores=prompt_scores,
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    )


def non_stream_monitoring(
    monitors: tuple[MonitorConfig, ...],
    probes: tuple[PlatformProbe, ...],
    *,
    prompt_rows: bool,
    prompt_scores: bool,
    probe_scores: np.ndarray | None,
    prompt_probe_scores: np.ndarray | None,
    prompt_tokens: int,
    aborted: bool,
    probe_names: Sequence[str],
    prompt_reduced: bool = False,
) -> dict[str, Any]:
    return _mmp().non_stream_monitoring(
        monitors,
        probes,
        prompt_rows=prompt_rows,
        prompt_scores=prompt_scores,
        probe_scores=probe_scores,
        prompt_probe_scores=prompt_probe_scores,
        prompt_tokens=prompt_tokens,
        aborted=aborted,
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    )


def unscored_tail(
    text: str,
    ids: Sequence[int],
    tokenizer: Any,
    *,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
) -> int:
    """The length of the end of ``text``, one output's new text, that the last of
    ``ids`` decodes to; that token has no probe row yet. 0 when the cut is not
    exact."""

    def decode(token_ids: Sequence[int]) -> str:
        try:
            return tokenizer.decode(
                list(token_ids),
                skip_special_tokens=skip_special_tokens,
                spaces_between_special_tokens=spaces_between_special_tokens,
            )
        except TypeError:
            return tokenizer.decode(
                list(token_ids), skip_special_tokens=skip_special_tokens
            )

    return _mmp().unscored_tail(text, ids, decode)
