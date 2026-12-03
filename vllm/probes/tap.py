# SPDX-License-Identifier: Apache-2.0
"""Named activation taps (``<module path>@<port>``) that models place where a tensor
is complete on every rank; a custom op projects its rows into a static buffer, so
CUDA graphs and torch.compile keep the write."""

import torch
from torch import nn

from vllm.utils.torch_utils import direct_register_custom_op


def _probe_tap_project(
    scores: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    from goodfire_inference import score_linear_probe

    rows = hidden_states.shape[0]
    scores[:rows].copy_(score_linear_probe(hidden_states, weight, bias))


def _probe_tap_project_fake(
    scores: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    return None


direct_register_custom_op(
    op_name="probe_tap_project",
    op_func=_probe_tap_project,
    mutates_args=["scores"],
    fake_impl=_probe_tap_project_fake,
)


class TapPoint(nn.Module):
    """One named tap site. Holds no parameters, so weight loading ignores it."""

    def __init__(self, *, site: str, hidden_size: int):
        super().__init__()
        self.site = site
        self.hidden_size = hidden_size
        self._projection: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None

    @property
    def active(self) -> bool:
        return self._projection is not None

    def enable_projection(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        assert self._projection is None, f"tap {self.site} enabled twice"
        assert weight.ndim == 2 and weight.shape[1] == self.hidden_size
        assert bias.shape == (weight.shape[0],) and scores.shape[1] == weight.shape[0]
        self._projection = (weight, bias, scores)

    def capture(self, hidden_states: torch.Tensor | None) -> None:
        if self._projection is None:
            return
        assert hidden_states is not None, (
            f"tap {self.site} is enabled but this forward path does not expose "
            "its tensor (a quantized norm output)"
        )
        weight, bias, scores = self._projection
        assert hidden_states.shape[0] <= scores.shape[0], (
            f"tap {self.site}: {hidden_states.shape[0]} rows exceed the probe "
            f"buffer's {scores.shape[0]}"
        )
        torch.ops.vllm.probe_tap_project(scores, hidden_states, weight, bias)


def layer_output_tap(*, layers_prefix: str, layer: int, hidden_size: int) -> TapPoint:
    """Tap on decoder layer ``layer``'s output, the residual stream after it."""
    return TapPoint(site=f"{layers_prefix}.{layer}@output", hidden_size=hidden_size)


def mixer_input_tap(*, prefix: str, hidden_size: int) -> TapPoint:
    """Tap on a sequence mixer's input (the input norm's output) at
    ``<prefix>@input``, where ``prefix`` is the mixer's checkpoint path."""
    return TapPoint(site=f"{prefix}@input", hidden_size=hidden_size)


def _collect_tap_sites(model: nn.Module) -> dict[str, TapPoint]:
    sites: dict[str, TapPoint] = {}
    for tap in model.modules():
        if not isinstance(tap, TapPoint):
            continue
        assert tap.site not in sites, f"duplicate tap site {tap.site}"
        sites[tap.site] = tap
    return sites


def _match_tap_site(
    sites: dict[str, TapPoint],
    hook_path: str,
    model: nn.Module,
    *,
    allow_missing: bool,
) -> str | None:
    site = hook_path if "@" in hook_path else f"{hook_path}@output"
    if site in sites:
        return site
    module_path, port = site.split("@")
    parts = module_path.split(".")
    assert "layers" in parts, (
        "tap resolution needs a hook path under a decoder layer "
        f"(model.layers.<N>[.<module>@<port>]), got {hook_path!r}"
    )
    layers_at = len(parts) - 1 - parts[::-1].index("layers")
    tail = "." + ".".join(parts[layers_at:]) + "@" + port
    matches = [name for name in sites if name.endswith(tail)]
    if allow_missing and not matches:
        return None
    assert len(matches) == 1, (
        f"tap resolution needs exactly one '@{port}' tap for {hook_path!r}, "
        f"found {matches}; {type(model).__name__} declares "
        f"{sorted(sites)[:4]}..."
    )
    return matches[0]


def resolve_local_taps(
    model: nn.Module, hook_paths: list[str]
) -> dict[str, TapPoint]:
    """Resolve the subset of ``hook_paths`` whose TapPoint lives on this model
    shard (non-owned PP stages hold PPMissingLayer and have no TapPoint)."""
    sites = _collect_tap_sites(model)
    resolved: dict[str, TapPoint] = {}
    for path in hook_paths:
        matched = _match_tap_site(sites, path, model, allow_missing=True)
        if matched is not None:
            resolved[path] = sites[matched]
    return resolved


def resolve_taps(model: nn.Module, hook_paths: list[str]) -> dict[str, TapPoint]:
    """The tap behind every hook path (``model.layers.N`` is its ``@output`` tap),
    matched by name or by its ``layers.<N>...@<port>`` tail."""
    sites = _collect_tap_sites(model)
    out: dict[str, TapPoint] = {}
    for path in hook_paths:
        matched = _match_tap_site(sites, path, model, allow_missing=False)
        assert matched is not None
        out[path] = sites[matched]
    return out
