# SPDX-License-Identifier: Apache-2.0
"""Load a TOML probe manifest with goodfire-inference and bind its projections
onto the model's activation taps."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from goodfire_inference import ProbeIdentity, ProbeSet

logger = init_logger(__name__)

_TAP_HOOK_RE = re.compile(r"^(?:\w+\.)*(layers\.\d+(?:(?:\.\w+)*@\w+)?)$")
_HOOK_PATHS = (
    "a tap the model places, <module>@<port>, such as "
    "model.layers.N.self_attn@input, or a layer output model.layers.N"
)


class ProbeInferenceError(ValueError):
    """Rejected probe install (shape, hook path, or runtime incompatibility)."""


def canonical_probe_hook_path(hook_path: str) -> str:
    """One spelling per site: ``model.layers.N[...@<port>]``."""
    tap = _TAP_HOOK_RE.fullmatch(hook_path.strip())
    if tap is None:
        raise ProbeInferenceError(
            f"a probe hook path must be {_HOOK_PATHS}, got {hook_path!r}"
        )
    return f"model.{tap.group(1)}"


@dataclass(frozen=True)
class ProbeSite:
    hook_path: str
    # [max_rows, P] fp32, the tap's projection target; CUDA graphs bind it.
    logits: torch.Tensor


@dataclass(frozen=True)
class UpstreamProbeSlice:
    """One upstream PP stage's site columns inside the relayed PP buffer."""

    hook_path: str
    col_start: int
    col_end: int


@dataclass(frozen=True)
class ProbeRelayStage:
    """Per-stage PP relay state for TP rank 0."""

    # Columns received from earlier PP stages in IntermediateTensors.
    upstream_width: int
    # Local sites owned by this PP stage, in manifest order.
    local_sites: tuple[ProbeSite, ...]
    # Columns sent to the next PP stage (0 on the last PP stage or when no
    # site is owned by this stage or any earlier stage).
    outbound_width: int
    # Static [max_rows, outbound_width] fp32 send buffer when combining
    # upstream and/or multiple local sites; None on pass-through, single local
    # site with no upstream, or the last PP stage.
    outbound_buffer: torch.Tensor | None = None

    def pack_outbound(
        self,
        upstream: torch.Tensor | None,
        num_tokens: int,
    ) -> torch.Tensor | None:
        """Build ``[num_tokens, outbound_width]`` FP32 projections to send to
        the next PP stage, or None when nothing needs to be sent."""
        if self.outbound_width == 0:
            return None
        if not self.local_sites:
            assert upstream is not None
            return upstream[:num_tokens]
        if self.upstream_width == 0 and len(self.local_sites) == 1:
            return self.local_sites[0].logits[:num_tokens]
        assert self.outbound_buffer is not None
        if num_tokens > self.outbound_buffer.shape[0]:
            raise RuntimeError(
                f"probe relay buffer holds {self.outbound_buffer.shape[0]} rows "
                f"but this forward has {num_tokens}"
            )
        cols: list[torch.Tensor] = []
        if self.upstream_width > 0:
            assert upstream is not None
            cols.append(upstream[:num_tokens])
        cols.extend(site.logits[:num_tokens] for site in self.local_sites)
        dest = self.outbound_buffer[:num_tokens]
        torch.cat(cols, dim=1, out=dest)
        return dest


@dataclass
class ProbePack:
    """One projection block per site (local or relayed from an earlier PP
    stage), and the probe set that folds their columns in manifest order."""

    sites: tuple[ProbeSite, ...]
    identity: ProbeIdentity
    # [max_rows, P_total] concatenation target of a multi-site pack
    concatenated: torch.Tensor
    probe_set: ProbeSet
    # Manifest-ordered column sources (defaults to `sites` for PP=1 callers).
    sources: tuple[ProbeSite | UpstreamProbeSlice, ...] = ()
    _upstream_buffer: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not self.sources:
            self.sources = self.sites

    @property
    def upstream_width(self) -> int:
        return sum(
            s.col_end - s.col_start
            for s in self.sources
            if isinstance(s, UpstreamProbeSlice)
        )

    def bind_upstream_buffer(self, buffer: torch.Tensor) -> None:
        """Bind the persistent PP receive buffer for upstream tap columns."""
        expected = self.upstream_width
        if buffer.ndim != 2 or buffer.shape[1] != expected:
            raise RuntimeError(
                f"upstream probe buffer shape {tuple(buffer.shape)} does not "
                f"match expected width {expected}"
            )
        self._upstream_buffer = buffer

    def assemble(self, num_tokens: int) -> torch.Tensor:
        """``[T, P_total]`` raw scores of this forward's rows."""
        if num_tokens > self.concatenated.shape[0]:
            raise RuntimeError(
                f"probe score buffers hold {self.concatenated.shape[0]} rows but "
                f"this forward has {num_tokens}"
            )
        if (
            self._upstream_buffer is not None
            and num_tokens > self._upstream_buffer.shape[0]
        ):
            raise RuntimeError(
                f"upstream probe buffer holds {self._upstream_buffer.shape[0]} rows "
                f"but this forward has {num_tokens}"
            )
        cols: list[torch.Tensor] = []
        for src in self.sources:
            if isinstance(src, UpstreamProbeSlice):
                assert self._upstream_buffer is not None, (
                    "upstream probe relay buffer was not bound on the last PP stage"
                )
                cols.append(
                    self._upstream_buffer[:num_tokens, src.col_start : src.col_end]
                )
            else:
                cols.append(src.logits[:num_tokens])
        if len(cols) == 1:
            return cols[0]
        dest = self.concatenated[:num_tokens]
        torch.cat(cols, dim=1, out=dest)
        return dest


def resolve_pp_site_owners(
    hook_paths: Sequence[str],
    stage_local_indices: Sequence[Sequence[int]],
) -> list[int]:
    """Verify every manifest site resolves on exactly one PP stage and return
    ``site_owners[i]`` (the owning PP rank of ``hook_paths[i]``)."""
    owners_out: list[int] = []
    for i, hook_path in enumerate(hook_paths):
        owners = [r for r, indices in enumerate(stage_local_indices) if i in indices]
        if not owners:
            raise ProbeInferenceError(
                f"cannot resolve tap {hook_path!r} on any pipeline stage"
            )
        if len(owners) > 1:
            raise ProbeInferenceError(
                f"tap {hook_path!r} resolved on multiple pipeline stages: {owners}"
            )
        owners_out.append(owners[0])
    return owners_out


@dataclass(frozen=True)
class _CpuSiteSpec:
    hook_path: str
    weight: torch.Tensor
    bias: torch.Tensor


def _load_cpu_stage_manifest(
    manifest_path: str,
) -> tuple[tuple[_CpuSiteSpec, ...], ProbeIdentity]:
    """Parse a probe manifest on CPU without allocating any CUDA tensors.

    Used by non-last PP stages (``goodfire_inference.load_probe_manifest``
    requires a CUDA device for ``ProbeSet``), moving only locally owned site
    weights to the GPU after stage ownership is resolved.
    """
    from goodfire_inference import manifest as gi_manifest
    from goodfire_inference import probe_file

    sites_map, identity = gi_manifest._parse_manifest(
        manifest_path, canonicalize_hook=canonical_probe_hook_path
    )
    sites: list[_CpuSiteSpec] = []
    for hook_path, site_entries in sites_map.items():
        servings = [
            probe_file.serving(entry.raw_checkpoint)
            if probe_file.is_probe_file(entry.raw_checkpoint)
            else entry.raw_checkpoint
            for entry in site_entries
        ]
        weight = torch.cat(
            [s["weight"].detach().to(torch.float32) for s in servings], dim=0
        ).contiguous()
        bias = torch.cat(
            [s["bias"].detach().to(torch.float32) for s in servings], dim=0
        ).contiguous()
        sites.append(
            _CpuSiteSpec(
                hook_path=hook_path,
                weight=weight,
                bias=bias,
            )
        )
    return tuple(sites), identity


def install_probe_stage(
    *,
    model: torch.nn.Module,
    manifest_path: str,
    mmp_config: str | None,
    max_forward_rows: int,
    device: torch.device | str,
    pp_rank: int = 0,
    pp_size: int = 1,
    all_gather_stage_indices: Callable[[list[int]], list[list[int]]] | None = None,
) -> tuple[ProbePack | None, ProbeRelayStage]:
    """Load the TOML probe manifest for one PP stage (TP rank 0), install taps
    owned by this stage, and return ``(pack, relay)``.

    ``pack`` is constructed only on the last PP stage; earlier stages parse the
    manifest on CPU and move only their locally owned site weights to ``device``.
    """
    import goodfire_inference

    from vllm.probes.tap import resolve_local_taps, resolve_taps

    device = torch.device(device)
    is_last_pp = pp_rank == pp_size - 1
    try:
        if is_last_pp:
            manifest = goodfire_inference.load_probe_manifest(
                manifest_path,
                device=device,
                canonicalize_hook=canonical_probe_hook_path,
            )
            site_specs: Sequence[Any] = manifest.sites
            identity = manifest.identity
            probe_set: ProbeSet | None = manifest.probe_set
        else:
            site_specs, identity = _load_cpu_stage_manifest(manifest_path)
            probe_set = None
    except ProbeInferenceError:
        raise
    except (TypeError, ValueError) as exc:
        raise ProbeInferenceError(f"{manifest_path}: {exc}") from exc

    if mmp_config is not None:
        from vllm.probes.mmp import load_mmp_config, validate_reported_probes

        validate_reported_probes(load_mmp_config(mmp_config), identity.names)

    site_widths = [spec.weight.shape[0] for spec in site_specs]
    total_width = sum(site_widths)
    if probe_set is not None and total_width != probe_set.intermediate_width:
        raise ProbeInferenceError(
            f"{manifest_path}: site projection width {total_width} != "
            f"ProbeSet intermediate_width {probe_set.intermediate_width}"
        )

    hook_paths = [spec.hook_path for spec in site_specs]
    if pp_size == 1:
        try:
            local_taps = resolve_taps(model, hook_paths)
        except AssertionError as error:
            raise ProbeInferenceError(f"cannot resolve tap: {error}") from error
        local_indices = list(range(len(site_specs)))
        site_owners = [0] * len(site_specs)
    else:
        try:
            local_taps = resolve_local_taps(model, hook_paths)
        except AssertionError as error:
            raise ProbeInferenceError(f"cannot resolve tap: {error}") from error
        local_indices = [i for i, path in enumerate(hook_paths) if path in local_taps]
        if all_gather_stage_indices is not None:
            stage_local_indices = all_gather_stage_indices(local_indices)
        else:
            from vllm.distributed.parallel_state import get_pp_group

            gathered: list[list[int]] = [None] * pp_size  # type: ignore[list-item]
            torch.distributed.all_gather_object(
                gathered, local_indices, group=get_pp_group().cpu_group
            )
            stage_local_indices = gathered
        site_owners = resolve_pp_site_owners(hook_paths, stage_local_indices)

    local_site_by_idx: dict[int, ProbeSite] = {}
    for i in local_indices:
        spec = site_specs[i]
        tap = local_taps[spec.hook_path]
        if spec.weight.shape[1] != tap.hidden_size:
            raise ProbeInferenceError(
                f"{spec.hook_path}: probe width {spec.weight.shape[1]} != tap "
                f"width {tap.hidden_size}"
            )
        site = ProbeSite(
            hook_path=spec.hook_path,
            logits=torch.zeros(
                (max_forward_rows, site_widths[i]),
                dtype=torch.float32,
                device=device,
            ),
        )
        tap.enable_projection(
            spec.weight.to(device),
            spec.bias.to(device),
            site.logits,
        )
        logger.info(
            "Installed tap probe (pp_rank=%d/%d): hook=%s site=%s logits=%s",
            pp_rank,
            pp_size,
            spec.hook_path,
            tap.site,
            list(site.logits.shape),
        )
        local_site_by_idx[i] = site

    local_sites = tuple(local_site_by_idx[i] for i in local_indices)

    # Upstream stages append their local sites in stage order (and manifest
    # order within each stage), so incoming columns arrive in this exact order.
    upstream_order = [
        i
        for r in range(pp_rank)
        for i in range(len(site_specs))
        if site_owners[i] == r
    ]
    upstream_slices: dict[int, UpstreamProbeSlice] = {}
    col = 0
    for i in upstream_order:
        w = site_widths[i]
        upstream_slices[i] = UpstreamProbeSlice(
            hook_path=site_specs[i].hook_path,
            col_start=col,
            col_end=col + w,
        )
        col += w
    upstream_width = col

    if not is_last_pp:
        local_width = sum(site_widths[i] for i in local_indices)
        outbound_width = upstream_width + local_width
        needs_outbound_buf = (
            outbound_width > 0
            and len(local_sites) > 0
            and (upstream_width > 0 or len(local_sites) > 1)
        )
        outbound_buffer = (
            torch.zeros(
                (max_forward_rows, outbound_width),
                dtype=torch.float32,
                device=device,
            )
            if needs_outbound_buf
            else None
        )
        relay = ProbeRelayStage(
            upstream_width=upstream_width,
            local_sites=local_sites,
            outbound_width=outbound_width,
            outbound_buffer=outbound_buffer,
        )
        return None, relay

    assert probe_set is not None
    sources: tuple[ProbeSite | UpstreamProbeSlice, ...] = tuple(
        local_site_by_idx[i] if i in local_site_by_idx else upstream_slices[i]
        for i in range(len(site_specs))
    )
    pack = ProbePack(
        sites=local_sites,
        identity=identity,
        concatenated=torch.zeros(
            (max_forward_rows, total_width),
            dtype=torch.float32,
            device=device,
        ),
        probe_set=probe_set,
        sources=sources,
    )
    relay = ProbeRelayStage(
        upstream_width=upstream_width,
        local_sites=local_sites,
        outbound_width=0,
        outbound_buffer=None,
    )
    return pack, relay


def install_probe_inference(
    *,
    model: torch.nn.Module,
    manifest_path: str,
    mmp_config: str | None,
    max_forward_rows: int,
    device: torch.device | str,
) -> ProbePack:
    """Load the TOML probe manifest and enable each site's tap projection (PP=1)."""
    pack, _ = install_probe_stage(
        model=model,
        manifest_path=manifest_path,
        mmp_config=mmp_config,
        max_forward_rows=max_forward_rows,
        device=device,
        pp_rank=0,
        pp_size=1,
    )
    assert pack is not None
    return pack
