# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 probe taps and the KV group that keys stored probe rows (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.probes.loader import canonical_probe_hook_path
from vllm.probes.tap import mixer_input_tap, resolve_taps
from vllm.probes.worker import full_attention_group


class _KimiLike(torch.nn.Module):
    """The module paths of KimiK3ForConditionalGeneration's decoder layers."""

    def __init__(self, num_layers: int = 50, hidden: int = 16):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for i in range(num_layers):
            layer = torch.nn.Module()
            layer.mixer_input_tap = mixer_input_tap(
                prefix=f"language_model.model.layers.{i}.self_attn", hidden_size=hidden
            )
            self.layers.append(layer)


def test_sglang_hook_spelling_resolves_to_the_kimi_attention_input():
    hook = canonical_probe_hook_path("model.model.layers.48.self_attn@input")
    assert hook == "model.layers.48.self_attn@input"
    tap = resolve_taps(_KimiLike(), [hook])[hook]
    assert tap.site == "language_model.model.layers.48.self_attn@input"


def _group(block_size, manager=None, slots=True, name="layer.0", host=False):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    return SimpleNamespace(
        manager_cls=manager or FullAttentionManager,
        uses_slot_mapping=slots,
        host_resident=host,
        block_size=block_size,
        layer_names=[name],
    )


def test_rows_key_the_first_slot_mapped_full_attention_group():
    from vllm.v1.core.single_type_kv_cache_manager import (
        RSWAManager,
        SlidingWindowManager,
    )

    groups = [
        _group(1152, slots=False, name="indexer"),  # Kimi's self-addressed cache
        _group(64, manager=SlidingWindowManager, name="swa"),
        _group(64, manager=RSWAManager, name="rswa"),
        _group(64, host=True, name="host"),
        _group(64, name="draft"),
        _group(768, name="mla"),
    ]
    cfg = SimpleNamespace(kv_cache_groups=groups)
    assert full_attention_group(cfg, draft_layer_names=["draft"]) == (5, 768)
    with pytest.raises(ValueError, match="full-attention KV cache group"):
        full_attention_group(SimpleNamespace(kv_cache_groups=groups[:4]))
