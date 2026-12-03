# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 drafts with MLA attention (Kimi-K3.1-Dflash2-Preview): config routing,
checkpoint names and the AttnRes aux stream switch."""

from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig

from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.qwen3_dflash2_mla import (
    DFlash2MLAForCausalLM,
    DFlash2MLAModel,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.kimi_k3.nvidia.model import aux_attn_res_stream_enabled

pytestmark = pytest.mark.cpu_test


def _draft_config(**dflash_config) -> PretrainedConfig:
    return PretrainedConfig(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        dflash_config={"block_size": 5, **dflash_config},
    )


def test_mla_dflash2_routes_to_the_mla_model():
    config = SpeculativeConfig.hf_config_override(
        _draft_config(attention_mode="mla", aux_hidden_stream="attn_res")
    )
    assert config.architectures == ["DFlash2MLADraftModel"]
    assert ModelRegistry._try_load_model_cls("DFlash2MLADraftModel") is (
        DFlash2MLAForCausalLM
    )
    gqa = SpeculativeConfig.hf_config_override(_draft_config())
    assert gqa.architectures == ["DFlash2DraftModel"]


@pytest.mark.parametrize(
    ("checkpoint_name", "runtime_name", "shard_id"),
    [
        (
            "layers.0.self_attn.q_a_proj.weight",
            "layers.0.self_attn.fused_qkv_a_proj.weight",
            0,
        ),
        (
            "layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "layers.0.self_attn.fused_qkv_a_proj.weight",
            1,
        ),
        ("layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate_up_proj.weight", 0),
        ("layers.0.mlp.up_proj.weight", "layers.0.mlp.gate_up_proj.weight", 1),
        (
            "layers.0.self_attn.kv_b_proj.weight",
            "layers.0.self_attn.kv_b_proj.weight",
            None,
        ),
        (
            "layers.0.attention_conv.base_kernel",
            "layers.0.attention_conv.base_kernel",
            None,
        ),
    ],
)
def test_mla_checkpoint_names(checkpoint_name, runtime_name, shard_id):
    assert DFlash2MLAModel.hf_to_vllm_mapper._map_name_with_shard(
        checkpoint_name
    ) == (runtime_name, shard_id)


@pytest.mark.parametrize(
    ("stream", "env", "want"),
    [("attn_res", False, True), (None, False, False), (None, True, True)],
)
def test_attn_res_stream_follows_the_draft(monkeypatch, stream, env, want):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", env)
    dflash_config = {"aux_hidden_stream": stream} if stream else {}
    draft = SimpleNamespace(hf_config=SimpleNamespace(dflash_config=dflash_config))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=draft)
    )
    assert aux_attn_res_stream_enabled(config) is want
    assert aux_attn_res_stream_enabled(SimpleNamespace(speculative_config=None)) is env
