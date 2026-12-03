# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 drafts with MLA attention (``dflash_config.attention_mode = "mla"``),
such as RadixArk's Kimi-K3.1-Dflash2-Preview.

Each draft layer is the DFlash2 Qwen3 layer (grouped convolutions around
attention and the MLP) with DeepSeek-V2 multi-head latent attention in place of
GQA. Context K/V is the latent ``[kv_a_layernorm(c), rope(k_pe)]`` of the
normalized target features, as in sglang's ``DFlashMLAAttention``.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from .deepseek_v2 import DeepseekV2MLAAttention
from .qwen3 import Qwen3MLP
from .qwen3_dflash import _resolve_layer_attention
from .qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
    DFlashGroupedConv,
)
from .utils import WeightsMapper, maybe_prefix

ATTN_RES_STREAM = "attn_res"


def dflash_attention_mode(hf_config) -> str | None:
    return (getattr(hf_config, "dflash_config", None) or {}).get("attention_mode")


def dflash_aux_hidden_stream(hf_config) -> str | None:
    """Which target stream the draft's features come from; "attn_res" is the
    AttnRes mixture the next layer reads (Kimi-K3)."""
    return (getattr(hf_config, "dflash_config", None) or {}).get("aux_hidden_stream")


class DFlash2MLADecoderLayer(DFlash2Qwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # Skips DFlashQwen3DecoderLayer.__init__, which would build a GQA layer.
        nn.Module.__init__(self)
        if quant_config is not None:
            raise ValueError("DFlash2 MLA drafts need unquantized draft weights.")
        self.hidden_size = config.hidden_size
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)
        self.causal = causal
        self.self_attn = DeepseekV2MLAAttention(
            vllm_config=vllm_config,
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=getattr(config, "q_lora_rank", None),
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=cache_config,
            quant_config=None,
            prefix=f"{prefix}.self_attn",
            non_causal_multi_token_decode=not causal,
            sliding_window=sliding_window,
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=None,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            block_size=speculator_config.num_query_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=None,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, None)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


class DFlash2MLAModel(DFlash2Qwen3Model):
    decoder_layer_cls = DFlash2MLADecoderLayer

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_a_proj": (".fused_qkv_a_proj", 0),
            ".kv_a_proj_with_mqa": (".fused_qkv_a_proj", 1),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    def _build_fused_kv_buffers(self) -> None:
        """MLA context metadata; replaces the GQA fused K/V buffers."""
        attns = [layer.self_attn for layer in self.layers]
        a0 = attns[0]
        for a in attns:
            assert (
                a.q_lora_rank == a0.q_lora_rank
                and a.kv_lora_rank == a0.kv_lora_rank
                and a.qk_rope_head_dim == a0.qk_rope_head_dim
            ), "DFlash2 MLA layers must share their latent geometry"
        self._hidden_norm_weight = self.hidden_norm.weight.data
        self._rms_norm_eps = self.hidden_norm.variance_epsilon

    def context_kv_modules(self) -> list[nn.Module]:
        """Modules the latent context K/V path reads (see the GQA parent)."""
        modules: list[nn.Module] = [self.hidden_norm]
        if self.use_aux_hidden_state:
            modules.append(self.fc)
        for layer in self.layers:
            attn = layer.self_attn
            proj = (
                attn.kv_a_proj_with_mqa
                if attn.q_lora_rank is None
                else attn.fused_qkv_a_proj
            )
            modules += [proj, attn.kv_a_layernorm, attn.mla_attn.mla_attn]
        return modules

    def _context_kv_weight(self, attn: DeepseekV2MLAAttention) -> torch.Tensor:
        if attn.q_lora_rank is None:
            return attn.kv_a_proj_with_mqa.weight
        return attn.fused_qkv_a_proj.weight[attn.q_lora_rank :]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Write each layer's latent K/V for the context tokens: the normalized
        target features bypass the layer's input norm, as in sglang."""
        normed = self.hidden_norm(context_states)
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            latent = F.linear(normed, self._context_kv_weight(attn))
            kv_c_normed = attn.kv_a_layernorm(latent[:, : attn.kv_lora_rank])
            k_pe = latent[:, None, attn.kv_lora_rank :]
            _, k_pe = attn.rotary_emb(context_positions, torch.empty_like(k_pe), k_pe)
            slot_mapping = (
                context_slot_mapping[i]
                if isinstance(context_slot_mapping, (list, tuple))
                else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            mla = attn.mla_attn.mla_attn
            mla.impl.do_kv_cache_update(
                kv_c_normed,
                k_pe,
                mla.kv_cache,
                slot_mapping,
                mla.kv_cache_dtype,
                mla._k_scale,
            )


class DFlash2MLAForCausalLM(DFlash2Qwen3ForCausalLM):
    speculator_config_class = DFlash2SpeculatorConfig

    model_cls = DFlash2MLAModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if dflash_aux_hidden_stream(self.config) == ATTN_RES_STREAM:
            target = vllm_config.model_config.hf_text_config
            if getattr(target, "attn_res_block_size", None) is None:
                raise ValueError(
                    "This DFlash2 draft reads the target's AttnRes stream "
                    '(dflash_config.aux_hidden_stream = "attn_res"), but the '
                    "target has no AttnRes blocks."
                )

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.self_attn.mla_attn.mla_attn.layer_name for layer in self.model.layers
        ]

    def get_draft_attn_causal(self) -> list[bool]:
        return [layer.causal for layer in self.model.layers]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        super().load_weights(weights)


EntryClass = DFlash2MLAForCausalLM
