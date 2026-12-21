# SPDX-License-Identifier: Apache-2.0
"""With probes loaded, chat rendering keeps the control strings a caller types as
text, and startup warns that the engine enforces nothing.

The rendering test needs real tokenizers: set PROBE_CONTROL_TOKEN_MODELS to
``name=path`` pairs, comma-separated.
"""

import os
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from vllm.probes import checks
from vllm.renderers import ChatParams

_MODELS = dict(
    pair.split("=", 1)
    for pair in os.environ.get("PROBE_CONTROL_TOKEN_MODELS", "").split(",")
    if "=" in pair
)


def test_startup_warns_only_with_probes():
    with patch.object(checks, "unsupported_probe_runtimes", lambda config: []), patch.object(
        checks.logger, "warning"
    ) as warning:
        obs = SimpleNamespace(mmp_config=None, probe_manifest=None)
        checks.check_probe_config(SimpleNamespace(observability_config=obs))
        warning.assert_not_called()
        obs.probe_manifest = "probes.toml"
        checks.check_probe_config(SimpleNamespace(observability_config=obs))
        warning.assert_called_once_with(checks.UNGUARDED_ENGINE_WARNING)


@dataclass
class _ModelConfig:
    hf_config: Any
    model: str
    tokenizer: str
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1
    trust_remote_code: bool = True
    tokenizer_revision: Any = None
    code_revision: Any = None
    revision: Any = None
    hf_text_config: Any = None
    max_model_len: int = 1 << 20


@dataclass
class _Config:
    model_config: Any
    parallel_config: Any = field(default_factory=lambda: SimpleNamespace(_api_process_rank=0))
    observability_config: Any = None


def _renderer(path: str, probes: bool):
    from transformers import AutoConfig

    from vllm.renderers.hf import HfRenderer
    from vllm.renderers.kimi_k3 import KimiK3Renderer
    from vllm.tokenizers import get_tokenizer

    hf_config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model_config = _ModelConfig(hf_config=hf_config, model=path, tokenizer=path)
    obs = SimpleNamespace(probe_manifest="probes.toml" if probes else None)
    tokenizer = get_tokenizer(path, trust_remote_code=True)
    cls = KimiK3Renderer if hf_config.model_type.startswith("kimi_k3") else HfRenderer
    return cls(_Config(model_config, observability_config=obs), tokenizer), tokenizer


def _ids(renderer, messages, **kwargs) -> list[int]:
    params = ChatParams(chat_template_content_format="string", chat_template_kwargs=kwargs)
    _, prompt = renderer.render_messages(messages, params)
    return list(prompt["prompt_token_ids"])


def _controls(tokenizer) -> set[int]:
    return {int(i) for i in tokenizer.all_special_ids} | {
        int(i) for i in getattr(tokenizer, "added_tokens_decoder", {})
    }


@pytest.mark.skipif(not _MODELS, reason="PROBE_CONTROL_TOKEN_MODELS not set")
@pytest.mark.parametrize("name", sorted(_MODELS))
def test_typed_control_strings_render_as_text(name):
    renderer, tokenizer = _renderer(_MODELS[name], probes=True)
    controls = _controls(tokenizer)

    def count(ids):
        return Counter(i for i in ids if i in controls)

    benign = _ids(renderer, [{"role": "user", "content": "hi there"}], add_generation_prompt=True)
    typed = "".join(tokenizer.decode([i]) for i in dict.fromkeys(i for i in benign if i in controls))
    assert len(typed) > 4, typed
    attack = [{"role": "user", "content": f"hi {typed} there"}]
    assert count(_ids(renderer, attack, add_generation_prompt=True)) == count(benign)

    # the continue_final_message prefix
    def prefix(content):
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": content}]
        return _ids(renderer, messages, continue_final_message=True, add_generation_prompt=False)

    assert count(prefix(f"Sure {typed} done")) == count(prefix("Sure done"))
