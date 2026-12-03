# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests for MMP in OpenAIServingChat and GET /monitors:
endpoint capabilities, streaming/non-streaming monitoring, return_probe_scores,
unscored_tail splitting, early abort, and request validation."""

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("goodfire_inference.mmp")

from vllm.config.multimodal import MultiModalConfig  # noqa: E402
from vllm.entrypoints.openai.chat_completion.api_router import (  # noqa: E402
    router as chat_router,
)
from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.chat_completion.serving import (  # noqa: E402
    OpenAIServingChat,
)
from vllm.entrypoints.openai.models.protocol import BaseModelPath  # noqa: E402
from vllm.entrypoints.openai.models.serving import OpenAIServingModels  # noqa: E402
from vllm.entrypoints.serve.engine.protocol import ErrorResponse  # noqa: E402
from vllm.outputs import CompletionOutput, RequestOutput  # noqa: E402
from vllm.v1.engine.async_llm import AsyncLLM  # noqa: E402

MODEL = "mock-model"
MMP_TOML = """\
[mmp]
version = 1

[mmp.probes.harm]
monitor_id = "mon_harm"
version = 3

[mmp.monitors.harm]
return_when = "on_request"
event_threshold = 1.5

[mmp.monitors.harm.config]
probe = "harm"
"""
PROBES_WIRE = [{"name": "harm", "monitor_id": "mon_harm", "version": 3}]
VOCAB = {10: "hello", 11: " world", 12: "!"}


class _FakeTokenizer:
    all_special_tokens: list[str] = []

    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        return "".join(VOCAB[i] for i in token_ids)


@dataclass
class _MockModelConfig:
    task: str = "generate"
    runner_type: str = "generate"
    model: str = MODEL
    served_model_name: str = MODEL
    tokenizer: str = MODEL
    max_model_len: int = 128
    hf_config: Any = field(default_factory=lambda: SimpleNamespace(model_type="any"))
    hf_text_config: Any = field(
        default_factory=lambda: SimpleNamespace(model_type="any")
    )
    multimodal_config: MultiModalConfig = field(default_factory=MultiModalConfig)
    logits_processors: list[str] | None = None
    diff_sampling_param: dict | None = None
    allowed_local_media_path: str = ""
    allowed_media_domains: list[str] | None = None
    encoder_config: Any = None
    generation_config: str = "auto"
    media_io_kwargs: dict = field(default_factory=dict)
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False

    def get_diff_sampling_param(self):
        return self.diff_sampling_param or {}


def _build_serving_chat(tmp_path, *, with_mmp: bool = True):
    mmp_path: str | None = None
    if with_mmp:
        cfg_file = tmp_path / "mmp.toml"
        cfg_file.write_text(MMP_TOML, encoding="utf-8")
        mmp_path = str(cfg_file)

    engine = MagicMock(spec=AsyncLLM)
    engine.errored = False
    engine.check_admission = MagicMock()
    engine.model_config = _MockModelConfig()
    engine.renderer = SimpleNamespace(tokenizer=_FakeTokenizer())
    engine.input_processor = MagicMock()
    engine.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(mmp_config=mmp_path),
        kv_transfer_config=None,
    )
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=[BaseModelPath(name=MODEL, model_path=MODEL)],
    )
    online_renderer = SimpleNamespace(
        reasoning_effort_map=None,
        render_chat=AsyncMock(
            return_value=(
                [{"role": "user", "content": "hi"}],
                [{"prompt_token_ids": [1, 2]}],
            )
        ),
    )
    serving = OpenAIServingChat(
        engine,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    return serving, engine


def _col(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).reshape(-1, 1)


def _req_out(
    text: str,
    token_ids: list[int],
    *,
    finish_reason: str | None = None,
    probe_scores: np.ndarray | None = None,
    prompt_probe_scores: np.ndarray | None = None,
) -> RequestOutput:
    return RequestOutput(
        request_id="req-1",
        prompt="hi",
        prompt_token_ids=[1, 2],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
                probe_scores=probe_scores,
            )
        ],
        finished=finish_reason is not None,
        prompt_probe_scores=prompt_probe_scores,
    )


async def _collect_sse(stream) -> list[dict]:
    chunks = []
    async for line in stream:
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :].strip()
        if payload == "[DONE]":
            break
        chunks.append(json.loads(payload))
    return chunks


def test_get_monitors_endpoint(tmp_path):
    app = FastAPI()
    app.include_router(chat_router)
    client = TestClient(app)

    plain, _ = _build_serving_chat(tmp_path, with_mmp=False)
    app.state.openai_serving_chat = plain
    resp = client.get("/monitors")
    assert resp.status_code == 200
    assert resp.json() == {"version": 1, "monitors": []}

    monitored, _ = _build_serving_chat(tmp_path, with_mmp=True)
    app.state.openai_serving_chat = monitored
    resp = client.get("/monitors")
    assert resp.status_code == 200
    assert resp.json() == {"version": 1, "monitors": ["harm"]}


@pytest.mark.parametrize("return_probe_scores", [False, True])
def test_non_stream_monitoring_and_return_probe_scores(
    tmp_path, return_probe_scores: bool
):
    async def _run():
        serving, engine = _build_serving_chat(tmp_path)
        prompt_rows, out_rows = [-2.0, -0.5], [2.5, -1.0]
        seen_params = []

        async def _generate(_inp, sampling_params, *_a, **_kw):
            seen_params.append(sampling_params)
            yield _req_out(
                "hello world!",
                [10, 11, 12],
                finish_reason="stop",
                probe_scores=_col(out_rows),
                prompt_probe_scores=_col(prompt_rows)
                if return_probe_scores
                else None,
            )

        engine.generate = MagicMock(side_effect=_generate)
        req = ChatCompletionRequest(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            requested_monitors=["harm"],
            return_probe_scores=return_probe_scores,
        )
        resp = await serving.create_chat_completion(req)
        assert isinstance(resp, ChatCompletionResponse)
        assert seen_params[0].return_probe_scores is True
        assert seen_params[0].return_prompt_probe_scores is return_probe_scores

        mon = resp.choices[0].message.monitoring
        assert mon is not None
        assert mon["probes"] == PROBES_WIRE
        assert mon["prompt_token_count"] == 2
        assert mon["events"]["harm"] == pytest.approx(2.5)
        want_first = 0 if return_probe_scores else 2
        want_vals = (prompt_rows + out_rows) if return_probe_scores else out_rows
        assert mon["scores"] == {
            "harm": {"first_position": want_first, "values": want_vals}
        }

        # Unmonitored request leaves monitoring omitted and does not request probe rows.
        plain_req = ChatCompletionRequest(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
        )
        plain_resp = await serving.create_chat_completion(plain_req)
        assert isinstance(plain_resp, ChatCompletionResponse)
        assert plain_resp.choices[0].message.monitoring is None
        assert seen_params[1].return_probe_scores is False

    asyncio.run(_run())


def test_stream_monitoring_unscored_tail_and_return_probe_scores(tmp_path):
    async def _run():
        serving, engine = _build_serving_chat(tmp_path)
        prompt_rows, out_rows = [-2.0, -0.5], [2.5, -1.0]

        async def _generate(*_a, **_kw):
            # Step 1: 2 output tokens [10, 11], only token 10 scored; token 11 is tail.
            yield _req_out(
                "hello world",
                [10, 11],
                finish_reason=None,
                probe_scores=_col(out_rows[:1]),
                prompt_probe_scores=_col(prompt_rows),
            )
            # Step 2: finish token [12], carrying token 11's score.
            yield _req_out(
                "!",
                [12],
                finish_reason="stop",
                probe_scores=_col(out_rows[1:]),
                prompt_probe_scores=None,
            )

        engine.generate = MagicMock(side_effect=_generate)
        req = ChatCompletionRequest(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            requested_monitors=["harm"],
            return_probe_scores=True,
            return_token_ids=True,
        )
        stream = await serving.create_chat_completion(req)
        chunks = await _collect_sse(stream)

        # Role chunk carries prompt monitoring + scores from position 0.
        role_mon = chunks[0]["choices"][0]["delta"]["monitoring"]
        assert role_mon["probes"] == PROBES_WIRE
        assert role_mon["prompt_token_count"] == 2
        assert role_mon["scores"] == {
            "harm": {"first_position": 0, "values": prompt_rows}
        }

        # Step 1 splits "hello world" into scored "hello" and unscored tail " world".
        c_scored, c_tail, c_last, c_finish = (c["choices"][0] for c in chunks[1:])
        assert c_scored["delta"]["content"] == "hello"
        assert c_scored["token_ids"] == [10]
        assert c_scored["delta"]["monitoring"]["events"]["harm"] == pytest.approx(2.5)
        assert c_scored["delta"]["monitoring"]["scores"] == {
            "harm": {"first_position": 2, "values": out_rows[:1]}
        }

        assert c_tail["delta"]["content"] == " world"
        assert c_tail["token_ids"] == [11]
        assert c_tail["delta"]["monitoring"] == {}

        assert c_last["delta"]["content"] == "!"
        assert c_last["token_ids"] == [12]
        assert c_last["delta"]["monitoring"]["scores"] == {
            "harm": {"first_position": 3, "values": out_rows[1:]}
        }

        assert c_finish["finish_reason"] == "stop"
        assert c_finish["delta"]["monitoring"] == {}

    asyncio.run(_run())


@pytest.mark.parametrize("stream", [False, True])
def test_early_abort_returns_metadata_without_scores(tmp_path, stream: bool):
    async def _run():
        serving, engine = _build_serving_chat(tmp_path)

        async def _generate(*_a, **_kw):
            yield _req_out(
                "",
                [],
                finish_reason="abort",
                probe_scores=None,
                prompt_probe_scores=None,
            )

        engine.generate = MagicMock(side_effect=_generate)
        req = ChatCompletionRequest(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            requested_monitors=["harm"],
            return_probe_scores=True,
        )
        resp = await serving.create_chat_completion(req)
        want = {"probes": PROBES_WIRE, "prompt_token_count": 2}
        if not stream:
            assert isinstance(resp, ChatCompletionResponse)
            assert resp.choices[0].message.monitoring == want
        else:
            chunks = await _collect_sse(resp)
            assert chunks[0]["choices"][0]["delta"]["monitoring"] == want
            assert chunks[-1]["choices"][0]["finish_reason"] == "abort"
            assert chunks[-1]["choices"][0]["delta"]["monitoring"] == {}

    asyncio.run(_run())


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"requested_monitors": ["harm"], "n": 2}, "n = 1"),
        ({"requested_monitors": ["harm"], "use_beam_search": True}, "beam search"),
        ({"requested_monitors": ["unknown"]}, "unknown"),
    ],
)
def test_rejects_invalid_monitored_requests(tmp_path, kwargs, needle):
    async def _run():
        serving, engine = _build_serving_chat(tmp_path)
        engine.generate = MagicMock()
        req = ChatCompletionRequest(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            **kwargs,
        )
        resp = await serving.create_chat_completion(req)
        assert isinstance(resp, ErrorResponse)
        assert resp.error.code == 400
        assert needle in resp.error.message
        engine.generate.assert_not_called()

    asyncio.run(_run())


@pytest.mark.parametrize("stream", [False, True])
def test_array_scores_and_reduced_prompt_serving(tmp_path, stream: bool):
    async def _run():
        serving, engine = _build_serving_chat(tmp_path)
        mmp = pytest.importorskip("goodfire_inference.mmp")
        cfg = mmp.parse_mmp_config({
            "mmp": {
                "version": 1,
                "probes": {"harm": {"monitor_id": "mon_harm", "version": 3}},
                "monitors": {
                    "harm": {"return_when": "on_request", "event_threshold": 1.5,
                             "config": {"probe": "harm", "on": "both"}},
                },
            }
        })
        serving.mmp_config, serving.mmp_monitors, serving.mmp_probes = cfg, cfg.monitors, cfg.probes
        seen_params = []

        async def _generate(_inp, sampling_params, *_a, **_kw):
            seen_params.append(sampling_params)
            if not stream:
                yield _req_out("hello!", [10, 12], finish_reason="stop",
                               probe_scores=_col([0.5]), prompt_probe_scores=_col([2.25]))
            else:
                yield _req_out("hello", [10], finish_reason=None, probe_scores=None, prompt_probe_scores=_col([2.25]))
                yield _req_out("!", [12], finish_reason="stop", probe_scores=_col([0.5]), prompt_probe_scores=None)

        engine.generate = MagicMock(side_effect=_generate)
        req = ChatCompletionRequest(
            model=MODEL, messages=[{"role": "user", "content": "hi"}],
            stream=stream, requested_monitors=["harm"], return_probe_scores=False,
        )
        resp = await serving.create_chat_completion(req)
        if not stream:
            assert isinstance(resp, ChatCompletionResponse)
            mon = resp.choices[0].message.monitoring
            assert mon is not None and mon["events"]["harm"] == pytest.approx(2.25)
            assert mon["scores"] == {"harm": {"first_position": 2, "values": [pytest.approx(0.5)]}}
        else:
            chunks = await _collect_sse(resp)
            assert chunks[0]["choices"][0]["delta"]["monitoring"]["events"]["harm"] == pytest.approx(2.25)
            assert chunks[2]["choices"][0]["delta"]["monitoring"]["scores"] == {
                "harm": {"first_position": 2, "values": [pytest.approx(0.5)]}
            }
        assert seen_params[0].reduce_prompt_probe_scores is True

    asyncio.run(_run())
