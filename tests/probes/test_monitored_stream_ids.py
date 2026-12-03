# SPDX-License-Identifier: Apache-2.0
"""Monitored chat stream: return_token_ids sends every token id, as the
unmonitored stream does, even for a token whose text the processor still holds."""

from types import SimpleNamespace

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.generate.base.protocol import DeltaMessage


def _chunks(*, return_token_ids, hide_metadata=False, text="", monitoring=None):
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        return_token_ids=return_token_ids,
    )
    # A held token (e.g. half of a UTF-8 character): no text, no delta yet.
    processor = SimpleNamespace(
        step=lambda t, ids, finish, prompt: (
            DeltaMessage(content=t) if t else None,
            finish,
        ),
        hide_metadata=hide_metadata,
        num_output_tokens=1,
    )
    output = SimpleNamespace(
        index=0, token_ids=[7], text=text, finish_reason=None, logprobs=None,
        stop_reason=None,
    )
    return OpenAIServingChat._monitored_output_chunks(
        None,
        request=request,
        res=SimpleNamespace(prompt_token_ids=[1], kv_transfer_params=None),
        output=output,
        processor=processor,
        monitoring=monitoring or {},
        tokenizer=None,
        request_id="r",
        created_time=0,
        model_name="m",
        num_prompt_tokens=1,
        include_continuous_usage=False,
    )


def test_held_token_keeps_its_id_with_return_token_ids():
    (chunk,) = _chunks(return_token_ids=True)
    choice = chunk.chunk.choices[0]
    assert choice.token_ids == [7]
    assert not choice.delta.content and chunk.monitoring == {}


def test_held_token_without_ids_sends_nothing():
    assert _chunks(return_token_ids=False) == []
    # reasoning hidden from the client (include_reasoning=false): no ids either
    assert _chunks(return_token_ids=True, hide_metadata=True) == []


def test_text_token_is_sent_either_way():
    for ids in (False, True):
        (chunk,) = _chunks(return_token_ids=ids, text="a")
        assert chunk.chunk.choices[0].delta.content == "a"
        assert chunk.chunk.choices[0].token_ids == ([7] if ids else None)


def test_hidden_metadata_sends_no_ids():
    """include_reasoning=false hides metadata: the text goes out, its ids do not."""
    (chunk,) = _chunks(return_token_ids=True, hide_metadata=True, text="a")
    assert chunk.chunk.choices[0].delta.content == "a"
    assert chunk.chunk.choices[0].token_ids is None
