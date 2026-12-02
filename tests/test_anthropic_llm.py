from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import anthropic
import httpx2
import pytest

from src.domain.entities import Generation
from src.domain.exceptions import LLMUnavailableError
from src.infrastructure.llm import anthropic_llm


async def test_adapter_returns_actual_model_and_provider_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        model="actual-model-version",
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=321, output_tokens=45),
        content=[
            SimpleNamespace(type="thinking"),
            SimpleNamespace(type="text", text="Uno"),
            SimpleNamespace(type="text", text=" dos"),
        ],
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(
        anthropic_llm.anthropic, "AsyncAnthropic", Mock(return_value=client)
    )
    llm = anthropic_llm.AnthropicLLM("test-key", "configured-alias")
    result = await llm.generate("system", "question")
    assert result == Generation("Uno dos", "actual-model-version", 321, 45)
    assert create.await_args is not None
    assert create.await_args.kwargs["model"] == "configured-alias"
    assert create.await_args.kwargs["max_tokens"] == 16000


async def test_configured_output_cap_is_sent_to_the_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Uno")],
        model="actual-model-version",
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(
        anthropic_llm.anthropic, "AsyncAnthropic", Mock(return_value=client)
    )
    llm = anthropic_llm.AnthropicLLM("test-key", "model", max_tokens=1500)

    await llm.generate("system", "question")

    assert create.await_args is not None
    assert create.await_args.kwargs["max_tokens"] == 1500


@pytest.mark.parametrize(
    ("stop_reason", "truncated"),
    [("end_turn", False), ("stop_sequence", False), ("max_tokens", True)],
)
async def test_generation_is_marked_truncated_when_the_provider_cut_it(
    monkeypatch: pytest.MonkeyPatch, stop_reason: str, truncated: bool
) -> None:
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Uno")],
        model="actual-model-version",
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(
        anthropic_llm.anthropic, "AsyncAnthropic", Mock(return_value=client)
    )
    llm = anthropic_llm.AnthropicLLM("test-key", "model")

    result = await llm.generate("system", "question")

    assert result.truncated is truncated


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_output_cap_is_rejected(value: int) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        anthropic_llm.AnthropicLLM("test-key", "model", max_tokens=value)


def _status_error(status: int, body: object) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    return anthropic.APIStatusError("private detail", response=response, body=body)


@pytest.mark.parametrize(
    ("body", "logged"),
    [
        (
            {"type": "error", "error": {"type": "billing_error"}},
            "APIStatusError (HTTP 400, billing_error)",
        ),
        (None, "APIStatusError (HTTP 400, sin tipo)"),
        ("texto", "APIStatusError (HTTP 400, sin tipo)"),
    ],
)
async def test_status_errors_log_status_and_provider_type(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    body: object,
    logged: str,
) -> None:
    error = _status_error(400, body)
    create = AsyncMock(side_effect=error)
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(
        anthropic_llm.anthropic, "AsyncAnthropic", Mock(return_value=client)
    )
    llm = anthropic_llm.AnthropicLLM("test-key", "model")

    with caplog.at_level("WARNING"), pytest.raises(LLMUnavailableError) as raised:
        await llm.generate("system", "pregunta privada")

    assert raised.value.__cause__ is error
    assert logged in caplog.text
    assert "private detail" not in caplog.text
    assert "pregunta privada" not in caplog.text


async def test_network_errors_log_their_type(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    create = AsyncMock(side_effect=httpx2.ConnectError("private detail"))
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(
        anthropic_llm.anthropic, "AsyncAnthropic", Mock(return_value=client)
    )
    llm = anthropic_llm.AnthropicLLM("test-key", "model")

    with caplog.at_level("WARNING"), pytest.raises(LLMUnavailableError):
        await llm.generate("system", "question")

    assert "Anthropic no disponible: ConnectError" in caplog.text
    assert "private detail" not in caplog.text
