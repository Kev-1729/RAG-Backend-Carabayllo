import logging
from collections.abc import AsyncGenerator

import anthropic
import httpx2

from src.domain.entities import Generation
from src.domain.exceptions import LLMUnavailableError

logger = logging.getLogger(__name__)


def _unavailable(error: Exception) -> LLMUnavailableError:
    """Registra la causa para distinguir en los logs sin crédito, clave o caída."""
    if isinstance(error, anthropic.APIStatusError):
        logger.warning(
            "Anthropic no disponible: %s (HTTP %s, %s)",
            type(error).__name__,
            error.status_code,
            error.type or "sin tipo",
        )
    else:
        logger.warning("Anthropic no disponible: %s", type(error).__name__)
    return LLMUnavailableError()


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, max_tokens: int = 16000) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    async def aclose(self) -> None:
        await self._client.close()

    async def stream(
        self, system: str, prompt: str
    ) -> AsyncGenerator[str | Generation, None]:
        try:
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low"},
            ) as response:
                completed = False
                async for event in response:
                    if event.type == "text" and event.text:
                        yield event.text
                    elif (
                        event.type == "content_block_start"
                        and event.content_block.type == "text"
                        and event.content_block.text
                    ):
                        yield event.content_block.text
                    elif event.type == "message_stop":
                        completed = True
                if not completed:
                    raise LLMUnavailableError()
                message = await response.get_final_message()
                if message.stop_reason not in {"end_turn", "stop_sequence"}:
                    raise LLMUnavailableError()
                generation = Generation(
                    text="".join(b.text for b in message.content if b.type == "text"),
                    model=message.model,
                    input_tokens=message.usage.input_tokens,
                    output_tokens=message.usage.output_tokens,
                )
            yield generation
        except (anthropic.APIError, httpx2.TransportError) as error:
            raise _unavailable(error) from error

    async def generate(self, system: str, prompt: str) -> Generation:
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low"},
            )
        except (anthropic.APIError, httpx2.TransportError) as error:
            raise _unavailable(error) from error

        return Generation(
            text="".join(b.text for b in response.content if b.type == "text"),
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            truncated=response.stop_reason not in {"end_turn", "stop_sequence"},
        )
