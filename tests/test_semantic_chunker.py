from collections.abc import AsyncGenerator

import pytest

from src.application.ingest.semantic_chunker import SemanticChunker
from src.domain.entities import Generation, Page
from src.domain.exceptions import InvalidChunkingError, LLMUnavailableError


class FakeLLM:
    def __init__(self, *responses: str | BaseException) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []

    async def generate(self, system: str, prompt: str) -> Generation:
        self.calls += 1
        self.prompts.append(prompt)
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return Generation(response)

    def stream(
        self, system: str, prompt: str
    ) -> AsyncGenerator[str | Generation, None]:
        raise AssertionError("La división semántica no usa streaming")


def pages(*groups: tuple[str, ...]) -> tuple[Page, ...]:
    return tuple(
        Page(number=number, paragraphs=paragraphs)
        for number, paragraphs in enumerate(groups, start=1)
    )


def chunker(*responses: str | BaseException, max_chars: int = 1000) -> SemanticChunker:
    return SemanticChunker(FakeLLM(*responses), max_chars=max_chars)


async def test_group_crosses_pages_and_keeps_start_page() -> None:
    document = pages(("Pagina uno.",), ("Pagina dos.",))
    pieces = await chunker("[[1, 2]]").split(document)

    assert pieces == [(1, "Pagina uno.\n\nPagina dos.")]


async def test_cross_page_group_split_by_size_keeps_each_piece_start_page() -> None:
    document = pages(("aaaa",), ("bbbb", "cccc"), ("dddd",))
    pieces = await chunker("[[1, 4]]", max_chars=10).split(document)

    assert pieces == [(1, "aaaa\n\nbbbb"), (2, "cccc\n\ndddd")]


async def test_valid_groups_join_original_paragraphs() -> None:
    document = pages(("Uno.", "Dos."), ("Tres.",))
    pieces = await chunker("[[1, 2], [3, 3]]").split(document)

    assert pieces == [(1, "Uno.\n\nDos."), (2, "Tres.")]


async def test_retries_once_after_invalid_json_then_succeeds() -> None:
    llm = FakeLLM("no es json", "[[1, 1]]")
    pieces = await SemanticChunker(llm, max_chars=1000).split(pages(("Solo.",)))

    assert pieces == [(1, "Solo.")]
    assert llm.calls == 2


async def test_uses_the_last_valid_list_when_the_model_adds_commentary() -> None:
    llm = FakeLLM(
        "[[1, 1], [2, 2]]\n\nNota: el párrafo 2 es un anexo.\n"
        "Corrección: la respuesta final es:\n[[1, 2]]"
    )
    pieces = await SemanticChunker(llm, max_chars=1000).split(pages(("Uno.", "Dos.")))

    assert pieces == [(1, "Uno.\n\nDos.")]
    assert llm.calls == 1


async def test_commentary_without_a_valid_list_is_still_rejected() -> None:
    llm = FakeLLM("Nota: [[1, 3]] no cubre.", "Otra vez [[2, 2]] sin cubrir todo.")

    with pytest.raises(InvalidChunkingError):
        await SemanticChunker(llm, max_chars=1000).split(pages(("Uno.", "Dos.")))


async def test_raises_after_two_invalid_responses() -> None:
    llm = FakeLLM("basura", "[[1, 1], [3, 3]]")
    with pytest.raises(InvalidChunkingError):
        await SemanticChunker(llm, max_chars=1000).split(pages(("A.", "B.", "C.")))
    assert llm.calls == 2


async def test_rejects_overlapping_ranges() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("[[1, 2], [2, 3]]", "[[1, 2], [2, 3]]").split(
            pages(("A.", "B.", "C."))
        )


async def test_rejects_ranges_with_gaps() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("[[1, 1], [3, 3]]", "[[1, 1], [3, 3]]").split(
            pages(("A.", "B.", "C."))
        )


async def test_rejects_non_list_json() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("{}", "{}").split(pages(("A.",)))


async def test_rejects_malformed_range_items() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("[[1]]", "[1, 2]").split(pages(("A.", "B.")))


async def test_rejects_non_integer_bounds() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("[[1.5, 2]]", "[[true, 1]]").split(pages(("A.", "B.")))


async def test_rejects_out_of_bounds_and_incomplete_cover() -> None:
    with pytest.raises(InvalidChunkingError):
        await chunker("[[1, 5]]", "[[1, 2]]").split(pages(("A.", "B.", "C.")))


async def test_group_over_the_cap_is_split_by_paragraphs() -> None:
    document = pages(("aaaa", "bbbb", "cccc"))
    pieces = await chunker("[[1, 3]]", max_chars=10).split(document)

    assert pieces == [(1, "aaaa\n\nbbbb"), (1, "cccc")]


async def test_single_paragraph_over_the_cap_is_not_cut() -> None:
    long_text = "x" * 50
    pieces = await chunker("[[1, 1]]", max_chars=10).split(pages((long_text,)))

    assert pieces == [(1, long_text)]


async def test_single_paragraph_document() -> None:
    pieces = await chunker("```json\n[[1, 1]]\n```").split(pages(("Único.",)))

    assert pieces == [(1, "Único.")]


def test_max_chars_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SemanticChunker(FakeLLM(), max_chars=0)


async def test_empty_pages_do_not_call_the_llm() -> None:
    llm = FakeLLM()
    pieces = await SemanticChunker(llm, max_chars=1000).split(
        (Page(number=1, paragraphs=()),)
    )

    assert pieces == []
    assert llm.calls == 0


async def test_llm_outage_is_not_swallowed() -> None:
    with pytest.raises(LLMUnavailableError):
        await chunker(LLMUnavailableError()).split(pages(("A.",)))


async def test_long_documents_are_processed_in_windows_with_local_numbering() -> None:
    llm = FakeLLM("[[1, 2]]", "[[1, 1], [2, 2]]")
    long_chunker = SemanticChunker(llm, max_chars=1000, window_chars=40)
    document = pages(("aaaaaaaaaa", "bbbbbbbbbb"), ("cccccccccc", "dddddddddd"))

    pieces = await long_chunker.split(document)

    assert llm.calls == 2
    assert pieces == [
        (1, "aaaaaaaaaa\n\nbbbbbbbbbb"),
        (2, "cccccccccc"),
        (2, "dddddddddd"),
    ]
    assert "1. aaaaaaaaaa" in llm.prompts[0] and "3." not in llm.prompts[0]
    assert "1. cccccccccc" in llm.prompts[1] and "aaaaaaaaaa" not in llm.prompts[1]


async def test_groups_never_cross_a_window_boundary() -> None:
    llm = FakeLLM("[[1, 1]]", "[[1, 1]]")
    long_chunker = SemanticChunker(llm, max_chars=1000, window_chars=15)

    pieces = await long_chunker.split(pages(("aaaaaaaaaa",), ("bbbbbbbbbb",)))

    assert pieces == [(1, "aaaaaaaaaa"), (2, "bbbbbbbbbb")]


async def test_a_paragraph_larger_than_the_window_gets_its_own_call() -> None:
    llm = FakeLLM("[[1, 1]]", "[[1, 1]]", "[[1, 1]]")
    long_chunker = SemanticChunker(llm, max_chars=1000, window_chars=5)

    pieces = await long_chunker.split(pages(("uno uno uno", "dos dos dos", "tres")))

    assert llm.calls == 3
    assert [text for _, text in pieces] == ["uno uno uno", "dos dos dos", "tres"]


async def test_one_invalid_window_fails_the_whole_document() -> None:
    llm = FakeLLM("[[1, 1]]", "no es json", "tampoco")
    long_chunker = SemanticChunker(llm, max_chars=1000, window_chars=15)

    with pytest.raises(InvalidChunkingError):
        await long_chunker.split(pages(("aaaaaaaaaa",), ("bbbbbbbbbb",)))


async def test_short_documents_use_a_single_call() -> None:
    llm = FakeLLM("[[1, 3]]")

    await SemanticChunker(llm, max_chars=1000).split(pages(("a", "b", "c")))

    assert llm.calls == 1


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_window_is_rejected(value: int) -> None:
    with pytest.raises(ValueError, match="window_chars"):
        SemanticChunker(FakeLLM(), max_chars=1000, window_chars=value)
