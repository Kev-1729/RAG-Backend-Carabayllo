from pathlib import Path

import pytest

from src.application.ingest.semantic_chunker import SemanticChunker
from src.domain.entities import Page
from src.domain.exceptions import LLMUnavailableError
from src.infrastructure.checkpoints import FileWindowCheckpoints
from tests.test_semantic_chunker import FakeLLM


async def test_resume_only_repeats_missing_or_invalid_windows(tmp_path: Path) -> None:
    pages = (Page(1, ("first", "second")),)
    store = FileWindowCheckpoints(tmp_path)
    llm = FakeLLM("[[1,1]]", LLMUnavailableError(), "[[1,1]]", "[[1,1]]")
    chunker = SemanticChunker(llm, 100, 14, checkpoints=store)
    with pytest.raises(LLMUnavailableError):
        await chunker.split(pages, document_sha256="document")
    first = next(tmp_path.glob("*.json"))
    assert await chunker.split(pages, document_sha256="document") == [
        (1, "first"),
        (1, "second"),
    ]
    assert llm.calls == 3
    first.write_text("[[2,2]]", encoding="utf-8")
    assert len(await chunker.split(pages, document_sha256="document")) == 2
    assert llm.calls == 4
