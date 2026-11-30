from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.application.ingest.checkpoints import ChunkingUsage
from src.application.ingest.semantic_chunker import SemanticChunker
from src.domain.entities import Generation, Page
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


async def test_usage_counts_retries_and_excludes_cache_hits(tmp_path: Path) -> None:
    pages = (Page(1, ("first",)),)
    llm = AsyncMock()
    llm.generate.side_effect = [
        Generation("invalid", input_tokens=10, output_tokens=3),
        Generation("[[1,1]]", input_tokens=11, output_tokens=4),
    ]
    chunker = SemanticChunker(llm, 100, checkpoints=FileWindowCheckpoints(tmp_path))
    first, second = ChunkingUsage(), ChunkingUsage()
    await chunker.split(pages, usage=first)
    await chunker.split(pages, usage=second)
    assert first == ChunkingUsage(21, 7)
    assert second == ChunkingUsage()
