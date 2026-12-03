from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal

from src.application.ingest.embedding_chunker import EmbeddingChunker
from src.application.ingest.ingest_documents import IngestDocuments, ParagraphChunker
from src.application.ingest.semantic_chunker import SemanticChunker
from src.config import get_settings
from src.infrastructure.checkpoints import FileWindowCheckpoints
from src.infrastructure.db.database import create_engine, create_session_factory
from src.infrastructure.db.document_repository import SqlAlchemyDocumentRepository
from src.infrastructure.db.models import EMBEDDING_DIMENSION
from src.infrastructure.embeddings.voyage_embedder import VoyageEmbedder
from src.infrastructure.llm.anthropic_llm import AnthropicLLM
from src.infrastructure.pdf.pypdf_loader import PypdfLoader

ChunkerName = Literal["claude", "embeddings"]
CHUNKERS: tuple[ChunkerName, ...] = ("claude", "embeddings")


@asynccontextmanager
async def ingest_documents(
    checkpoint_dir: Path | None = None,
    chunker: ChunkerName = "claude",
) -> AsyncIterator[IngestDocuments]:
    if chunker not in CHUNKERS:
        raise ValueError(f"unknown chunker: {chunker}")
    if chunker == "embeddings" and checkpoint_dir is not None:
        raise ValueError("checkpoints only apply to the claude chunker")
    loaded = get_settings()
    async with AsyncExitStack() as stack:
        engine = create_engine(loaded.database_url.get_secret_value())
        stack.push_async_callback(engine.dispose)
        embedder = VoyageEmbedder(
            api_key=loaded.voyage_api_key.get_secret_value(),
            model=loaded.embedding_model,
            dimension=EMBEDDING_DIMENSION,
        )
        splitter: ParagraphChunker
        if chunker == "embeddings":
            # Sin LLM: el mismo cliente de Voyage agrupa párrafos y genera los vectores.
            splitter = EmbeddingChunker(embedder, max_chars=loaded.chunk_size)
        else:
            llm = AnthropicLLM(
                api_key=loaded.anthropic_api_key.get_secret_value(),
                model=loaded.llm_model,
            )
            stack.push_async_callback(llm.aclose)
            splitter = SemanticChunker(
                llm,
                max_chars=loaded.chunk_size,
                model=loaded.llm_model,
                checkpoints=FileWindowCheckpoints(checkpoint_dir)
                if checkpoint_dir is not None
                else None,
            )
        yield IngestDocuments(
            loader=PypdfLoader(),
            embedder=embedder,
            repository=SqlAlchemyDocumentRepository(create_session_factory(engine)),
            chunker=splitter,
        )
