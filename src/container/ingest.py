from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from src.application.ingest.ingest_documents import IngestDocuments
from src.application.ingest.semantic_chunker import SemanticChunker
from src.config import get_settings
from src.infrastructure.checkpoints import FileWindowCheckpoints
from src.infrastructure.db.database import create_engine, create_session_factory
from src.infrastructure.db.document_repository import SqlAlchemyDocumentRepository
from src.infrastructure.db.models import EMBEDDING_DIMENSION
from src.infrastructure.embeddings.voyage_embedder import VoyageEmbedder
from src.infrastructure.llm.anthropic_llm import AnthropicLLM
from src.infrastructure.pdf.pypdf_loader import PypdfLoader


@asynccontextmanager
async def ingest_documents(
    checkpoint_dir: Path | None = None,
) -> AsyncIterator[IngestDocuments]:
    loaded = get_settings()
    async with AsyncExitStack() as stack:
        engine = create_engine(loaded.database_url.get_secret_value())
        stack.push_async_callback(engine.dispose)
        llm = AnthropicLLM(
            api_key=loaded.anthropic_api_key.get_secret_value(),
            model=loaded.llm_model,
        )
        stack.push_async_callback(llm.aclose)
        yield IngestDocuments(
            loader=PypdfLoader(),
            embedder=VoyageEmbedder(
                api_key=loaded.voyage_api_key.get_secret_value(),
                model=loaded.embedding_model,
                dimension=EMBEDDING_DIMENSION,
            ),
            repository=SqlAlchemyDocumentRepository(create_session_factory(engine)),
            chunker=SemanticChunker(
                llm,
                max_chars=loaded.chunk_size,
                model=loaded.llm_model,
                checkpoints=FileWindowCheckpoints(checkpoint_dir)
                if checkpoint_dir is not None
                else None,
            ),
        )
