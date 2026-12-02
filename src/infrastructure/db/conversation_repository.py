from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    TimeoutError as SqlAlchemyTimeoutError,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.domain.entities import Answer, AnswerSource, ChatMessage
from src.domain.exceptions import (
    ConversationNotFoundError,
    ConversationUnavailableError,
)
from src.infrastructure.db.models import (
    ChunkModel,
    ConversationModel,
    DocumentModel,
    MessageModel,
    MessageReferenceModel,
)
from src.infrastructure.db.provenance import PROVENANCE_COLUMNS, provenance_from_row

_UNAVAILABLE = (
    OperationalError,
    InterfaceError,
    SqlAlchemyTimeoutError,
    OSError,
    TimeoutError,
)


class SqlAlchemyConversationRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def history(
        self, conversation_id: UUID, limit: int, with_sources: bool = False
    ) -> tuple[ChatMessage, ...]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        try:
            async with self._session_factory() as session:
                if await session.get(ConversationModel, conversation_id) is None:
                    raise ConversationNotFoundError()
                messages = (
                    await session.scalars(
                        select(MessageModel)
                        .where(MessageModel.conversation_id == conversation_id)
                        .order_by(
                            MessageModel.created_at.desc(), MessageModel.id.desc()
                        )
                        .limit(limit)
                    )
                ).all()
                ordered = tuple(reversed(messages))
                sources = (
                    await self._sources(
                        session, [m.id for m in ordered if m.role == "assistant"]
                    )
                    if with_sources
                    else {}
                )
                return tuple(
                    ChatMessage(
                        m.id, m.role, m.content, m.created_at, sources.get(m.id, ())
                    )
                    for m in ordered
                )
        except _UNAVAILABLE as error:
            raise ConversationUnavailableError() from error

    @staticmethod
    async def _sources(
        session: AsyncSession, message_ids: list[UUID]
    ) -> dict[UUID, tuple[AnswerSource, ...]]:
        """Reconstruye las fuentes de cada respuesta con el orden de su numeración.

        La respuesta numera las fuentes por documento y página, en el orden de
        relevancia de los fragmentos; aquí se repite esa regla sobre las referencias
        guardadas para que [1], [2]... coincidan al reabrir la conversación.
        """
        if not message_ids:
            return {}
        rows = await session.execute(
            select(
                MessageReferenceModel.message_id,
                DocumentModel.id,
                DocumentModel.title,
                DocumentModel.file_name,
                ChunkModel.page,
                *PROVENANCE_COLUMNS,
            )
            .join(ChunkModel, ChunkModel.id == MessageReferenceModel.chunk_id)
            .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
            .where(MessageReferenceModel.message_id.in_(message_ids))
            .order_by(MessageReferenceModel.message_id, MessageReferenceModel.rank)
        )
        grouped: dict[UUID, list[AnswerSource]] = {}
        seen: set[tuple[UUID, UUID, int]] = set()
        for row in rows.all():
            key = (row.message_id, row.id, row.page)
            if key in seen:
                continue
            seen.add(key)
            grouped.setdefault(row.message_id, []).append(
                AnswerSource(
                    row.id,
                    row.title or row.file_name,
                    row.page,
                    provenance_from_row(row),
                )
            )
        return {message_id: tuple(items) for message_id, items in grouped.items()}

    async def save_exchange(
        self, conversation_id: UUID | None, question: str, answer: Answer
    ) -> tuple[UUID, UUID]:
        try:
            async with self._session_factory() as session, session.begin():
                if conversation_id is None:
                    conversation_id = uuid4()
                    session.add(ConversationModel(id=conversation_id))
                    await session.flush()
                elif await session.get(ConversationModel, conversation_id) is None:
                    raise ConversationNotFoundError()
                now = datetime.now(timezone.utc)
                answer_id = uuid4()
                session.add_all(
                    [
                        MessageModel(
                            id=uuid4(),
                            conversation_id=conversation_id,
                            role="user",
                            content=question,
                            created_at=now,
                        ),
                        MessageModel(
                            id=answer_id,
                            conversation_id=conversation_id,
                            role="assistant",
                            content=answer.text,
                            model=answer.model,
                            input_tokens=answer.input_tokens,
                            output_tokens=answer.output_tokens,
                            latency_ms=answer.latency_ms,
                            outcome=answer.outcome,
                            created_at=now + timedelta(microseconds=1),
                        ),
                    ]
                )
                if answer.references:
                    await session.flush()
                    session.add_all(
                        MessageReferenceModel(
                            message_id=answer_id,
                            chunk_id=reference.chunk_id,
                            rank=reference.rank,
                            score=reference.score,
                        )
                        for reference in answer.references
                    )
            return conversation_id, answer_id
        except _UNAVAILABLE as error:
            raise ConversationUnavailableError() from error
