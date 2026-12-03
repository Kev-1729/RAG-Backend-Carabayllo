import math
from itertools import pairwise

from src.application.ingest.checkpoints import ChunkingUsage
from src.application.ingest.packing import pack_paragraphs
from src.domain.entities import Page
from src.domain.ports import Embedder

# Se corta entre dos párrafos cuando su distancia supera este percentil de todas las
# distancias del documento: con 90, alrededor de uno de cada diez saltos es un corte.
DEFAULT_BREAK_PERCENTILE = 90.0
# Un párrafo más corto (un título, un número de artículo) se une al siguiente antes de
# calcular su vector, para no cortar entre un encabezado y su contenido.
DEFAULT_MIN_PARAGRAPH_CHARS = 80


class EmbeddingChunker:
    """Agrupa párrafos por cambios de tema medidos con embeddings, sin usar un LLM.

    Calcula un vector por párrafo y corta donde la distancia coseno entre párrafos
    consecutivos es atípicamente alta dentro del documento. Cada grupo se empaqueta
    después hasta max_chars, igual que en el troceado con el LLM.
    """

    def __init__(
        self,
        embedder: Embedder,
        max_chars: int,
        *,
        break_percentile: float = DEFAULT_BREAK_PERCENTILE,
        min_paragraph_chars: int = DEFAULT_MIN_PARAGRAPH_CHARS,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= break_percentile <= 100:
            raise ValueError("break_percentile must be between 0 and 100")
        if min_paragraph_chars < 0:
            raise ValueError("min_paragraph_chars must not be negative")
        self._embedder = embedder
        self._max_chars = max_chars
        self._break_percentile = break_percentile
        self._min_paragraph_chars = min_paragraph_chars

    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]:
        # document_sha256 y usage se aceptan por compatibilidad con el troceado con
        # LLM: este método no guarda puntos de control ni consume tokens de Claude.
        numbered = [
            (page.number, paragraph) for page in pages for paragraph in page.paragraphs
        ]
        if not numbered:
            return []

        units = self._units(numbered)
        groups = [units[0]]
        if len(units) > 1:
            vectors = await self._embedder.embed_documents(
                ["\n\n".join(text for _, text in unit) for unit in units]
            )
            distances = [
                _cosine_distance(left, right) for left, right in pairwise(vectors)
            ]
            threshold = _percentile(distances, self._break_percentile)
            for unit, distance in zip(units[1:], distances, strict=True):
                if distance > threshold:
                    groups.append(unit)
                else:
                    groups[-1] = groups[-1] + unit

        pieces: list[tuple[int, str]] = []
        for group in groups:
            pieces.extend(pack_paragraphs(group, self._max_chars))
        return pieces

    def _units(self, numbered: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
        """Párrafos que se comparan entre sí: los cortos van con el siguiente."""
        units: list[list[tuple[int, str]]] = []
        pending: list[tuple[int, str]] = []
        for item in numbered:
            pending.append(item)
            if len(item[1]) >= self._min_paragraph_chars:
                units.append(pending)
                pending = []
        if pending:
            # Los cortos del final no tienen siguiente: van con el último.
            if units:
                units[-1].extend(pending)
            else:
                units.append(pending)
        return units


def _cosine_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    if norms == 0:
        return 1.0
    return 1.0 - dot / norms


def _percentile(values: list[float], percentile: float) -> float:
    """Percentil con interpolación lineal (el método por defecto de numpy)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
