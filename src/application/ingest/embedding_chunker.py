import math
import re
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
# Se suma a la distancia antes de una unidad que abre una sección (artículo, título,
# capítulo...), para que el corte prefiera caer ahí sin obligarlo. Las distancias
# típicas entre párrafos de una norma rondan 0,3 y el percentil 90, 0,5.
DEFAULT_HEADING_BONUS = 0.2

# Inicio de un artículo, título, capítulo, sección, disposición o de una disposición
# numerada con ordinal («PRIMERA.-», «ÚNICA.-»).
_HEADING = re.compile(
    r"^(?:art[íi]culo|t[íi]tulo|cap[íi]tulo|secci[óo]n|disposici[óo]n(?:es)?\b|"
    r"(?:primera|segunda|tercera|cuarta|quinta|sexta|s[ée]ptima|octava|novena|"
    r"d[ée]cima|[úu]nica)\s*\.?\s*-)",
    re.IGNORECASE,
)


class EmbeddingChunker:
    """Agrupa párrafos por cambios de tema medidos con embeddings, sin usar un LLM.

    Calcula un vector por párrafo y corta donde la distancia coseno entre párrafos
    consecutivos es atípicamente alta dentro del documento. Un grupo que supera
    max_chars se parte por su salto más marcado, una y otra vez, y las partes
    contiguas que caben juntas se vuelven a unir. Así el corte por tamaño también cae
    donde cambia el contenido y nunca separa un título de su párrafo. Antes de un
    encabezado (artículo, título, capítulo...) la distancia recibe un bono, de modo
    que los cortes tienden a coincidir con la estructura de la norma.
    """

    def __init__(
        self,
        embedder: Embedder,
        max_chars: int,
        *,
        break_percentile: float = DEFAULT_BREAK_PERCENTILE,
        min_paragraph_chars: int = DEFAULT_MIN_PARAGRAPH_CHARS,
        heading_bonus: float = DEFAULT_HEADING_BONUS,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= break_percentile <= 100:
            raise ValueError("break_percentile must be between 0 and 100")
        if min_paragraph_chars < 0:
            raise ValueError("min_paragraph_chars must not be negative")
        if heading_bonus < 0:
            raise ValueError("heading_bonus must not be negative")
        self._embedder = embedder
        self._max_chars = max_chars
        self._break_percentile = break_percentile
        self._min_paragraph_chars = min_paragraph_chars
        self._heading_bonus = heading_bonus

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
        distances: list[float] = []
        if len(units) > 1:
            vectors = await self._embedder.embed_documents(
                [_joined([unit]) for unit in units]
            )
            # distances[i] separa la unidad i de la i + 1: el bono va cuando la i + 1
            # abre una sección. Cuenta para el umbral y para el corte por tamaño.
            distances = [
                _cosine_distance(left, right)
                + (self._heading_bonus if _HEADING.match(unit[0][1]) else 0.0)
                for (left, right), unit in zip(
                    pairwise(vectors), units[1:], strict=True
                )
            ]

        groups: list[tuple[int, int]] = []
        first = 0
        if distances:
            threshold = _percentile(distances, self._break_percentile)
            for index, distance in enumerate(distances, start=1):
                if distance > threshold:
                    groups.append((first, index))
                    first = index
        groups.append((first, len(units)))

        pieces: list[tuple[int, str]] = []
        for start, end in groups:
            parts = [
                (units[a][0][0], _joined(units[a:b]))
                for a, b in self._divide(units, distances, start, end)
            ]
            pieces.extend(pack_paragraphs(parts, self._max_chars))
        return pieces

    def _divide(
        self,
        units: list[list[tuple[int, str]]],
        distances: list[float],
        start: int,
        end: int,
    ) -> list[tuple[int, int]]:
        """Parte las unidades [start, end) por su salto más marcado hasta que cada
        parte quepa en max_chars o sea una sola unidad."""
        result: list[tuple[int, int]] = []
        pending = [(start, end)]
        while pending:
            a, b = pending.pop()
            if b - a == 1 or len(_joined(units[a:b])) <= self._max_chars:
                result.append((a, b))
                continue
            # distances[i] separa la unidad i de la i + 1.
            cut = max(range(a, b - 1), key=lambda i: distances[i]) + 1
            # Se apila primero la mitad derecha para procesar en orden.
            pending.extend([(cut, b), (a, cut)])
        return result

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


def _joined(units: list[list[tuple[int, str]]]) -> str:
    return "\n\n".join(text for unit in units for _, text in unit)
