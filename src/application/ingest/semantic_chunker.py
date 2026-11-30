import hashlib
import json
import re

from src.application.ingest.checkpoints import ChunkingUsage, WindowCheckpoints
from src.domain.entities import Page
from src.domain.exceptions import InvalidChunkingError
from src.domain.ports import LLM

SYSTEM_PROMPT = (
    "Agrupas párrafos numerados de un documento administrativo en fragmentos "
    "semánticos. Responde solo con JSON: una lista de pares [inicio, fin] "
    "inclusivos, numerados desde 1. Los rangos deben ser contiguos, sin huecos "
    "ni solapes, y cubrir todos los párrafos. No devuelvas el texto."
)

# Caracteres de párrafos por llamada al modelo (unos 15 000 tokens). Un documento más
# largo, como un TUPA de cientos de páginas, se procesa por ventanas consecutivas.
DEFAULT_WINDOW_CHARS = 60_000
_PARAGRAPH_OVERHEAD = 8  # número y salto de línea que se agregan en el prompt

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_RANGE_LIST = re.compile(r"\[\s*(?:\[\s*\d+\s*,\s*\d+\s*\]\s*,?\s*)+\]")


class SemanticChunker:
    def __init__(
        self,
        llm: LLM,
        max_chars: int,
        window_chars: int = DEFAULT_WINDOW_CHARS,
        *,
        checkpoints: WindowCheckpoints | None = None,
        model: str = "",
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if window_chars <= 0:
            raise ValueError("window_chars must be positive")
        self._llm = llm
        self._max_chars = max_chars
        self._window_chars = window_chars
        self._checkpoints = checkpoints
        self._model = model

    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]:
        numbered = [
            (page.number, paragraph) for page in pages for paragraph in page.paragraphs
        ]
        if not numbered:
            return []

        ranges: list[tuple[int, int]] = []
        for first, last in self._windows(numbered):
            window = numbered[first - 1 : last]
            groups = await self._window_groups(window, document_sha256, first, usage)
            ranges.extend((start + first - 1, end + first - 1) for start, end in groups)
        pieces: list[tuple[int, str]] = []
        for start, end in ranges:
            group = numbered[start - 1 : end]
            pieces.extend(self._pack(group))
        return pieces

    def _windows(self, numbered: list[tuple[int, str]]) -> list[tuple[int, int]]:
        """Ventanas consecutivas de párrafos (inicio y fin, desde 1) que caben en una llamada.

        Los grupos nunca cruzan el borde de una ventana. Un párrafo más grande que la
        ventana forma su propia ventana.
        """
        windows: list[tuple[int, int]] = []
        first, size = 1, 0
        for index, (_, text) in enumerate(numbered, start=1):
            cost = len(text) + _PARAGRAPH_OVERHEAD
            if index > first and size + cost > self._window_chars:
                windows.append((first, index - 1))
                first, size = index, 0
            size += cost
        windows.append((first, len(numbered)))
        return windows

    async def _window_groups(
        self,
        window: list[tuple[int, str]],
        document_sha256: str,
        first: int,
        usage: ChunkingUsage | None,
    ) -> list[tuple[int, int]]:
        prompt = _user_prompt(window)
        if self._checkpoints is None:
            return await self._groups(len(window), prompt, usage)
        identity = json.dumps(
            [document_sha256, first, self._model, SYSTEM_PROMPT, prompt]
        )
        key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        cached = self._checkpoints.read(key)
        if cached is not None:
            ranges = _ranges_from_json(cached, len(window))
            if ranges is not None:
                return ranges
        ranges = await self._groups(len(window), prompt, usage)
        self._checkpoints.write(key, json.dumps(ranges))
        return ranges

    async def _groups(
        self, count: int, prompt: str, usage: ChunkingUsage | None
    ) -> list[tuple[int, int]]:
        for _ in range(2):
            raw = await self._llm.generate(system=SYSTEM_PROMPT, prompt=prompt)
            if usage is not None:
                usage.input_tokens += raw.input_tokens or 0
                usage.output_tokens += raw.output_tokens or 0
            parsed = _parse_ranges(raw.text, count)
            if parsed is not None:
                return parsed
        raise InvalidChunkingError("el modelo no devolvió grupos de párrafos válidos")

    def _pack(self, group: list[tuple[int, str]]) -> list[tuple[int, str]]:
        packed: list[list[tuple[int, str]]] = []
        current: list[tuple[int, str]] = []
        current_len = 0
        for item in group:
            text_len = len(item[1])
            extra = text_len if not current else text_len + 2
            if current and current_len + extra > self._max_chars:
                packed.append(current)
                current = [item]
                current_len = text_len
            else:
                current.append(item)
                current_len += extra
        if current:
            packed.append(current)
        return [
            (items[0][0], "\n\n".join(text for _, text in items)) for items in packed
        ]


def _user_prompt(numbered: list[tuple[int, str]]) -> str:
    lines = [f"{index}. {text}" for index, (_, text) in enumerate(numbered, start=1)]
    example = "[[1, 2], [3, 3]]" if len(numbered) >= 3 else f"[[1, {len(numbered)}]]"
    return (
        "Párrafos:\n"
        + "\n".join(lines)
        + f"\n\nResponde solo con JSON, por ejemplo: {example}"
    )


def _parse_ranges(raw: str, count: int) -> list[tuple[int, int]] | None:
    payload = raw.strip()
    fenced = _JSON_FENCE.search(payload)
    if fenced:
        payload = fenced.group(1).strip()
    # Si el modelo agrega comentarios, vale la última lista de rangos válida.
    candidates = [payload, *reversed(_RANGE_LIST.findall(raw))]
    for candidate in candidates:
        ranges = _ranges_from_json(candidate, count)
        if ranges is not None:
            return ranges
    return None


def _ranges_from_json(text: str, count: int) -> list[tuple[int, int]] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    ranges: list[tuple[int, int]] = []
    for item in data:
        parsed = _as_range(item, count)
        if parsed is None:
            return None
        ranges.append(parsed)
    return _contiguous(ranges, count)


def _as_range(item: object, count: int) -> tuple[int, int] | None:
    if not isinstance(item, list) or len(item) != 2:
        return None
    start, end = item
    if not _is_int(start) or not _is_int(end):
        return None
    if start < 1 or end > count or start > end:
        return None
    return (start, end)


def _contiguous(
    ranges: list[tuple[int, int]], count: int
) -> list[tuple[int, int]] | None:
    expected = 1
    for start, end in ranges:
        if start != expected:
            return None
        expected = end + 1
    if expected != count + 1:
        return None
    return ranges


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
