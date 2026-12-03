import re
from io import BytesIO

from pypdf import PdfReader

from src.domain.entities import Page
from src.domain.exceptions import InvalidDocumentError

# Tope de un párrafo. El troceado nunca parte un párrafo, así que uno más largo que
# CHUNK_SIZE terminaría siendo un fragmento enorme; con este tope siempre queda
# margen para agrupar párrafos dentro del tamaño de fragmento habitual.
MAX_PARAGRAPH_CHARS = 1200

# Un renglón que termina así cierra un párrafo (admite comillas o paréntesis después).
_LINE_END = re.compile(r"[.:;][\"”»')]*$")
# Límite entre oraciones dentro de un párrafo.
_SENTENCE_BREAK = re.compile(r"(?<=[.:;])\s+")


def _paragraphs_from_layout(text: str) -> tuple[str, ...]:
    # PostgreSQL rechaza el carácter nulo; algunos PDF lo traen por glifos sin mapeo.
    text = text.replace("\x00", "")
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        paragraph = " ".join(block.split())
        if not paragraph:
            continue
        if len(paragraph) <= MAX_PARAGRAPH_CHARS:
            paragraphs.append(paragraph)
            continue
        # Un bloque así de largo suele venir de un PDF sin líneas en blanco (OCR o
        # texto regenerado): cada línea es un renglón y la página entera sale como
        # un solo bloque. Se separa en los renglones que cierran una oración.
        for part in _split_at_line_ends(block):
            paragraphs.extend(_bounded(part))
    return tuple(paragraphs)


def _split_at_line_ends(block: str) -> list[str]:
    parts: list[str] = []
    words: list[str] = []
    for line in block.splitlines():
        line_words = line.split()
        if not line_words:
            continue
        words.extend(line_words)
        if _LINE_END.search(line_words[-1]):
            parts.append(" ".join(words))
            words = []
    if words:
        parts.append(" ".join(words))
    return parts


def _bounded(paragraph: str) -> list[str]:
    """Parte un párrafo demasiado largo por oraciones y, si una sola oración no
    cabe, por palabras; luego vuelve a unir las piezas contiguas que caben."""
    if len(paragraph) <= MAX_PARAGRAPH_CHARS:
        return [paragraph]
    pieces = [
        piece
        for sentence in _SENTENCE_BREAK.split(paragraph)
        for piece in _join_within(sentence.split(" "))
    ]
    return _join_within(pieces)


def _join_within(items: list[str]) -> list[str]:
    """Une los elementos con espacios mientras quepan en MAX_PARAGRAPH_CHARS. Un
    elemento que solo ya no cabe queda entero."""
    joined: list[str] = []
    current = ""
    for item in items:
        if current and len(current) + 1 + len(item) > MAX_PARAGRAPH_CHARS:
            joined.append(current)
            current = item
        else:
            current = f"{current} {item}" if current else item
    if current:
        joined.append(current)
    return joined


class PypdfLoader:
    def load(self, content: bytes) -> tuple[Page, ...]:
        try:
            reader = PdfReader(BytesIO(content))
            return tuple(
                Page(
                    number=number,
                    paragraphs=_paragraphs_from_layout(
                        page.extract_text(extraction_mode="layout") or ""
                    ),
                )
                for number, page in enumerate(reader.pages, start=1)
            )
        except Exception as e:
            # pypdf lanza errores de varios tipos con archivos dañados o protegidos.
            raise InvalidDocumentError(f"no se pudo leer el PDF: {e}") from e
