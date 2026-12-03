from src.infrastructure.pdf.pypdf_loader import (
    MAX_PARAGRAPH_CHARS,
    _paragraphs_from_layout,
)


def wrapped(text: str, width: int = 90) -> str:
    """Renglones como los de un PDF sin líneas en blanco entre párrafos."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    lines.append(line)
    return "\n".join(lines)


# Un solo párrafo cada uno, con un único cierre al final: un renglón intermedio
# nunca termina en «.», «:» o «;».
CONSIDERANDO = (
    "Que, "
    + ", ".join(
        ["el artículo 194 de la Constitución reconoce la autonomía municipal"] * 12
    )
    + "."
)
ARTICULO = (
    "Artículo Primero.- Establézcase "
    + ", ".join(
        ["el monto mínimo del impuesto predial en el seis por mil de la UIT"] * 12
    )
    + ";"
)


def test_paragraphs_separated_by_blank_lines_are_kept() -> None:
    text = "Primer   párrafo\ncon dos renglones.\n\n  \nSegundo párrafo"

    assert _paragraphs_from_layout(text) == (
        "Primer párrafo con dos renglones.",
        "Segundo párrafo",
    )


def test_null_characters_are_removed() -> None:
    assert _paragraphs_from_layout("Texto\x00 con nulo") == ("Texto con nulo",)


def test_short_block_without_blank_lines_is_not_split() -> None:
    text = "Primera oración.\nSegunda oración."

    assert _paragraphs_from_layout(text) == ("Primera oración. Segunda oración.",)


def test_long_block_is_split_at_lines_that_end_a_sentence() -> None:
    first, second = CONSIDERANDO, ARTICULO
    title = "CONSIDERANDO:"
    assert len(first) <= MAX_PARAGRAPH_CHARS
    assert len(second) <= MAX_PARAGRAPH_CHARS
    assert len(first) + len(second) > MAX_PARAGRAPH_CHARS
    # Sin líneas en blanco, como un PDF de OCR: todo llega en un solo bloque.
    text = "\n".join([title, wrapped(first), wrapped(second)])

    assert _paragraphs_from_layout(text) == (title, first, second)


def test_paragraph_over_the_limit_is_split_by_sentences() -> None:
    sentence = "La cuota vence el último día hábil del mes de febrero de cada año. "
    long_paragraph = " ".join((sentence * 40).split())
    # El último renglón no cierra la oración, así que el corte por renglón no basta.
    text = wrapped(long_paragraph + " y continúa")

    paragraphs = _paragraphs_from_layout(text)

    assert len(paragraphs) > 1
    assert all(len(p) <= MAX_PARAGRAPH_CHARS for p in paragraphs)
    assert all(p.endswith(".") for p in paragraphs[:-1])
    assert " ".join(paragraphs) == f"{long_paragraph} y continúa"


def test_sentence_over_the_limit_is_split_by_words() -> None:
    sentence = " ".join(["PA1461E86E permiso de operación de mototaxi"] * 60)

    paragraphs = _paragraphs_from_layout(wrapped(sentence))

    assert len(paragraphs) > 1
    assert all(len(p) <= MAX_PARAGRAPH_CHARS for p in paragraphs)
    assert " ".join(paragraphs) == sentence
