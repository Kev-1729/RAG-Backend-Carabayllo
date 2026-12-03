def pack_paragraphs(
    group: list[tuple[int, str]], max_chars: int
) -> list[tuple[int, str]]:
    """Une los párrafos de un grupo en fragmentos de hasta max_chars caracteres.

    Cada párrafo es (página, texto). Un párrafo solo no se corta aunque supere el
    tope. Cada fragmento conserva la página de su primer párrafo.
    """
    packed: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    current_len = 0
    for item in group:
        text_len = len(item[1])
        extra = text_len if not current else text_len + 2
        if current and current_len + extra > max_chars:
            packed.append(current)
            current = [item]
            current_len = text_len
        else:
            current.append(item)
            current_len += extra
    if current:
        packed.append(current)
    return [(items[0][0], "\n\n".join(text for _, text in items)) for items in packed]
