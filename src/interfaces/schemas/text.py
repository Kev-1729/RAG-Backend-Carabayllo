import unicodedata

_ALLOWED_CONTROLS = frozenset("\n\r\t")


def ensure_storable_text(value: str) -> str:
    """Rechaza texto que PostgreSQL no puede guardar o que no es texto legible.

    Caracteres de control (salvo salto de línea, retorno y tabulación), como NUL,
    y surrogates sueltos se rechazan antes de llamar a los proveedores.
    """
    for character in value:
        if "\ud800" <= character <= "\udfff":
            raise ValueError("El texto contiene caracteres inválidos.")
        if (
            unicodedata.category(character) == "Cc"
            and character not in _ALLOWED_CONTROLS
        ):
            raise ValueError("El texto contiene caracteres de control no permitidos.")
    return value
