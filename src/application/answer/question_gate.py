import re
import unicodedata
from enum import Enum


class QuestionKind(Enum):
    GREETING = "greeting"
    COURTESY = "courtesy"
    CAPABILITIES = "capabilities"
    INVALID = "invalid"


GATE_MESSAGES: dict[QuestionKind, str] = {
    QuestionKind.GREETING: (
        "¡Hola! Soy el asistente de trámites y servicios de la Municipalidad de "
        "Carabayllo. Puedo ayudarte con licencias de funcionamiento, impuesto "
        "predial y arbitrios, obras privadas, registro civil y otros trámites. "
        "¿Qué necesitas saber?"
    ),
    QuestionKind.COURTESY: (
        "Con gusto. Si tienes otra consulta sobre trámites o servicios de la "
        "Municipalidad de Carabayllo, escríbela cuando quieras."
    ),
    QuestionKind.CAPABILITIES: (
        "Respondo consultas sobre trámites y servicios de la Municipalidad de "
        "Carabayllo a partir de sus documentos oficiales: requisitos, costos, "
        "plazos y pasos. Por ejemplo, licencias de funcionamiento, impuesto "
        "predial y arbitrios, obras privadas, registro civil, ruidos y residuos. "
        "Confirma siempre los datos importantes en los canales oficiales de la "
        "municipalidad."
    ),
    QuestionKind.INVALID: (
        "No entendí tu mensaje. Escribe tu consulta sobre un trámite o servicio "
        "de la Municipalidad de Carabayllo, por ejemplo: «¿Qué requisitos "
        "necesito para una licencia de funcionamiento?»"
    ),
}

_GREETINGS = (
    "buenos dias",
    "buenas tardes",
    "buenas noches",
    "buen dia",
    "buenas",
    "hola",
    "holi",
    "hey",
    "ey",
    "saludos",
    "que tal",
    "como estas",
    "como esta",
    "como te va",
    "como andas",
    "que hay",
    "bienvenido",
)

_COURTESIES = (
    "muchas gracias",
    "mil gracias",
    "gracias",
    "de nada",
    "ok",
    "okay",
    "vale",
    "listo",
    "perfecto",
    "genial",
    "excelente",
    "entendido",
    "claro",
    "chau",
    "chao",
    "adios",
    "hasta luego",
    "hasta pronto",
    "hasta manana",
    "nos vemos",
    "eso es todo",
    "eso seria todo",
    "por ahora es todo",
    "por favor",
    "por la ayuda",
    "por tu ayuda",
    "por su ayuda",
    "por la informacion",
    "por todo",
)

_CAPABILITIES = (
    r"que puedes hacer",
    r"que sabes hacer",
    r"que haces",
    r"quien eres",
    r"que eres",
    r"eres un (bot|robot|asistente)",
    r"en que (me )?puedes ayudar(me)?",
    r"como puedes ayudar(me)?",
    r"para que sirves",
    r"como funcionas",
    r"ayuda",
    r"necesito ayuda",
)

_CAPABILITIES_PATTERN = re.compile(rf"^(?:{'|'.join(_CAPABILITIES)})$")
_REPEATED_LETTERS = re.compile(r"([a-z])\1{2,}")
_CONSONANT_RUN = re.compile(r"[bcdfghjklmnpqrstvwxyz]{5,}")


def _normalize(text: str) -> str:
    """Minúsculas, sin tildes ni signos, sin letras repetidas de énfasis."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    words_only = re.sub(r"[^a-z0-9ñ\s]", " ", plain)
    squeezed = _REPEATED_LETTERS.sub(r"\1", words_only)
    return " ".join(squeezed.split())


def _consists_only_of(text: str, phrases: tuple[str, ...]) -> bool:
    remainder = f" {text} "
    ordered = sorted(phrases, key=len, reverse=True)
    changed = True
    while changed:
        changed = False
        for phrase in ordered:
            reduced = remainder.replace(f" {phrase} ", " ")
            if reduced != remainder:
                remainder = reduced
                changed = True
    return remainder.strip() == ""


def classify_question(text: str) -> QuestionKind | None:
    """Detecta mensajes que se responden sin buscar en los documentos ni llamar al modelo.

    Solo clasifica mensajes completos: "Hola, ¿cómo saco mi licencia?" no es un
    saludo, es una consulta, y sigue el flujo normal. Ante la duda devuelve None.
    """
    normalized = _normalize(text)
    letters = [c for c in normalized if c.isalpha()]
    if len(letters) < 2:
        return QuestionKind.INVALID
    if " " not in normalized and _CONSONANT_RUN.search(normalized):
        return QuestionKind.INVALID
    if _CAPABILITIES_PATTERN.match(normalized):
        return QuestionKind.CAPABILITIES
    if _consists_only_of(normalized, _GREETINGS):
        return QuestionKind.GREETING
    if _consists_only_of(normalized, _COURTESIES):
        return QuestionKind.COURTESY
    if _consists_only_of(normalized, _GREETINGS + _COURTESIES):
        return QuestionKind.GREETING
    return None
