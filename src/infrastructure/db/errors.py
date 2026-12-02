from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    TimeoutError as SqlAlchemyTimeoutError,
)

# Fallos de conexión o de tiempo de la base; cada repositorio los traduce a la
# excepción de dominio de su almacenamiento.
DATABASE_UNAVAILABLE = (
    OperationalError,
    InterfaceError,
    SqlAlchemyTimeoutError,
    OSError,
    TimeoutError,
)
