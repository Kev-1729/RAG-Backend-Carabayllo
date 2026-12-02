from pathlib import Path
from tempfile import NamedTemporaryFile


class FileWindowCheckpoints:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def read(self, key: str) -> str | None:
        try:
            return (self._directory / f"{key}.json").read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeError):
            return None

    def write(self, key: str, ranges: str) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self._directory, delete=False) as file:
            temporary = Path(file.name)
            file.write(ranges.encode("utf-8"))
        try:
            temporary.replace(self._directory / f"{key}.json")
        finally:
            temporary.unlink(missing_ok=True)
