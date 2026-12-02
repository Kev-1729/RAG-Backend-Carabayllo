from dataclasses import dataclass
from typing import Protocol


@dataclass
class ChunkingUsage:
    input_tokens: int = 0
    output_tokens: int = 0


class WindowCheckpoints(Protocol):
    def read(self, key: str) -> str | None: ...
    def write(self, key: str, ranges: str) -> None: ...
