"""What a session is asked to compile, what for, and where it writes."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from . import vocab

__all__ = ["Config", "default_output_directory"]


#
# Public API
#


@dataclass(frozen=True)
class Config:
    path: Path
    entry: str
    output_directory: Path
    arch: vocab.Arch = "wasm32"
    target: vocab.Target = "nodejs"
    emit: vocab.Emit = "bundle"


def default_output_directory(path: Path, entry: str) -> Path:
    """A directory of the program's own under build/."""
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return Path("build/snail") / f"{path.stem}-{digest}-{entry}"
