"""File-backed values carried by MN_AUDIO and MN_IMAGE sockets."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MediaRef:
    kind: str
    path: str


def media_ref(kind, path):
    return MediaRef(kind, str(Path(path).resolve()))

