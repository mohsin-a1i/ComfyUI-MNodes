"""File-backed values carried by MN_AUDIO and MN_IMAGE sockets."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MediaRef:
    kind: str
    path: str


@dataclass(frozen=True)
class FrameRef:
    """One image from an existing media file. Video indices are zero-based."""
    source: object
    index: int
    fps: float


def media_ref(kind, path):
    return MediaRef(kind, str(Path(path).resolve()))

