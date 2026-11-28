"""Small immutable values and global frame planning; no media or latent buffers."""

from dataclasses import dataclass
from typing import Any

FPS = 24


@dataclass(frozen=True)
class Timeline:
    total_frames: int
    chunk_frames: int = 124

    def __post_init__(self):
        if self.total_frames < 1:
            raise ValueError("Total frames must be positive.")
        if self.chunk_frames < 5 or self.chunk_frames % 17 != 5:
            raise ValueError("Chunk frames must be 5 + 17k, for example 124.")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    emit_start: int
    emit_end: int


@dataclass(frozen=True)
class Placement:
    kind: str
    start: int
    media: Any
    mask: Any = None
    mode: str = "guide"
    duration: int = 1
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    crop: tuple[int, int, int, int] | None = None
    source_size: tuple[int, int] | None = None

    @property
    def is_guide(self):
        return self.mask is None and self.mode == "guide"


def chunk_window(timeline, index, start, written):
    if not 0 <= start < timeline.total_frames:
        raise ValueError("The next start frame must be within the full timeline.")
    valid = min(timeline.chunk_frames, timeline.total_frames - start)
    length = valid + (5 - valid) % 17
    end = start + valid
    return Chunk(index, start, start + length, min(max(start, written), end), end)


def intersection(placement, duration, chunk):
    first = max(placement.start, chunk.start)
    last = min(placement.start + duration, chunk.end)
    return (first, last) if first < last else None
