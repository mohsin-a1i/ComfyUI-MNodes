"""Small immutable values and global frame planning; no media or latent buffers."""

from dataclasses import dataclass
from typing import Any

FPS = 24


@dataclass(frozen=True)
class Timeline:
    total_frames: int
    chunk_frames: int = 124
    overlap_frames: int = 22

    def __post_init__(self):
        if self.total_frames < 1:
            raise ValueError("Total frames must be positive.")
        if self.chunk_frames < 5 or self.chunk_frames % 17 != 5:
            raise ValueError("Chunk frames must be 5 + 17k, for example 124.")
        if self.overlap_frames < 5 or self.overlap_frames % 17 != 5 or self.overlap_frames >= self.chunk_frames:
            raise ValueError("Overlap frames must be 5 + 17k and smaller than the chunk.")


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


@dataclass(frozen=True)
class Placements:
    items: tuple[Placement, ...] = ()

    def append(self, placement):
        if placement.start < 0:
            raise ValueError("Placement frame must be non-negative.")
        return Placements(self.items + (placement,))


@dataclass(frozen=True)
class RunConfig:
    model: Any
    clip: Any
    video_vae: Any
    audio_vae: Any
    prompt: str
    width: int
    height: int
    sampler: Any
    sigmas: Any
    seed: int
    cfg: float
    images: tuple
    videos: tuple
    video_audios: tuple
    audios: tuple


def chunks(timeline):
    # Input intervals overlap; emitted intervals partition the requested frames exactly once.
    stride = timeline.chunk_frames - timeline.overlap_frames
    count = 1 + max(0, (timeline.total_frames - timeline.chunk_frames + stride - 1) // stride)
    plan = []
    for i in range(count):
        start = i * stride
        length = max(5, min(timeline.chunk_frames, timeline.total_frames - start))
        length += (5 - length) % 17
        plan.append(Chunk(i, start, start + length,
                          start + (timeline.overlap_frames if i else 0),
                          min(start + length, timeline.total_frames)))
    return tuple(plan)


def intersection(placement, duration, chunk):
    first = max(placement.start, chunk.start)
    last = min(placement.start + duration, chunk.end)
    return (first, last) if first < last else None
