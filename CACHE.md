# Cache

The media adapter in `media/cache.py` returns a file key when it reserves a temporary file or publishes a reusable result. `input/cache/index.json` maps each key to a filename. Filenames describe purpose. A short number is only used to avoid a collision. Media nodes keep the key and resolve a path when calling FFmpeg, PyAV, native ComfyUI video APIs, or the HTTP file server.

| Cached files | Example names | Purpose |
| --- | --- | --- |
| Source and edited video | `source-video.mkv`, `edited-source-video.mkv` | A downloaded or ingested clip and its trimmed, resized, or formatted output |
| Boundary frames | `source-video-first-frame.png`, `source-video-last-frame.png` | Load Video outputs and thumbnails when the source can be streamed |
| Images and previews | `source-image.png`, `edited-source-image.png`, `source-image-preview.png` | Ingested IMAGE data, cropped output, and browser format conversion when needed |
| Video conversion | `tensor-batch-video.mkv` | Reusable FFV1 video from an IMAGE batch, with optional float PCM audio |
| Audio and masks | `source-audio.wav`, `edited-source-audio.wav`, `source-mask.png`, `source-mask.mkv` | Ingested audio, trimmed or extracted tracks, static masks, and temporal masks |
| Temporary inputs and diagnostics | `encoded-source-video.mkv`, `encoder-log.log` | Files used during encoding. Reusable results start with a temporary index entry at their final filename |
| Download fragments | `video-download/` | One indexed staging directory for yt-dlp's variable filenames and partial downloads. Removed after a successful fetch |
| Generated video | `movie.mp4`, `decoded-chunk.mkv` | Growing H3 movie and decoded working chunks used for trimming and references |
| Temporary references | `image-reference.png`, `video-reference.mkv`, `audio-reference.wav`, `mask-reference.mkv` | Media supplied as tensors inside H3 |
| Sampling preview | `draft-preview.mp4` | Current TinyVAE preview, retired when replaced |
| Index | `index.json`, `index.pending` | Current index and its atomic replacement |

## Lifetime

The index records temporary files before writing begins, so an abrupt exit leaves paths that the next workflow can clean up. Before a workflow starts, MNodes removes only indexed temporary files and obsolete cached results. It keeps valid results needed by that workflow and leaves untracked files alone. Legacy indexed results remain reusable through their recorded filenames.

Workflow generation files use the same adapter as the loaders. H3 retires decoded chunks when the loop no longer references them. On Stop or a handled failure, H3 can finalize the growing movie and save a partial copy in `output/video`.

A browser thumbnail build can overlap workflow startup. Its current files are listed under `locks` in the index while the build runs. In-process locks serialize index updates and duplicate builds.

## Remote video

Load Video downloads video only when the node executes in a workflow. The browser uses direct or HLS playback. Remote thumbnails appear after playback starts. Load Video reuses matching stream frames before contacting the stream, including when saved trim timestamps differ only by display rounding. If no matching stream frame exists and direct extraction fails, the workflow extracts the frame from the processed local clip. MNodes uses the selected cookies file directly for authentication. Changes to that file do not invalidate cached video or frames.
