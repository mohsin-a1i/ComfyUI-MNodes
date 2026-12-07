# ComfyUI-MNodes architecture

MNodes uses file-backed media to limit the amount of video, image, and audio data a ComfyUI graph retains between stages. The general-purpose nodes handle loading, trimming, conversion, and preview. The MiniMax H3 integration builds on the same media layer to sample and decode one video chunk at a time.

## Code map

| Path | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Exposes the V3 `ComfyExtension` through `comfy_entrypoint()`, registers HTTP routes, and sets `WEB_DIRECTORY` to `./web`. The extension registers `WorkflowCache` on load and returns the node list. |
| [`audio/`](audio/), [`image/`](image/), [`video/`](video/) | Own the general-purpose node schemas and adapt ComfyUI values to the media layer. |
| [`media/`](media/) | Owns file references, path resolution, codecs, media windows, remote access, disk caching, HTTP media endpoints, and movie writing. |
| [`workflow/`](workflow/) | Integrates with the prompt lifecycle and execution caches. Expands the H3 subgraph for successive chunks. |
| [`minimax/`](minimax/) | Owns H3 node schemas, timeline and placement logic, native H3 integration, previews, and memory diagnostics. |
| [`web/`](web/) | Extends node widgets with local and remote playback, crop and trim controls, thumbnails, and H3 reference sockets and previews. |
| [`tests/`](tests/) | Python tests for media and H3 logic and JavaScript tests for frontend helpers. `support.py` provides isolated input and output directories for media tests. |
| [`requirements.txt`](requirements.txt), [`bin/`](bin/) | Declares `imageio-ffmpeg` and Windows `pywin32`. The bundled Windows downloader lives in `bin/`. ComfyUI supplies the rest of the Python runtime, including PyAV and PyTorch. |

ComfyUI owns the input, output, and model directories. The default working-media directory is `ComfyUI/input/cache/`. Paths in this guide are relative to the node pack unless they refer to those ComfyUI directories.

## Media contracts and memory boundaries

| Value | Representation and use |
| --- | --- |
| `VIDEO` | File-backed outputs use native `InputImpl.VideoFromFile`. An active trim carries an offset and duration into an existing file. Loader inputs can also accept in-memory native video. |
| `MN_IMAGE`, `MN_AUDIO` | Immutable `MediaRef(kind, path)` from [`media/types.py`](media/types.py). The path is an absolute filename or an indexed `FileKey`. A video loader can point `MN_AUDIO` at the video container's audio stream. |
| `FrameRef` | Internal reference that identifies one frame in a video source by zero-based index and FPS. H3 uses it to read the first frame of a selected video range. |
| `IMAGE`, `MASK`, `AUDIO` | Native tensors used at the read and write boundaries. Image batches have shape `[frames, height, width, channels]`. Masks have shape `[frames, height, width]` or `[height, width]`. Audio carries a sample rate and a waveform of shape `[1, channels, samples]`. |
| `H3_PLACEMENTS` | Ordered tuple of `Placement` records from [`minimax/timeline.py`](minimax/timeline.py). Each holds media, an absolute timeline position, a duration, a mode, and optional mask or geometry information. |

[`media/paths.py`](media/paths.py) resolves names within ComfyUI's input, output, and cache roots and validates paths at the file boundary. It also supplies autocomplete and node input fingerprints. [`media/ingest.py`](media/ingest.py) keeps existing file references where possible, saves native video objects or encoded streams when needed, and spools tensors to PNG, float PCM WAV, or FFV1 Matroska. For tensor video and audio, hashing and encoding stage data on CPU in frames or blocks. Tensor Batch to Video includes FPS and optional audio in its content identity.

[`media/windows.py`](media/windows.py) extracts a path and active trim with `source_file()`. Video reads seek with PyAV, select frames by timestamp on the requested FPS grid, and allocate a tensor sized to the requested window. Audio reads convert both frame boundaries to sample positions and use FFmpeg to decode just that duration, clipping or padding to the requested sample count. A static mask broadcasts across frames. A temporal mask must cover the requested range. [`media/operations.py`](media/operations.py) supplies the tensor resize used by these readers.

The conversion nodes intentionally materialize native values. Image to Tensor decodes one RGB image. Audio to Tensor decodes the referenced audio. Video to Tensor Batch calls the native video's `get_components()` and materializes its active range. Upstream nodes that create full batches still need RAM for those batches. H3 reference and placement nodes can evict tensor-backed producer outputs after spooling their media when no other pending consumer needs those outputs. [`workflow/inputs.py`](workflow/inputs.py)

## General-purpose nodes

| Display name and source | Execution |
| --- | --- |
| MNodes Load Video ([`video/nodes.py`](video/nodes.py)) | Resolves or ingests the source, selects video and audio tracks, and applies trim, crop, resize, and format. It returns native file-backed `VIDEO`, optional `MN_AUDIO`, first and last `MN_IMAGE` frames, frame count, and dimensions. An `IMAGE` batch supplied directly to the loader starts at 24 FPS. |
| MNodes Trim Video ([`video/reference.py`](video/reference.py)) | Resolves the source's current window and frame rate. Positive indices start at 1 and negative indices count back from the window's end. The result uses native `as_trimmed()` and includes the selected range's audio when present. |
| Video to Tensor Batch and Tensor Batch to Video ([`video/nodes.py`](video/nodes.py)) | The first returns native images, optional audio, and FPS. The second writes an RGB image batch at the supplied FPS as 16-bit FFV1 video, with float PCM audio trimmed or padded to its duration. |
| MNodes Load Image, Image to Tensor, Tensor to Image ([`image/nodes.py`](image/nodes.py)) | Load Image accepts a filename, a single RGB/RGBA `IMAGE`, or `MN_IMAGE`. It returns an `MN_IMAGE` and output dimensions. The conversions read one RGB image or cache one RGB/RGBA image as PNG. |
| MNodes Load Audio and Audio to Tensor ([`audio/nodes.py`](audio/nodes.py)) | Load Audio accepts a filename, `AUDIO`, `VIDEO`, or `MN_AUDIO`. It applies a trim and zero-based audio stream selection and returns `MN_AUDIO` and duration. Audio to Tensor produces a waveform and sample rate when audio is present. |

### Processing and coordinates

- [`media/video.py`](media/video.py) inspects tracks with PyAV and uses FFmpeg to map the selected streams. It can reuse a single-track source when the media needs no processing, remux for track selection alone, or write a processed FFV1/FLAC Matroska file. Frame counts use metadata when present, packet counts for FFV1, and frame decoding for other sources that need a count.
- [`media/image.py`](media/image.py) ingests and crops images and converts formats for browser preview when needed. [`media/audio.py`](media/audio.py) can reuse an untrimmed standalone audio file or write the selected stream and duration as float PCM WAV.
- [`media/geometry.py`](media/geometry.py) converts the normalized crop rectangle to pixels, chooses output dimensions near the requested megapixels and aspect ratio, then applies the selected grid. Processing crops, scales to cover the target, and center-crops to the final size. The `minimax` and `qwen image 2.1` presets use a 32-pixel grid. `minimax` video uses 24 FPS.
- [`media/video.py`](media/video.py) parses trim times in seconds, `MM:SS.mmm`, or `HH:MM:SS.mmm`. Load Video's frame widgets use the selected format's FPS or the source FPS when the format leaves it unchanged. Public frames start at 1. The last frame widget is inclusive, the trim end time is exclusive, and an end time of zero is invalid. Internal windows use zero-based offsets and exclusive ends.

### FFmpeg and subprocesses

[`media/ffmpeg.py`](media/ffmpeg.py) finds the FFmpeg executable provided by `imageio-ffmpeg`, builds shared crop and scale filters, and turns encoder errors into node errors. [`media/processes.py`](media/processes.py) runs FFmpeg and yt-dlp within the owning request or prompt. It checks ComfyUI interruption and browser cancellation while communicating with the child process. For streamed input, a worker feeds stdin so cancellation can proceed even when the pipe fills. Windows Job Objects and POSIX process groups allow cleanup of the child tree.

## Browser previews and remote video

The frontend uses ComfyUI's native widgets for saved values. [`web/image.js`](web/image.js) uses native `/upload/image` for paste and upload into `input/image/`. [`web/video.js`](web/video.js) and [`web/audio.js`](web/audio.js) add playback and trim controls. [`web/shared/`](web/shared/) holds timing, seek and trim controls, crop selection, resolution labels, preview sizing, boundary thumbnails, separate audio synchronization, path suggestions, and text input handling.

[`media/routes.py`](media/routes.py) registers `/mnodes/media/` routes for paths, geometry, metadata, media files, and previews. It calls the same geometry and processing code as the nodes. The main player preserves the original media's aspect ratio and shows the crop overlay and target resolution. Boundary thumbnails use the selected output video track and processing settings. The first PNG is read near the trim start and the last from a short tail with the output frame-rate phase preserved. Thumbnails and graph outputs can share the same indexed PNG. A single preview decoder runs at a time, and superseded or disconnected frame requests cancel the worker.

[`media/downloads.py`](media/downloads.py) uses yt-dlp to inspect remote formats and PyAV to fill in missing stream metadata when needed. Browser playback and workflow output select streams independently. Playback prefers renditions with audio and then the highest resolution up to 720p, or the smallest known resolution above it. The browser can synchronize separate tracks or use the bundled HLS.js player. [`media/preview_stream.py`](media/preview_stream.py) relays signed YouTube media URLs and rewrites playlist references through ComfyUI so playback and segments share its origin. Other hosts rely on browser access to the stream.

A workflow run downloads the requested range into a reusable local file. FFmpeg handles explicit track selections and HLS input. The default yt-dlp download stages its files in an indexed directory and moves the completed video into the cache. Remote playback itself writes no local video. Thumbnails can still create PNGs after playback starts. Load Video tries to reuse a matching remote frame before contacting the stream, normalizes boundaries stored at millisecond precision, and falls back to the processed local clip if remote extraction fails. The optional Netscape cookies file is used in place. Cookie edits are outside the cache identity for downloads and thumbnails.

## MiniMax H3

### Node interfaces

| Node | Inputs and outputs |
| --- | --- |
| H3 Place Image, H3 Place Video, H3 Place Audio | Media and a 1-based timeline start, a mode, and an optional prior chain. Image and video also accept a mask. Return an extended `H3_PLACEMENTS` chain. A video used as an image supplies the first frame of its selected range. Use H3 Place Audio separately for a video's soundtrack. |
| H3 Place Video for Outpainting | Video, timeline start, and padding on four sides. Returns an extended chain and the padded canvas dimensions for native Ref2VA. |
| H3 Chunk Start | Total frame count, chunk length, optional nonpositive window offset, and reference slots. Returns the previous emitted `VIDEO` clip, first sampled frame, sample length, and native image and audio reference windows. |
| H3 Apply Placements | Native positive conditioning and latent, a placement chain, and VAEs for the active media types. Returns updated conditioning and latent. |
| H3 Restore Protected Latent | Original and partially sampled latents. Returns the sampled state with the original values in protected regions and the original noise mask. |
| H3 Chunk Latent | Native Ref2VA conditioning and model. Returns a refinement latent and a patched model that protects the audio portion during sampling. |
| H3 Write Chunk Video | Decoded chunk images and optional native chunk audio or a file-backed soundtrack for the full timeline. Returns a working `VIDEO` that Trim Video can use for references. |
| H3 TinyVAE Preview | Model and current chunk latent. Returns the model with a preview hook when TinyVAE is available and passes the latent through. |
| H3 Chunk End | Decoded images, optional audio starting at the first decoded frame, and references for the following chunk. Emits progressive playback and returns the assembled `VIDEO` when the loop finishes. |

### Timeline planning and execution

1. **Plan the window.** [`minimax/timeline.py`](minimax/timeline.py) validates chunk lengths of `5 + 17k` frames on the 24 FPS timeline. [`minimax/chunk_nodes.py`](minimax/chunk_nodes.py) starts each window from the number of frames already written, adjusted by the optional negative offset. `Chunk.start:end` is the sampling interval, including overlap and grid padding. `Chunk.emit_start:emit_end` is the interval that adds new frames to the movie. A 288-frame timeline produces 12 seconds of video.
2. **Resolve references.** Chunk Start spools initial references to disk once. Chunk End can override corresponding slots for the next iteration. [`minimax/engine.py`](minimax/engine.py) reads initial video and audio against the full timeline and carried references from the start of their own clip. It drops timeline references that cover no new frames, limits paired audio to the available video, and repeats the final video frame or pads audio when needed for the grid. [`web/h3_references.js`](web/h3_references.js) manages the visible autogrow sockets.
3. **Condition, sample, and decode.** The graph uses native model and LoRA loaders, MiniMax H3 Reference to Video (Ref2VA), samplers, and VAE nodes. H3 Apply Placements operates between Ref2VA and sampling. H3 Restore Protected Latent supports split sampling by restoring zero-mask regions from the original latent while the rest continues from the first sampler's output.
4. **Write and stitch.** Chunk End encodes the decoded result into a working MKV, drops VAE grid padding, and selects the part after the repeated prefix. [`media/generation.py`](media/generation.py) appends the selected frame and sample ranges to one fragmented H.264 MP4. The first segment determines whether the movie has an AAC track. Subsequent chunks in a movie with audio must match the track's sample rate and channel count. The emitted file window is available as `previous_chunk`, which can be trimmed for the next chunk's context.
5. **Release and repeat.** [`workflow/loops.py`](workflow/loops.py) finds nodes reachable from Chunk Start that also feed Chunk End. It evicts completed chunk outputs, then uses ComfyUI's `GraphBuilder` to copy just that subgraph. Links to upstream model and LoRA nodes stay outside the repeated graph. The next iteration receives prompt-scoped run state and the original display IDs. Chunk End releases obsolete working clips and closes the growing movie once the target frame count is reached.

Native Save Video writes the finished movie to the output directory. On prompt teardown after Stop or failure, an unfinished run with appended frames attempts to close its movie and copy it to `output/video/MNodes-partial_*.mp4`. This uses the same selected ranges already appended to the growing movie.

### Placement and refinement

[`minimax/nodes.py`](minimax/nodes.py) builds file-backed placement records and converts public frame numbers to absolute zero-based positions. [`minimax/latent.py`](minimax/latent.py) intersects these placements with the active chunk. Guide placements add conditioning through native H3 utilities. Regenerate and Protect initialize regions of the native audio/video latent. An image or video mask overrides the mode. White is editable and black is protected. Spatial and temporal max pooling make a token protected only if all contributing pixels and frames are protected. Protected images need an H3 temporal boundary relative to the sampling window, such as frames 1, 18, and 35 in the first chunk.

A single aligned, unmasked video or image placement can encode its own window directly into the latent. Other placements can use a chunk-sized pixel and mask buffer before VAE encoding. Overlapping protected regions in newly emitted frames raise an error. Outpainting center-crops the source to multiples of 32, encodes only the source-sized pixels, and inserts the latent into the protected area of the larger canvas. The padding is editable and each side must be a multiple of 32. Protected audio retains source sample spans for restoration when the decoded chunk is written.

For refinement, H3 Chunk Latent reuses an encoded draft video window from Ref2VA. It pairs that window with the silence latent from `models/model_patches/minimax-h3/silence_audio_124f.safetensors` and supports chunks up to 124 frames. Its sampler wrapper restores audio protection after the native latent upscaler drops the mask. The draft's original soundtrack can be attached to the assembled video at export.

### Preview and diagnostics

[`minimax/preview.py`](minimax/preview.py) wraps the connected sampler on a cloned model, preserves its callback, then makes a reduced-resolution CPU TinyVAE draft from the current video latent. It writes one preview MP4 per update and retires the previous file. Chunk End publishes the growing MP4 as completed chunks arrive. Both use the `mnodes.h3_preview` event and the `/mnodes/h3/preview` state route, with [`web/h3_preview.js`](web/h3_preview.js) playing files through ComfyUI's `/view` route.

[`minimax/diagnostics.py`](minimax/diagnostics.py) records a bounded history of process RAM, device and allocator stats, and loaded model state at chunk stages. On failure it adds chunk and stage context to the original exception. For an out-of-memory error it logs the recent readings.

## Cache and file lifetime

### Index and reuse

[`media/cache.py`](media/cache.py) owns the disk index at `input/cache/index.json` and resolves a `FileKey` to a filename for codecs, ComfyUI video APIs, and HTTP file serving. Filenames describe their purpose, with a numeric suffix when needed to avoid collisions. The index has three file-related tables.

| Index field | Contents |
| --- | --- |
| `entries` | Completed results keyed by operation, output format, source records, settings, and a content digest when applicable. Each entry stores its filename, request keys, dependencies, size, modification time, and SHA-256. |
| `files` | Allocated temporary files and staging directories. An output being built starts here at its final filename, before any bytes are written. |
| `locks` | Cache files used by active browser preview builds, including the pending output and any indexed source files. |

`MediaCache.build()` validates a matching result before reusing it. It publishes an entry after a producer writes a nonempty file, its inputs still match their original fingerprints, and its output digest is recorded. A source record includes the resolved path, size, modification time, and content hash. In-process locks serialize index updates and duplicate builds. An index update writes and flushes `index.pending` before replacing `index.json`. An interrupted build leaves an indexed temporary path for a later sweep.

[`workflow/cache.py`](workflow/cache.py) supplies request keys that connect an operation to the upcoming graph. Loader and conversion nodes use `loader_files` to register their requests. H3 placements and initial references register requests for media ingestion. [`workflow/inputs.py`](workflow/inputs.py) describes linked values by upstream node type, output slot, and resolved input descriptors. Request keys allow the pre-run sweep to preserve candidates, while the file operation still checks its content and source identity before reuse. Older cache entries continue to resolve through their recorded filenames.

At prompt start, `WorkflowCache` installs the interruption callback and opens a prompt-scoped resource stack. For an MNodes graph it collects request keys and referenced file paths, then calls `cleanup()`. Cleanup keeps valid requested entries and their dependencies, explicitly referenced files, and files protected by active previews. It removes obsolete indexed entries and temporary files. Untracked files are left alone. Failed deletions, such as files held open by a Windows player, can be retried later. Removing a previously reusable or referenced entry can advance the cache revision, which file-producing nodes use in their ComfyUI fingerprints. The provider coordinates file lifetime through prompt events. ComfyUI still owns ordinary node-output caching.

### File inventory

| Files or directories | Purpose and lifetime |
| --- | --- |
| `source-video.mkv`, `edited-source-video.mkv` | Downloaded or ingested source and processed trim, resize, or track selection. Reusable when the next graph requests them and validation succeeds. |
| `source-video-first-frame.png`, `source-video-last-frame.png` | Boundary images used by loader outputs and matching thumbnails. |
| `source-image.png`, `edited-source-image.png`, `source-image-preview.png` | Ingested image, processed image, and browser format conversion. |
| `tensor-batch-video.mkv` | Reusable output from Tensor Batch to Video. |
| `source-audio.wav`, `edited-source-audio.wav`, `source-mask.png`, `source-mask.mkv` | Ingested and trimmed audio, static masks, and temporal masks. |
| `encoded-source-video.mkv`, `encoder-log.log`, `video-download/` | Encoder staging, diagnostics, and yt-dlp download fragments. Successful yt-dlp downloads remove their staging directory after moving the finished file. |
| `decoded-chunk.mkv`, `movie.mp4` | H3 working clips and the growing movie. The loop retires working clips once it no longer needs them. The assembled movie remains a cache file until exported. |
| `image-reference.png`, `video-reference.mkv`, `audio-reference.wav`, `mask-reference.mkv` | Run-only files for references supplied as tensors from inside H3. |
| `draft-preview.mp4` | TinyVAE draft. A new preview schedules retirement of the previous draft. |
| `index.json`, `index.pending` | Current cache index and its temporary atomic replacement. |

## Development checks

Run the relevant existing tests from the MNodes folder. Use ComfyUI's Python environment for the Python tests and Node.js for the browser helper tests. The commands below run both suites from PowerShell.

```powershell
python -m unittest discover -s tests -v
Get-ChildItem tests/test_*.mjs | ForEach-Object { node $_.FullName }
```

The test suites use local fixtures, CPU tensors, and browser stubs. They run without starting ComfyUI, downloading models or media, or running a GPU generation.
