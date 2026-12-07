# Architecture

MNodes provides media loaders, H3 placements, and chunked H3 generation and refinement. The media package has no nodes.

## Repository layout

| Path | What lives there |
| --- | --- |
| `__init__.py` | ComfyUI entry point. Registers nodes, HTTP routes, the workflow cache provider, and the `web/` directory. |
| `requirements.txt` | Python dependencies for the node pack. |
| `audio/nodes.py` | Load Audio node schema and execution. |
| `image/nodes.py` | Load Image and Image to Tensor node schemas and execution. |
| `video/nodes.py`, `video/reference.py` | Load Video and Trim Video nodes. Trim Video returns a file-backed selection of the source. |
| `bin/yt-dlp.exe` | Bundled Windows downloader. FFmpeg comes from the `imageio-ffmpeg` dependency. |
| `tests/` | Python backend tests and JavaScript frontend tests. `support.py` sets up the Python test environment and isolated media fixtures. |
| `README.md`, `ARCHITECTURE.md`, `CACHE.md` | Setup and workflow usage, code organization and execution, and cache files and lifetime. |

### Media and workflow

| Path | What lives there |
| --- | --- |
| `media/audio.py`, `media/image.py`, `media/video.py` | Loader processing for each media type. Video also owns source inspection and boundary-frame extraction. |
| `media/paths.py`, `media/types.py` | Source path resolution, file suggestions, and file-backed media references. |
| `media/ingest.py`, `media/windows.py` | Convert incoming media to file-backed formats and read only the requested image, frame, or audio windows. |
| `media/geometry.py`, `media/operations.py` | Crop and resize calculations, format alignment, and tensor resizing. |
| `media/cache.py` | File allocation, key-to-path lookup, index updates, and deletion. See [CACHE.md](CACHE.md). |
| `media/downloads.py`, `media/preview_stream.py` | Remote stream inspection, track selection, workflow downloads, and the HLS preview proxy. |
| `media/ffmpeg.py`, `media/processes.py` | FFmpeg command construction and cancellable media subprocesses. |
| `media/routes.py` | HTTP endpoints for loader metadata, path suggestions, geometry, and previews. |
| `media/generation.py` | Encode H3 working chunks and preview drafts, assemble the movie, and restore protected audio samples. |
| `workflow/cache.py` | Determine which files the upcoming graph can reuse and trigger cleanup before execution. |
| `workflow/inputs.py`, `workflow/loops.py` | Resolve linked inputs, release consumed tensors, and repeat the graph between H3 Chunk Start and Chunk End. |

### MiniMax H3

| Path | What lives there |
| --- | --- |
| `minimax/nodes.py`, `minimax/timeline.py` | Placement nodes, placement and timeline records, and chunk window planning. |
| `minimax/engine.py` | Read the image, video, and audio references for the current chunk. |
| `minimax/latent.py` | Compose chunk-local latents, masks, guides, outpainting regions, and the protected-latent handoff. |
| `minimax/chunk_nodes.py` | Chunk Start and End, Apply Placements, latent helpers, and Write Chunk Video. These nodes coordinate native Ref2VA, samplers, and decoders in the workflow. |
| `minimax/preview.py`, `minimax/diagnostics.py` | TinyVAE and completed-video preview state, and memory readings for H3 execution errors. |

### Browser widgets

| Path | What lives there |
| --- | --- |
| `web/audio.js`, `web/image.js`, `web/video.js` | Loader controls and previews. `image.js` also handles clipboard paste and upload. |
| `web/h3_preview.js`, `web/h3_references.js` | H3 playback panels and dynamic reference sockets. |
| `web/shared/crop_selection.js`, `web/shared/resize.js` | Crop overlay, resize settings, and final resolution labels. |
| `web/shared/media_controls.js`, `web/shared/video_timing.js` | Playback buttons, seek and trim controls, timestamps, and frame calculations. |
| `web/shared/preview_layout.js`, `web/shared/frame_previews.js`, `web/shared/preview_audio.js` | Preview sizing, boundary thumbnails, and playback with separate audio. |
| `web/shared/path_autocomplete.js`, `web/shared/text_input.js` | File suggestions and native text widget integration. |
| `web/vendor/` | Bundled HLS.js player and license. |

User workflows, models, inputs, outputs, and `input/cache/` live in the ComfyUI installation alongside `custom_nodes/`.

Native ComfyUI widgets provide inputs. Preview overlays, autocomplete, and timestamp editing extend the loader controls. The H3 workflows use native model loaders, LoRA loaders, and samplers.

## Node interfaces

| Node | Inputs | Outputs |
| --- | --- | --- |
| Load Video | `source` STRING/VIDEO/IMAGE batch; trim times; normalized crop; cookies file; megapixels; format | VIDEO, MN_AUDIO, MN_IMAGE first/last, INT frame_count/width/height |
| Load Image | `source` STRING/IMAGE/MN_IMAGE; normalized crop; megapixels; format | MN_IMAGE, INT width/height |
| Image to Tensor | MN_IMAGE | RGB IMAGE batch of one |
| Tensor to Image | One RGB or RGBA IMAGE | Cached PNG as MN_IMAGE |
| Video to Tensor Batch | VIDEO, including its active trim | IMAGE batch, optional AUDIO, FLOAT fps |
| Tensor Batch to Video | RGB IMAGE batch, FLOAT fps, optional AUDIO | Cached FFV1 MKV as file-backed VIDEO. Audio is trimmed or padded to the video duration. |
| Load Audio | `source` STRING/AUDIO/VIDEO/MN_AUDIO, trim timestamps or seconds, zero-based stream index | MN_AUDIO, FLOAT duration |
| Audio to Tensor | File-backed MN_AUDIO | Native AUDIO waveform, or an empty output for a silent source |
| H3 Place Video | VIDEO/IMAGE batch/STRING; start_frame; mode; optional prior placements; optional MASK/VIDEO/MN_IMAGE/STRING mask | H3_PLACEMENTS |
| H3 Place Image | IMAGE/MN_IMAGE/VIDEO/STRING; start_frame; mode; optional prior placements and mask | H3_PLACEMENTS |
| H3 Place Audio | AUDIO/MN_AUDIO/VIDEO/STRING; start_frame; mode; optional prior placements | H3_PLACEMENTS |
| H3 Place Video for Outpainting | VIDEO/STRING; start_frame; left/top/right/bottom; optional prior placements | H3_PLACEMENTS, INT width/height |
| H3 Chunk Start | Frame count, chunk length, optional window offset and initial references | Previous file-backed VIDEO, first sampled frame, sampling length, IMAGE and AUDIO reference windows |
| MNodes Trim Video | File-backed VIDEO or filename, signed start_frame and frame_count | File-backed VIDEO clip |
| H3 Apply Placements | Native CONDITIONING and LATENT, H3_PLACEMENTS, relevant VAEs | CONDITIONING, LATENT |
| H3 Restore Protected Latent | Original and partially sampled H3 LATENT | LATENT with original protected regions and sampled editable regions |
| H3 Chunk Latent | Refinement CONDITIONING and MODEL | LATENT, MODEL with audio protection |
| H3 Write Chunk Video | Decoded IMAGE batch, optional chunk AUDIO or timeline MN_AUDIO | File-backed VIDEO |
| H3 TinyVAE Preview | MODEL and chunk LATENT | MODEL with a sampler preview hook, LATENT passed through |
| H3 Chunk End | Current chunk IMAGE batch, optional AUDIO or MN_AUDIO beginning at the first frame of that chunk, plus reference inputs for the next Chunk Start | Assembled VIDEO and progressive playback |

`video-minimax` wires native Ref2VA into H3 Apply Placements and then the native sampler and decoders. Apply Placements intersects the placement chain with the current window and converts absolute positions to chunk-local offsets. Masked or unaligned placements can use a pixel buffer for the active chunk.

Draft and refinement share Chunk Start and Chunk End. Chunk End provides the exact clip it stitched as the next iteration's `previous_chunk`. The draft canvas is set on native Ref2VA and the refinement canvas on the native latent upscaler. Refinement takes its frame count from Load Video. H3 Chunk Latent reuses Ref2VA's encoded draft window and protects a silence latent during sampling. The source soundtrack can be attached after stitching with Concatenate Video.

## Data formats and coordinates

- VIDEO is native `InputImpl.VideoFromFile`, including any active trim window. No hidden video subtype is used.
- MN_IMAGE and MN_AUDIO carry `MediaRef(kind, path)` from `media/types.py`: an immutable kind and absolute filename. The cache index owns fingerprints, dependencies, and reuse metadata.
- Incoming IMAGE is `[frames, height, width, channels]`; MASK is `[frames, height, width]` or a single `[height, width]` mask; AUDIO is a waveform `[1, channels, samples]` and sample rate. Ingestion writes content-keyed files, shared by identical inputs.
- The trim node returns a file-backed window into an existing video. An image reference or placement can read its first frame from the same file.
- H3_PLACEMENTS is an ordered chain of file-backed placement records. Each record uses an absolute position on the complete timeline, with a mode and optional mask.
- Public frame controls count from 1. Python timeline intervals and seek calculations are zero-based with exclusive ends. Convert once at the node boundary.
- Trim timestamps refer to the source. Video frame controls/readouts use selected-format FPS. The end-frame widget is inclusive; the stored end timestamp is exclusive. Zero never means “to the end.”

## Media processing and previews

Apply the user crop, resize preserving pixel proportions, then center-crop to the selected grid. Megapixels targets the final area. Both model formats use a 32-pixel grid; MiniMax video uses 24 FPS. Format none has no grid. Unchanged media uses its original file.

The media package owns decoding and file creation. FFmpeg handles image transformations and boundary PNGs; PyAV handles metadata and bounded video reads. Known FFV1 intermediates are frame-counted by packets without decoding pixels. Video/audio tensor ingestion writes bounded blocks; consumers read only the requested window. Matching dimensions skip interpolation.

The crop editor fits the original media within the preview area ComfyUI allocates, preserves its aspect ratio, and overlays the final resolution. One canonical PNG per video boundary is shared by the thumbnail and graph output. Extraction seeks to the first frame or a short final tail with the output frame-rate phase. One preview decoder runs at a time; superseded/disconnected requests cancel decoding. Moving one trim edge updates only its corresponding thumbnail.

## H3 execution

1. Normalize inputs to file-backed media and build the timeline.
2. Prepare model LoRAs in order through visible native loaders. ComfyUI caches that preparation independently of the run's seed, prompt, and media.
3. Chunk Start reads matching timeline spans for native Ref2VA. References handed over by Chunk End override the matching initial slots and are read from their own start. Short timeline references stop once they cover no new frames, and paired audio cannot outlast its video.
4. Build chunk-local placement plates and VAE latents. Guide adds conditioning; Regenerate and Protect initialize the latent. A connected mask overrides mode. Black protects and white regenerates. Mask reduction keeps a latent token protected only when all contributing pixels/frames are protected. Conflicting protected placements are rejected.
5. For outpainting, center-crop the source down to multiples of 32, encode only source pixels, then insert its latent into the larger zero-filled canvas. Protect that region and leave the latent border editable. No padded-video or mask cache file is created.
6. Select individual frames or ranges directly from the previous chunk's VIDEO. Use the image batch for Ref2VA or place the file-backed selection as a guide, initialization, or protected latent.
7. Sample and decode the active chunk using native ComfyUI nodes. Chunk End drops decoder padding and encodes the supplied frames and chunk audio as a run-only working clip. A full source soundtrack can be attached to the assembled VIDEO at export, as in the panorama workflow.
8. Chunk End stitches the new frames, publishes playback, and repeats until the requested frame count. Enable the draft's **Chunk overlap** group to sample with the previous tail and use it as guide and protected context. Chunk End skips that prefix during stitching. Bypassing the group restores contiguous chunks. Native Save Video publishes the finished movie. On early prompt end, Chunk End uses the same assembly path for its recorded clips and saves a partial MP4 in `output/video`.

H3 TinyVAE Preview wraps the model for the connected sampler and displays the latest reduced-resolution CPU TinyVAE draft on its own node. The latent passes through and lets the helper follow the current chunk. Chunk End appends each selected range to one growing MP4 for completed playback and final output. Working MKVs stay available for trimming and references until the loop releases them. Memory diagnostics record stage boundaries, add chunk/stage context to failures, and log recent readings on OOM. They preserve ComfyUI's original exception and create no diagnostic files.

## File lifetime

The media adapter maps file keys to paths in `ComfyUI/input/cache/index.json`. It registers temporary files before writing and passes paths to codecs and native ComfyUI APIs. Workflow startup removes indexed temporary files and obsolete reusable results. H3 releases decoded chunks as it finishes using them. Files held open by Windows are retried on a later sweep. See [CACHE.md](CACHE.md) for the file inventory.
