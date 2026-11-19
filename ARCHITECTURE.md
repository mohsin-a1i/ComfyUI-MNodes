# Architecture

MNodes provides media loaders, H3 placements, and chunked H3 generation and refinement. The media package has no nodes.

## Package boundaries

| Package | Responsibility |
| --- | --- |
| `video`, `audio`, `image` | Loader schemas and execution; delegate file work to `media` |
| `media` | File resolution, ingestion, downloads, crop/resize, bounded reads, FFmpeg, cache, and preview HTTP routes |
| `workflow/cache.py` | Match upcoming graph inputs to reusable media, run startup cleanup, and scope loader reuse signatures |
| `workflow/inputs.py` | Describe linked graph inputs and release consumed tensor producers after ingestion |
| `minimax/nodes.py` | Placement schemas and expansion into model preparation plus rendering |
| `minimax/timeline.py` | Immutable placement/run values and chunk planning |
| `minimax/latent.py` | Build chunk-local video/audio latents, masks, guides, and outpainting regions |
| `minimax/engine.py` | Native conditioning, sampling, decoding, inter-chunk cleanup, and assembly |
| `minimax/chunk_nodes.py`, `workflow/loops.py` | Reference windows, latent preparation, preview and assembly around the visible native graph |
| `minimax/hyperflow.py` | IC adapter and HyperFlow model patches and schedule |
| `minimax/preview.py`, `diagnostics.py` | Live playback/TinyVAE drafts and memory readings on normal ComfyUI errors |
| `web/shared` | Shared crop editor, playback/trim controls, autocomplete, timing, and preview layout |
| `web/*.js` | Per-node frontend wiring and the existing inline LoRA widget |
| `tests` | Small cache, geometry, timing, media, and H3 regression checks |

Native ComfyUI widgets provide inputs. Existing preview overlays, autocomplete, timestamp editing, and inline LoRA rows extend them where needed. No parallel model loader or sampler implementation is maintained.

## Node interfaces

| Node | Inputs | Outputs |
| --- | --- | --- |
| Load Video | `source` STRING/VIDEO/IMAGE batch; trim times; normalized crop; cookies file; megapixels; format | VIDEO, MN_AUDIO, MN_IMAGE first/last, INT frame_count/width/height |
| Load Audio | `source` STRING/AUDIO/VIDEO/MN_AUDIO; trim times; audio_stream | MN_AUDIO, FLOAT duration |
| Load Image | `source` STRING/IMAGE/MN_IMAGE; normalized crop; megapixels; format | MN_IMAGE, INT width/height |
| H3 Place Video | VIDEO/IMAGE batch/STRING; start_frame; mode; optional MASK/VIDEO/MN_IMAGE/STRING mask and prior placements | H3_PLACEMENTS |
| H3 Place Image | IMAGE/MN_IMAGE/STRING; start_frame; mode; optional MASK/MN_IMAGE/STRING mask and prior placements | H3_PLACEMENTS |
| H3 Place Audio | AUDIO/MN_AUDIO/VIDEO/STRING; start_frame; mode; optional prior placements | H3_PLACEMENTS |
| H3 Place Video for Outpainting | VIDEO/STRING; start_frame; left/top/right/bottom; optional prior placements | H3_PLACEMENTS, INT width/height |
| H3 Chunked Ref2VA | MODEL, CLIP, video/audio VAE, prompt, canvas, SAMPLER, SIGMAS, seed, CFG, frame_count, chunk/overlap, LoRAs, optional placements and reference slots | VIDEO |
| H3 Draft Chunk Start | Frame count, canvas, chunk length and overlap, optional references | H3_CHUNK, INT width/height/length, IMAGE and AUDIO reference windows |
| H3 Refinement Chunk Start | Draft VIDEO, chunk length and overlap, longest side | H3_CHUNK, INT upscale width/height and chunk length, draft window as IMAGE |
| H3 Chunk Latent | H3_CHUNK, native CONDITIONING and MODEL; draft generation also takes LATENT, VAEs, and optional H3_PLACEMENTS | CONDITIONING, LATENT, MODEL with preview hook |
| H3 Chunk End | H3_CHUNK, decoded IMAGE batch, optional AUDIO and sampled LATENT | Assembled VIDEO and live preview |
| H3 HyperFlow Model Patch | MODEL and the Open-H3 IC adapter/schedule settings | MODEL, SIGMAS |

`video-minimax` wires native Ref2VA, sampling, and decoding between these helpers. Native model and LoRA loaders remain upstream and are reused between chunks. Guide placement is applied within H3 Chunk Latent because each guide needs the current chunk's frame offsets.

Both start nodes use the same chunk loop. The refinement start derives the frame count and aspect ratio from the draft. The native Ref2VA node encodes the current draft window once. H3 Chunk Latent reuses the encoded reference as the starting latent for the visible native upscaler, adds the published silence latent, and protects the audio stream during native sampling. H3 Chunk End copies the original draft audio while assembling the refined video. The native If/Else Switch runs the refinement branch only when selected.

Older workflows can still load H3 Chunked Ref2VA and the original H3 Chunk Start.

## Data formats and coordinates

- VIDEO is native `InputImpl.VideoFromFile`, including any active trim window. No hidden video subtype is used.
- MN_IMAGE and MN_AUDIO carry `MediaRef(kind, path)` from `media/types.py`: an immutable kind and absolute filename. The cache index owns fingerprints, dependencies, and reuse metadata.
- Incoming IMAGE is `[frames, height, width, channels]`; MASK is `[frames, height, width]` or a single `[height, width]` mask; AUDIO is a waveform `[1, channels, samples]` and sample rate. Ingestion writes content-keyed files, shared by identical inputs.
- H3_PLACEMENTS is an immutable ordered tuple of file-backed placements. Each records media, mode/mask, start, duration, and source crop. It contains no decoded video batch.
- Public frame controls count from 1. Python timeline intervals and seek calculations are zero-based with exclusive ends. Convert once at the node boundary.
- Trim timestamps refer to the source. Video frame controls/readouts use selected-format FPS. The end-frame widget is inclusive; the stored end timestamp is exclusive. Zero never means “to the end.”

## Media processing and previews

Apply the user crop, resize preserving pixel proportions, then center-crop to the selected grid. Megapixels targets the final area. Both model formats use a 32-pixel grid; MiniMax video uses 24 FPS. Format none has no grid. Unchanged media uses its original file.

The media package owns decoding and file creation. FFmpeg handles image transformations and boundary PNGs; PyAV handles metadata and bounded video reads. Known FFV1 intermediates are frame-counted by packets without decoding pixels. Video/audio tensor ingestion writes bounded blocks; consumers read only the requested window. Matching dimensions skip interpolation.

The crop editor shows original media fitted to the node width without padding, with a final-resolution label overlaid. One canonical PNG per video boundary is shared by the thumbnail and graph output. Extraction seeks to the first frame or a short final tail with the output frame-rate phase. One preview decoder runs at a time; superseded/disconnected requests cancel decoding. Moving one trim edge updates only its corresponding thumbnail.

## H3 execution

1. Normalize inputs to file-backed media and build the timeline. Round canvas dimensions to the nearest multiple of 32, ties upward, minimum 32.
2. Prepare model LoRAs in order through visible native loaders. ComfyUI caches that preparation independently of the run's seed, prompt, and media.
3. For each chunk, read the matching global reference windows for native Ref2VA conditioning. Short references are omitted once they cover no newly emitted frames; paired audio cannot outlast its video.
4. Build chunk-local placement plates and VAE latents. Guide adds conditioning; Regenerate and Protect initialize the latent. A connected mask overrides mode. Black protects and white regenerates. Mask reduction keeps a latent token protected only when all contributing pixels/frames are protected. Conflicting protected placements are rejected.
5. For outpainting, center-crop the source down to multiples of 32, encode only source pixels, then insert its latent into the larger zero-filled canvas. Protect that region and leave the latent border editable. No padded-video or mask cache file is created.
6. Restore and protect the preceding chunk's video latent overlap. Add guides using chunk-local positions; continuous video guides include the overlap to retain timing context. Reference/guide encoding remains per chunk.
7. Sample using native ComfyUI interfaces and the supplied sigmas/CFG. The workflow uses zero initial noise for the draft and random noise for IC refinement. Stochastic samplers may add noise internally. Decode only this chunk, save its newly emitted frames/audio, and write the overlap needed by the next chunk.
8. Release chunk tensors. Between chunks, use native AIMDO runtime cleanup when enabled; normal model management controls weight residency. Assemble the saved segments into a temporary MP4 and return a file-backed VIDEO. Native Save Video publishes permanent output.

At 24 FPS, 288 requested frames with 124-frame chunks and 22-frame overlaps use input intervals `[0,124)`, `[102,226)`, `[204,294)` and emit `[0,124)`, `[124,226)`, `[226,288)`. Only final alignment padding is discarded; each requested frame is emitted once.

The live preview combines completed-chunk playback copies with two alternating reduced-resolution CPU TinyVAE drafts. Memory diagnostics record stage boundaries, add chunk/stage context to failures, and log recent readings on OOM. They preserve ComfyUI's original exception and create no diagnostic files.

## File lifetime

All temporary files are flat in `ComfyUI/input/cache`; `index.json` records reusable results and workspaces. No generation data is reused across runs. Files remain after success, failure, or Stop. Only startup of the next workflow containing MNodes removes files that cannot be reused by that workflow. Active writers and explicitly selected cache sources are preserved. Files held open by Windows are retried on a later sweep. See [CACHE.md](CACHE.md) for the file inventory.
