# Architecture

MNodes provides media loaders, H3 placements, and chunked H3 generation and refinement. The media package has no nodes.

## Package boundaries

| Package | Responsibility |
| --- | --- |
| `video`, `image` | Loader schemas and execution through `media` |
| `media` | File resolution, ingestion, downloads, crop/resize, bounded reads, FFmpeg, cache, and preview HTTP routes |
| `workflow/cache.py` | Match upcoming graph inputs to reusable media, run startup cleanup, and scope loader reuse signatures |
| `workflow/inputs.py` | Describe linked graph inputs and release consumed tensor producers after ingestion |
| `minimax/nodes.py` | Placement schemas and file-backed media adapters |
| `minimax/timeline.py` | Immutable placement/run values and chunk planning |
| `minimax/latent.py` | Build chunk-local video/audio latents, masks, guides, and outpainting regions |
| `minimax/engine.py` | Read the current draft's reference windows |
| `minimax/chunk_nodes.py`, `workflow/loops.py` | Reference windows, latent preparation, loop state, and assembly around the visible native graph |
| `minimax/hyperflow.py` | IC adapter and HyperFlow model patches and schedule |
| `minimax/preview.py`, `diagnostics.py` | Live playback/TinyVAE drafts and memory readings on normal ComfyUI errors |
| `web/shared` | Shared crop editor, playback/trim controls, autocomplete, timing, and preview layout |
| `web/*.js` | Per-node frontend wiring |
| `tests` | Small cache, geometry, timing, media, and H3 regression checks |

Native ComfyUI widgets provide inputs. Preview overlays, autocomplete, and timestamp editing extend the loader controls. The H3 workflows use native model loaders, LoRA loaders, and samplers.

## Node interfaces

| Node | Inputs | Outputs |
| --- | --- | --- |
| Load Video | `source` STRING/VIDEO/IMAGE batch; trim times; normalized crop; cookies file; megapixels; format | VIDEO, MN_AUDIO, MN_IMAGE first/last, INT frame_count/width/height |
| Load Image | `source` STRING/IMAGE/MN_IMAGE; normalized crop; megapixels; format | MN_IMAGE, INT width/height |
| H3 Place Video | VIDEO/IMAGE batch/STRING; start_frame; mode; optional prior placements; optional MASK/VIDEO/MN_IMAGE/STRING mask | H3_PLACEMENTS |
| H3 Place Image | IMAGE/MN_IMAGE/VIDEO/STRING; start_frame; mode; optional prior placements and mask | H3_PLACEMENTS |
| H3 Place Audio | AUDIO/MN_AUDIO/VIDEO/STRING; start_frame; mode; optional prior placements | H3_PLACEMENTS |
| H3 Place Video for Outpainting | VIDEO/STRING; start_frame; left/top/right/bottom; optional prior placements | H3_PLACEMENTS, INT width/height |
| H3 Chunk Start | Frame count, chunk length, optional window offset and initial references | Previous file-backed VIDEO, first sampled frame, sampling length, IMAGE and AUDIO reference windows |
| MNodes Trim Video | File-backed VIDEO or filename, signed start_frame and frame_count | File-backed VIDEO clip |
| H3 Apply Placements | Native CONDITIONING and LATENT, H3_PLACEMENTS, relevant VAEs | CONDITIONING, LATENT |
| H3 Chunk Latent | Refinement CONDITIONING and MODEL | LATENT, MODEL with audio protection |
| H3 Write Chunk Video | Decoded IMAGE batch, optional chunk AUDIO or timeline MN_AUDIO | File-backed VIDEO |
| H3 TinyVAE Preview | Positive CONDITIONING | CONDITIONING with a sampler preview hook |
| H3 Chunk End | File-backed VIDEO and optional next-iteration references | Assembled VIDEO and progressive playback |
| H3 HyperFlow Model Patch | MODEL and the Open-H3 IC adapter/schedule settings | MODEL, SIGMAS |

`video-minimax` wires native Ref2VA into H3 Apply Placements and then the native sampler and decoders. Apply Placements intersects the placement chain with the current window and converts absolute positions to chunk-local offsets. Masked or unaligned placements can use a pixel buffer for the active chunk.

Draft and refinement share Chunk Start and Chunk End. Chunk End provides the exact clip it stitched as the next iteration's `previous_chunk`. The draft canvas is set on native Ref2VA and the refinement canvas on the native latent upscaler. Refinement takes its frame count from Load Video. H3 Chunk Latent reuses Ref2VA's encoded draft window and protects a silence latent during sampling. H3 Write Chunk Video reads the matching draft audio window.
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

The crop editor shows original media fitted to the node width without padding, with a final-resolution label overlaid. One canonical PNG per video boundary is shared by the thumbnail and graph output. Extraction seeks to the first frame or a short final tail with the output frame-rate phase. One preview decoder runs at a time; superseded/disconnected requests cancel decoding. Moving one trim edge updates only its corresponding thumbnail.

## H3 execution

1. Normalize inputs to file-backed media and build the timeline.
2. Prepare model LoRAs in order through visible native loaders. ComfyUI caches that preparation independently of the run's seed, prompt, and media.
3. Chunk Start reads matching timeline spans for native Ref2VA. References handed over by Chunk End override the matching initial slots and are read from their own start. Short timeline references stop once they cover no new frames, and paired audio cannot outlast its video.
4. Build chunk-local placement plates and VAE latents. Guide adds conditioning; Regenerate and Protect initialize the latent. A connected mask overrides mode. Black protects and white regenerates. Mask reduction keeps a latent token protected only when all contributing pixels/frames are protected. Conflicting protected placements are rejected.
5. For outpainting, center-crop the source down to multiples of 32, encode only source pixels, then insert its latent into the larger zero-filled canvas. Protect that region and leave the latent border editable. No padded-video or mask cache file is created.
6. Select individual frames or ranges directly from the previous chunk's VIDEO. Use the image batch for Ref2VA or place the file-backed selection as a guide, initialization, or protected latent.
7. Sample and decode the active chunk using native ComfyUI nodes. H3 Write Chunk Video saves the decoded window once. MNodes Trim Video returns a selection of that file.
8. Chunk End records the selected clip, publishes playback, and repeats until the requested frame count. The draft's **Chunk overlap** group uses native bypass to pass through the original start frame, placements, and rendered clip. Enable the group to apply the previous tail and trim the new footage. Refinement uses contiguous chunks. Native Save Video publishes the finished movie. On early prompt end, Chunk End uses the same assembly path for its recorded clips and saves a partial MP4 in `output/video`.

H3 TinyVAE Preview attaches to the sampler's positive conditioning. Chunk End plays completed clips and alternating reduced-resolution CPU TinyVAE drafts during sampling. Once assembled, the preview switches to the full movie. Memory diagnostics record stage boundaries, add chunk/stage context to failures, and log recent readings on OOM. They preserve ComfyUI's original exception and create no diagnostic files.

## File lifetime

All temporary files are flat in `ComfyUI/input/cache`; `index.json` records reusable results and workspaces. No generation data is reused across runs. Files remain after success, failure, or Stop. Only startup of the next workflow containing MNodes removes files that cannot be reused by that workflow. Active writers and explicitly selected cache sources are preserved. Files held open by Windows are retried on a later sweep. See [CACHE.md](CACHE.md) for the file inventory.
