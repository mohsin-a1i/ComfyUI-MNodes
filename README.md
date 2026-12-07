# ComfyUI MNodes

File-backed media loaders and chunked MiniMax H3 video generation for ComfyUI. Video and audio stay on disk; H3 decodes only the current chunk. Load Image and video boundary frames also return file references.

## Installation

1. Put this folder in `ComfyUI/custom_nodes/ComfyUI-MNodes`.
2. Use the Python environment that runs ComfyUI to install `requirements.txt`. The remaining Python dependencies come from ComfyUI.
3. Restart ComfyUI and reload the frontend.

Requires a current ComfyUI with the V3 node API and native MiniMax H3 nodes. The pack uses FFmpeg through `imageio-ffmpeg`. Windows URL downloads use `bin/yt-dlp.exe`; other platforms need `yt-dlp` on PATH. H3 previews require `models/vae_approx/taeh3.safetensors`, alongside the models required by native H3.

## Nodes

| Node | Purpose | Outputs |
| --- | --- | --- |
| MNodes Load Video | Load a local video, URL, native VIDEO, or IMAGE batch; trim, crop, and format | VIDEO, MN_AUDIO, first/last MN_IMAGE, frame_count, width, height |
| MNodes Load Image | Load or paste/upload an image; crop and format | MN_IMAGE, width, height |
| MNodes Load Audio | Select, preview, and trim audio from a local file or connected media | MN_AUDIO, duration |
| MNodes Image to Tensor | Decode a file-backed image or video frame for a native ComfyUI node | IMAGE |
| H3 Place Video | Put video on the generation timeline | H3_PLACEMENTS |
| H3 Place Image | Place an image or the first frame of a file-backed video selection | H3_PLACEMENTS |
| H3 Place Audio | Put audio on the timeline | H3_PLACEMENTS |
| H3 Place Video for Outpainting | Encode the source separately and add editable latent borders | H3_PLACEMENTS, width, height |
| H3 Chunk Start | Open the loop and read the current reference windows | Previous clip, first sampled frame, sampling length, IMAGE/AUDIO references |
| MNodes Trim Video | Select a range from a local file-backed video | File-backed VIDEO clip |
| H3 Apply Placements | Apply a placement chain to the current chunk | CONDITIONING and LATENT |
| H3 Restore Protected Latent | Restore protected video and audio between samplers | LATENT |
| H3 Chunk Latent | Prepare the upscale input and protect audio during sampling | LATENT, MODEL |
| H3 Write Chunk Video | Save one decoded chunk for trimming and reuse in the loop | File-backed VIDEO |
| H3 TinyVAE Preview | Show live drafts from the connected sampler | MODEL, LATENT |
| H3 Chunk End | Preview and stitch each clip, then hand references to the next chunk | Assembled VIDEO |

Use `input/...` or `output/...` filenames in source fields. Image uploads go to `input/image`. Source and cookie fields offer autocomplete. Load Video also accepts HTTP(S) URLs and an optional Netscape cookie file.

Remote previews use direct browser playback or [HLS.js](https://github.com/video-dev/hls.js). MNodes prefers renditions with audio, then the highest resolution up to 720p or the smallest available above it. Direct previews can play separate video and audio tracks in sync. YouTube playback streams through ComfyUI so the browser can fetch its playlist and segments from the same origin. Other HLS hosts must allow browser requests. Playback writes no video file.

Load Video shows native `video_source` and `audio_source` dropdowns when it finds multiple choices for that media type. The choices control the workflow outputs. First and last frame previews use the selected video with the requested crop, size, and format. The main playback preview keeps its own priority.

Image/video `megapixels` targets final pixel count in millions; 0 preserves the selected crop's scale. `format` offers `none`, `minimax`, and `qwen image 2.1`. The model formats align dimensions to multiples of 32; MiniMax video also uses 24 FPS. The main preview shows the original aspect ratio, with a crop overlay and final output resolution. First/last thumbnails show processed output frames.

## Timing and placements

Load Video's frame widgets and all placement `start_frame` inputs count from **1**. Frame 1 is the first frame. Video frame numbers use the format's FPS: 24 for MiniMax, otherwise source FPS. Trim times accept seconds, `MM:SS.mmm`, or `HH:MM:SS.mmm`. The end time is an exclusive boundary; `end_frame` identifies the last included frame. An end time of 0 is not a shortcut for the source end.

Placement modes:

- **Guide:** adds conditioning.
- **Regenerate:** initializes the latent with the media and leaves it editable.
- **Protect:** initializes the latent and protects it during sampling.

An optional image/video mask overrides mode: white regenerates, black protects. A single mask frame broadcasts. Temporal masks must cover the placed media. Protected images must start at frame 1, 18, 35, and so on. Video placements do not place audio; use H3 Place Audio separately.

Placements center-crop source dimensions down to multiples of 32. Outpainting padding must also be multiples of 32. Connect the outpainting node's width and height to MiniMax H3 Reference to Video so the source latent fits without resizing.

## Generation

**Image editing** (`image-minimax`). Load or paste an image into **MNodes Load Image** and describe the edit in **MiniMax H3 Image Conditioning**, referring to the source as `<Picture 1>`. **MNodes Image to Tensor** supplies the reference pixels. The loader defaults to 1 megapixel and aligns the output canvas to the MiniMax grid.

**Draft workflow** (`video-minimax`). Set width and height directly on MiniMax H3 Reference to Video. Native model and LoRA loaders feed Ref2VA, SamplerCustom, and the VAE decoders. H3 Chunk End returns the assembled 24 FPS video to native Save Video.


**Trim a video reference.** Frame 1 is the first frame and -1 is the last, using the source's frame rate. The `clip` output carries a window into the original file. The window includes audio when present.

**Split and carry references.** Connect loader outputs to H3 Chunk Start. It splits video and audio sources at their positions on the full timeline. Its reference outputs feed native Ref2VA. A reference connected to H3 Chunk End replaces the matching Start reference for the next iteration. End references read from the beginning of the supplied clip. The draft connects the loaded image to Start's `ref_image_0` and a one-frame selection from the emitted clip to End's `ref_image_0`.

**Apply timeline placements.** Chain the Place nodes into **H3 Apply Placements** after native Ref2VA. Their inputs can come from loaders or an interim video selection. Placement starts are 1-based on the entire movie. Each iteration reads the portion that intersects its window.

**Split sampling.** Feed the original H3 latent and the first sampler's `output` into **H3 Restore Protected Latent**. The second sampler receives its output and the remaining sigmas with Add Noise off.

**Refinement workflow** (`video-minimax-refinement`). Select the saved draft in **MNodes Load Video** and connect its frame count to H3 Chunk Start. To preserve the draft soundtrack, connect the loader's **audio** output through **Audio to Tensor** to **Concatenate Video** after Chunk End. Set the target dimensions on native **MiniMax H3 Latent Upscale With Model**. The saved graph loads the Dasiwa v5xs pruned INT8 ConvRot Ref2VA checkpoint and applies native H3 sigma shift and 12 steps at 0.30 denoise to the upscaled draft. Set denoise in **Basic Scheduler** to control how much the model redraws. H3 Chunk Latent uses `models/model_patches/minimax-h3/silence_audio_124f.safetensors` to keep the audio latent silent while sampling.

**Live preview.** Connect the model and latent through **H3 TinyVAE Preview** immediately before the sampler you want to watch. The node shows live drafts using `models/vae_approx/taeh3.safetensors`. In `video-minimax`, it previews the Turbo pass. Both video workflows play the growing movie on **H3 Chunk End**.

**Partial export.** If the prompt ends early after Chunk End has accepted at least one clip, it stitches those clips into `output/video/MNodes-partial_*.mp4` and shows the saved video on Chunk End. Each clip keeps the trim already applied in the workflow.

**Video outpainting.** Use Load Video's MiniMax format to match H3's 24 FPS timeline. The loader sets the total frame count, H3 Place Video for Outpainting supplies the padded dimensions, and H3 Chunk Start sets each sampling length.

For a prompt-based draft, bypass H3 Place Video for Outpainting and disconnect its width and height links and Load Video's frame count link. Set those values on MiniMax H3 Reference to Video and H3 Chunk Start. Image conditioning, image placement, and the LoRA loaders can be enabled individually.

**Optional overlap.** Enable the **Chunk overlap** group to use the previous chunk's last 22 frames as both a **Guide** and a **Protect** placement. **Overlap start frame (from end)** also supplies the sampling window offset. Chunk End skips the repeated prefix when stitching. Bypass the group to render contiguous chunks, as in the saved draft. With a 22-frame overlap, use a chunk size of at least 56.

H3 uses 24 FPS and generation lengths of `5 + 17k` frames. For a 12-second timeline, use 288 frames. Short video reference windows repeat their last frame when the model grid requires padding. Later chunks omit references whose media has ended.

RAM use is bounded by the current generation chunk, including its VAE encode/decode. Native upstream operations that materialize an entire video batch still require RAM for that batch. MNodes spools such inputs to disk and releases consumed producer caches before sampling, while retaining inputs needed by other consumers.

Generated movies remain temporary in `input/cache` until saved. Success, Stop, and failure leave working files intact. Before the next MNodes workflow, only media reusable by that workflow is retained; generation data is discarded. See [CACHE.md](CACHE.md).

## Development checks

From this folder, using ComfyUI's Python environment:

```powershell
python -m unittest discover -s tests -v
Get-ChildItem tests/test_*.mjs | ForEach-Object { node $_.FullName }
```

Tests use small temporary media and CPU tensors. They do not run GPU generation or control the browser. [ARCHITECTURE.md](ARCHITECTURE.md) describes the module boundaries and data flow.
