# ComfyUI MNodes

MNodes is a ComfyUI node pack for efficient, file-backed workflows on low-VRAM systems. It keeps source media and intermediate clips on disk, reads the frames or samples a stage needs, and converts to native ComfyUI tensors at the point of use. You can use the video, image, and audio nodes with any compatible workflow. MiniMax H3 adds a model-specific integration for chunked video generation, refinement, and outpainting.

## Install

1. Put this folder in `ComfyUI/custom_nodes/ComfyUI-MNodes`.
2. From the MNodes folder, run `python -m pip install -r requirements.txt` using the Python environment that runs ComfyUI.
3. Restart ComfyUI to load the nodes, then refresh the browser.

The pack uses ComfyUI's V3 node API and imports native MiniMax H3 code at startup. FFmpeg comes from `imageio-ffmpeg`. For URL sources, Windows can use the bundled `bin/yt-dlp.exe`. On other platforms, install `yt-dlp` on your PATH. H3 sampling needs the models for your native H3 workflow, and the optional TinyVAE preview uses `models/vae_approx/taeh3.safetensors`.

## File-backed media nodes

| Node | What it does |
| --- | --- |
| MNodes Load Video | Accepts a local file, HTTP(S) URL, native `VIDEO`, or `IMAGE` batch. Select tracks, trim, crop, and resize. Returns file-backed `VIDEO`, audio when present, first and last frame images, frame count, and dimensions. |
| MNodes Trim Video | Selects a frame range from a file-backed video, including its audio. The result points to a range in the same file. |
| MNodes Load Image | Loads a file, pasted or uploaded image, native `IMAGE`, or `MN_IMAGE`. Returns a file-backed `MN_IMAGE` and its dimensions after crop and resize. |
| MNodes Load Audio | Selects an audio stream from a file or connected media and trims it. Returns file-backed `MN_AUDIO` and duration. |
| Image to Tensor and Tensor to Image | Convert between `MN_IMAGE` and native `IMAGE`. |
| Audio to Tensor | Decodes `MN_AUDIO` into native `AUDIO`. |
| Video to Tensor Batch and Tensor Batch to Video | Convert between `VIDEO` and native frames with optional audio. Trim a long video before decoding it to limit the batch size. |

Use `input/...` or `output/...` paths in source fields. Image paste and upload save to `input/image/`. The loaders provide previews and path autocomplete. Load Video streams remote playback in the browser and downloads media when the workflow runs. Its optional cookie field accepts a Netscape cookie file.

Trim times accept seconds, `MM:SS.mmm`, or `HH:MM:SS.mmm`. The end time is exclusive. Video frame controls start at 1, and `-1` selects the last frame in **MNodes Trim Video**. Image and video loaders use `megapixels` to target the output area. A value of `0` keeps the crop at its current scale. The `minimax` and `qwen image 2.1` formats align dimensions to multiples of 32, and `minimax` also brings video to 24 FPS.

## Keep media on disk across the graph

- To use a video's first or last frame in an image workflow, connect that output from **MNodes Load Video** to **Image to Tensor**, then connect the resulting `IMAGE` to the node that needs pixels.
- To work on a short clip, connect **MNodes Trim Video** before **Video to Tensor Batch**. Use **Tensor Batch to Video** to put the processed frames and optional audio back into a file-backed `VIDEO`.
- To keep a soundtrack on disk until export, pass the `MN_AUDIO` from a loader through **Audio to Tensor** where a native node needs a waveform.

File-backed handoffs reduce how much media stays in memory between stages. Each tensor-only step still needs memory for the window or batch it consumes, and model weights, sampling, and VAE work still determine peak VRAM. Working media lives under `input/cache/` by default. Save outputs you want to keep in the ComfyUI output directory. [Cache lifecycle](ARCHITECTURE.md#cache-and-file-lifetime)

## MiniMax H3

- **Generate in chunks.** Wire **H3 Chunk Start** through native MiniMax H3 Reference to Video, sampling, and VAE decoding to **H3 Chunk End**. Set the total frame count and choose a chunk length of `5 + 17k` frames at 24 FPS. Chunk End assembles the movie and returns a `VIDEO` for native **Save Video**.
- **Place media on the timeline.** Chain **H3 Place Image**, **H3 Place Video**, **H3 Place Audio**, or **H3 Place Video for Outpainting** into **H3 Apply Placements** after native conditioning. Guide adds conditioning. Regenerate initializes an editable region. Protect initializes a region and keeps it fixed during sampling. The outpainting node supplies the padded canvas dimensions to the native conditioning node.
- **Refine or preview.** **H3 Chunk Latent** prepares an encoded draft window for native latent upscaling and sampling. **H3 TinyVAE Preview** shows a CPU-decoded draft during sampling. **H3 Chunk End** shows the growing movie and can export a partial MP4 after at least one clip has been appended.

For node contracts, execution flow, cache behavior, and development checks, see [ARCHITECTURE.md](ARCHITECTURE.md).
