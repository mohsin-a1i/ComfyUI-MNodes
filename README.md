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
| MNodes Load Audio | Load audio or a video's audio track and trim it | MN_AUDIO, duration |
| MNodes Load Image | Load or paste/upload an image; crop and format | MN_IMAGE, width, height |
| H3 Place Video | Put video on the generation timeline | H3_PLACEMENTS |
| H3 Place Image | Put one image on the timeline | H3_PLACEMENTS |
| H3 Place Audio | Put audio on the timeline | H3_PLACEMENTS |
| H3 Place Video for Outpainting | Encode the source separately and add editable latent borders | H3_PLACEMENTS, width, height |
| H3 Draft Chunk Start | Plan the draft and read the current reference windows | Chunk state, dimensions, length, IMAGE and AUDIO reference slots |
| H3 Refinement Chunk Start | Read the current window from a draft video and set the upscale canvas | Chunk state, dimensions, length, draft frames as IMAGE |
| H3 Chunk Latent | Apply placements and overlap, or prepare the IC upscale input | CONDITIONING, LATENT, MODEL with live preview hook |
| H3 Chunk End | Save decoded chunks, preview playback, and assemble the movie | VIDEO |
| H3 HyperFlow Model Patch | Apply the Open-H3 IC adapters and schedule | MODEL, SIGMAS |

Use `input/...` or `output/...` filenames in source fields. Image uploads go to `input/image`. Source and cookie fields offer autocomplete. Load Video also accepts HTTP(S) URLs and an optional Netscape cookie file.

Remote previews use direct browser playback or [HLS.js](https://github.com/video-dev/hls.js). MNodes prefers the highest rendition up to 720p, or the smallest available above 720p. HLS hosts must allow browser requests for the playlist and its segments. Playback writes no video file. First and last frames use the highest source resolution with the requested crop, size, and format. FFmpeg downloads direct HLS playlists with audio, and yt-dlp handles other remote downloads.

Image/video `megapixels` targets final pixel count in millions; 0 preserves the selected crop's scale. `format` offers `none`, `minimax`, and `qwen image 2.1`. The model formats align dimensions to multiples of 32; MiniMax video also uses 24 FPS. The main preview shows the original aspect ratio, with a crop overlay and final output resolution. First/last thumbnails show processed output frames.

## Timing and placements

Load Video's frame widgets and all placement `start_frame` inputs count from **1**. Frame 1 is the first frame. Video frame numbers use the format's FPS: 24 for MiniMax, otherwise source FPS. Trim times accept seconds, `MM:SS.mmm`, or `HH:MM:SS.mmm`. The end time is an exclusive boundary; `end_frame` identifies the last included frame. An end time of 0 is not a shortcut for the source end.

Placement modes:

- **Guide:** adds conditioning.
- **Regenerate:** initializes the latent with the media and leaves it editable.
- **Protect:** initializes the latent and protects it during sampling.

An optional image/video mask overrides mode: white regenerates, black protects. A single mask frame broadcasts. Temporal masks must cover the placed media. Protected images must start at frame 1, 18, 35, and so on. Video placements do not place audio; use H3 Place Audio separately.

Placements center-crop source dimensions down to multiples of 32. Outpainting padding must also be multiples of 32. Connect its width/height outputs to H3 Draft Chunk Start so the source latent fits without resizing.

## Generation

In `video-minimax`, native model and LoRA loaders feed the draft. **H3 Draft Chunk Start** reads only the current reference windows and passes them to **MiniMax H3 Reference to Video**. **H3 Chunk Latent** applies optional placements, restores the previous overlap, and enables the TinyVAE preview. Native **SamplerCustom**, **VAE Decode**, and **VAE Decode Audio** process the chunk. **H3 Chunk End** shows the preview, retains a file-backed segment, and repeats the visible graph for the next chunk.

The native **If/Else Switch** defaults to the draft. Turn it on to process the draft through the second chunk loop, which uses native **MiniMax H3 Latent Upscale With Model** and **SamplerCustom** with the **H3 HyperFlow Model Patch**. Set the refinement size, chunk length, and overlap on **H3 Refinement Chunk Start**. It gets the frame count and aspect ratio from the draft. The workflow uses a 1920-pixel longest side, 39-frame chunks, and HyperFlow `up3`. It copies the draft's audio into the refined result. Native **Save Video** writes the selected result.

H3 runs at 24 FPS. Chunk and overlap lengths use `5 + 17k` frames, with overlap smaller than the chunk. For a 12-second movie, use 288 frames; the defaults are 124-frame chunks and 22-frame overlaps. Only the new portion of each chunk is saved. The previous video overlap is protected in the next chunk. Short references stop when their media ends.

RAM use is bounded by the current generation chunk, including its VAE encode/decode. Native upstream operations that materialize an entire video batch still require RAM for that batch. MNodes spools such inputs to disk and releases consumed producer caches before sampling, while retaining inputs needed by other consumers.

Generated movies remain temporary in `input/cache` until saved. Success, Stop, and failure leave working files intact. Before the next MNodes workflow, only media reusable by that workflow is retained; generation data is discarded. See [CACHE.md](CACHE.md).

## Development checks

From this folder, using ComfyUI's Python environment:

```powershell
python -m unittest discover -s tests -v
Get-ChildItem tests/test_*.mjs | ForEach-Object { node $_.FullName }
```

Tests use small temporary media and CPU tensors. They do not run GPU generation or control the browser. [ARCHITECTURE.md](ARCHITECTURE.md) describes the module boundaries and data flow.
