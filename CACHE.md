# Cache

All temporary files live directly in `ComfyUI/input/cache`. There are no subdirectories, hidden filenames, or cache format versions. `index.json` records published results, sources, settings, dependencies, reuse signatures, and temporary workspaces. Its revision counter invalidates ComfyUI loader outputs when retained media is removed.

## Lifetime

Cleanup runs once, before a workflow containing MNodes starts and before ComfyUI checks cached node outputs:

1. Match the upcoming loader, placement, and reference inputs to media reuse signatures.
2. Validate matching files and their dependencies. Keep valid matches and explicitly selected cache sources.
3. Remove other results, inactive work, and unused locks. Active writers are protected. Windows files held open are retried on a later sweep.

Success, failure, and Stop keep the working chunks. On early prompt end, the playback and assembly use the same trimmed clips to export a partial MP4 into `output/video`. Generation data is never resumed or reused between runs. User originals outside the cache, uploads in `input/image`, and saved files in `output` are unaffected by cache cleanup.

## Files

`<key>` is a content/settings hash. `work-<id>-` groups temporary files without a directory.

| Filename / operation | Purpose |
| --- | --- |
| `<key>.png` / ingest-image | Single image tensor saved to disk |
| `<key>.png` or `.mkv` / ingest-mask | 16-bit static or temporal mask |
| `<key>.png` / image-crop | Processed image shared by Load Image and its consumers |
| `<key>.png` / image-preview | Browser fallback for formats such as TIFF; common formats use originals |
| `<key>.png` / video-frame | Processed first/last frame, shared by preview and output |
| `<key>.mkv` / ingest-video-rgb16, ingest-encoded-video, ingest-native-video | Tensor, encoded stream, or native video saved to disk |
| `<key>.mkv` / download-video | Downloaded URL section |
| `<key>.mkv` / video-trim-crop | Processed video output |
| `<key>.wav` / ingest-audio | Waveform saved for file-backed references and placements |
| `work-<id>-*` | Pending results, encoder logs, downloader fragments, and cookie copies |
| `work-<id>-chunk-<number>.mkv` | Decoded H3 chunk shared by trim selections, loop references, and assembly |
| `work-<id>-ref-<iteration>-<slot>.png/.wav/.mkv`, `work-<id>-place-*.png/.wav/.mkv` | In-memory media produced inside the loop and used as a reference or placement. File-backed selections reuse their source |
| `work-<id>-preview-<session>-chunk-<number>.mp4` | Browser playback of a completed segment |
| `work-<id>-preview-<session>-draft-0.mp4`, `...-1.mp4` | Two alternating silent TinyVAE drafts, with atomic pending replacements |
| `work-<id>-movie.mp4` | Temporary assembled movie |
| `index.json`, `mnodes-index.pending`, `lock-*.lock` | Atomic index updates and writer coordination |

## Reuse

A cache key includes operation, output type, source fingerprints, and effective settings or tensor content. Identical tensor inputs share one ingestion result. Equivalent crops share their processed file. Unchanged browser-compatible media uses its original file. Lookup validates the result and its sources before reuse.

Video boundary frames use FFmpeg with the output crop, resize, and FPS filters. The thumbnail route reads from the source rendition directly, and remote workflow runs extract their frame outputs from the processed local clip. Load Video reuses matching PNGs. Remote video playback streams in the browser. H3 reference windows, selected chunk frames, and outpainting use the existing media files.

Locks serialize writers and protect active work during cleanup. Reading an existing file does not require its writer lock; producing a preview does. Publication atomically replaces a pending result. All remaining work files wait for the next workflow-start sweep.
