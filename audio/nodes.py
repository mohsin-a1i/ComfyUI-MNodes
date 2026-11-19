"""Audio loader schema and execution."""

from comfy_api.latest import io

from ..media.audio import audio_file, audio_info
from ..workflow.cache import loader_files
from ..media.ingest import audio_source
from ..media.paths import source_fingerprint
from ..media.types import media_ref


class MNodesLoadAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesLoadAudio", display_name="MNodes Load Audio", category="MNodes/audio",
            has_intermediate_output=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[io.MultiType.Input(io.String.Input("source", default=""), types=[io.String, io.Audio, io.Video, io.Custom("MN_AUDIO")]),
                    io.Float.Input("trim_start", default=0, min=0, step=0.01),
                    io.Float.Input("trim_end", default=10, min=0, step=0.01),
                    io.Int.Input("audio_stream", default=0, min=0)],
            outputs=[io.Custom("MN_AUDIO").Output("audio"), io.Float.Output("duration")])

    @classmethod
    def fingerprint_inputs(cls, source, **kwargs):
        return source_fingerprint(source)

    @classmethod
    @loader_files
    def execute(cls, source, trim_start, trim_end, audio_stream):
        source, trim_start, trim_end = audio_source(source, trim_start, trim_end)
        path = audio_file(source, trim_start, trim_end, audio_stream)
        info = audio_info(path)
        return io.NodeOutput(media_ref("audio", path), info["duration"],
                             ui={"mn_audio_source": [str(source)]})
