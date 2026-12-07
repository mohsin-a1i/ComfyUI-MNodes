"""Load a selected range of a file-backed audio stream."""

from comfy_api.latest import io
from comfy_api.latest._input_impl.video_types import VideoFromList

from ..media.audio import prepare_audio
from ..media.ingest import file_backed
from ..media.paths import source_fingerprint
from ..media.types import media_ref
from ..media.video import parse_timestamp
from ..media.windows import read_audio, sound_info, source_file
from ..workflow.cache import loader_files


class MNodesLoadAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesLoadAudio", display_name="MNodes Load Audio", category="MNodes/audio",
            has_intermediate_output=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[
                io.MultiType.Input(io.String.Input("source", default=""),
                                   types=[io.String, io.Audio, io.Video, io.Custom("MN_AUDIO")]),
                io.MultiType.Input(io.String.Input("trim_start", default="00:00:00.000"), types=[io.Float]),
                io.MultiType.Input(io.String.Input("trim_end", default="00:00:10.000"), types=[io.Float]),
                io.Int.Input("audio_stream", default=0, min=0, tooltip="Zero-based audio stream index."),
            ],
            outputs=[io.Custom("MN_AUDIO").Output("audio"), io.Float.Output("duration")])

    @classmethod
    def fingerprint_inputs(cls, source, **kwargs):
        return source_fingerprint(source)

    @classmethod
    @loader_files
    def execute(cls, source, trim_start, trim_end, audio_stream):
        trim_start, trim_end = map(parse_timestamp, (trim_start, trim_end))
        if isinstance(source, VideoFromList):
            trim_end = min(trim_end, source.get_duration())
        source = file_backed(source, "audio")
        audio = prepare_audio(source, trim_start, trim_end, audio_stream)
        return io.NodeOutput(media_ref("audio", audio), sound_info(audio)["duration"],
                             ui={"mn_audio_source": [str(source_file(source)[0])]})


class MNodesAudioToTensor(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesAudioToTensor", display_name="Audio to Tensor", category="MNodes/audio",
            description="Decode file-backed MNodes audio into a native ComfyUI AUDIO waveform.",
            inputs=[io.Custom("MN_AUDIO").Input("audio")], outputs=[io.Audio.Output("audio")])

    @classmethod
    def execute(cls, audio):
        return io.NodeOutput(read_audio(audio) if audio is not None else None)
