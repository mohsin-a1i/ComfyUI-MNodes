"""Image loader schema and execution."""

from comfy_api.latest import io

from ..media.image import image_info, prepare_image
from ..media.types import media_ref
from ..workflow.cache import loader_files
from ..media.paths import source_fingerprint


class MNodesLoadImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesLoadImage", display_name="MNodes Load Image", category="MNodes/image",
            has_intermediate_output=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[io.MultiType.Input(io.String.Input("source", default=""), types=[io.String, io.Image, io.Custom("MN_IMAGE")]),
                    io.Float.Input("crop_x", default=0, min=0, max=1, step=0.01),
                    io.Float.Input("crop_y", default=0, min=0, max=1, step=0.01),
                    io.Float.Input("crop_width", default=1, min=0.001, max=1, step=0.01),
                    io.Float.Input("crop_height", default=1, min=0.001, max=1, step=0.01),
                    io.Float.Input("megapixels", default=0, min=0, max=64, step=0.01, optional=True,
                                   tooltip="Target output megapixels; 0 keeps the selected crop size."),
                    io.Combo.Input("format", options=["none", "minimax", "qwen image 2.1"], default="none", optional=True)],
            outputs=[io.Custom("MN_IMAGE").Output("image"), io.Int.Output("width"), io.Int.Output("height")])

    @classmethod
    def fingerprint_inputs(cls, source, **kwargs):
        return source_fingerprint(source)

    @classmethod
    @loader_files
    def execute(cls, source, crop_x, crop_y, crop_width, crop_height, megapixels=0, format="none"):
        original, path = prepare_image(source, (crop_x, crop_y, crop_width, crop_height), megapixels, format)
        info = image_info(path)
        return io.NodeOutput(media_ref("image", path), info["width"], info["height"],
                             ui={"mn_image_source": [str(original)]})
