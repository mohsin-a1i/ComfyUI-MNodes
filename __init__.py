from comfy_api.latest import Caching, ComfyExtension
from server import PromptServer
from .media.routes import register_routes
from .audio.nodes import MNodesAudioToTensor, MNodesLoadAudio
from .video.nodes import MNodesLoadVideo, MNodesTensorBatchToVideo, MNodesVideoToTensorBatch
from .video.reference import MNodesTrimVideoReference
from .image.nodes import MNodesImageToTensor, MNodesLoadImage, MNodesTensorToImage
from .workflow.cache import WorkflowCache
from .minimax.nodes import NODES as H3_NODES
from .minimax.chunk_nodes import NODES as CHUNK_NODES
from .minimax.preview import H3TinyVAEPreview, register_preview_routes

WEB_DIRECTORY = "./web"

register_routes(PromptServer.instance)
register_preview_routes(PromptServer.instance)


class MNodesExtension(ComfyExtension):
    async def on_load(self):
        await Caching().register_provider(WorkflowCache(PromptServer.instance))

    async def get_node_list(self):
        return [MNodesLoadVideo, MNodesTrimVideoReference, MNodesLoadImage, MNodesImageToTensor, MNodesLoadAudio, MNodesAudioToTensor,
                MNodesTensorToImage, MNodesVideoToTensorBatch, MNodesTensorBatchToVideo,
                *H3_NODES, *CHUNK_NODES, H3TinyVAEPreview]


async def comfy_entrypoint():
    return MNodesExtension()
