from comfy_api.latest import Caching, ComfyExtension
from server import PromptServer
from .media.routes import register_routes
from .video.nodes import MNodesLoadVideo
from .video.reference import MNodesTrimVideoReference
from .image.nodes import MNodesLoadImage
from .workflow.cache import WorkflowCache
from .minimax.nodes import NODES as H3_NODES
from .minimax.chunk_nodes import NODES as CHUNK_NODES
from .minimax.hyperflow import H3HyperFlowPatch
from .minimax.preview import H3PreviewVideo, H3TinyVAEPreview, register_preview_routes

WEB_DIRECTORY = "./web"

register_routes(PromptServer.instance)
register_preview_routes(PromptServer.instance)


class MNodesExtension(ComfyExtension):
    async def on_load(self):
        await Caching().register_provider(WorkflowCache(PromptServer.instance))

    async def get_node_list(self):
        return [MNodesLoadVideo, MNodesTrimVideoReference, MNodesLoadImage,
                *H3_NODES, *CHUNK_NODES, H3HyperFlowPatch, H3PreviewVideo, H3TinyVAEPreview]


async def comfy_entrypoint():
    return MNodesExtension()
