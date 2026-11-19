from comfy_api.latest import Caching, ComfyExtension
from server import PromptServer
from .media.routes import register_routes
from .video.nodes import MNodesLoadVideo
from .audio.nodes import MNodesLoadAudio
from .image.nodes import MNodesLoadImage
from .workflow.cache import WorkflowCache
from .minimax.nodes import NODES as H3_NODES
from .minimax.nodes import H3PrepareModel, H3Render
from .minimax.chunk_nodes import NODES as CHUNK_NODES
from .minimax.hyperflow import H3HyperFlowPatch
from .minimax.preview import register_preview_routes

WEB_DIRECTORY = "./web"

register_routes(PromptServer.instance)
register_preview_routes(PromptServer.instance)


class MNodesExtension(ComfyExtension):
    async def on_load(self):
        await Caching().register_provider(WorkflowCache(PromptServer.instance))

    async def get_node_list(self):
        return [MNodesLoadVideo, MNodesLoadAudio, MNodesLoadImage,
                *H3_NODES, H3PrepareModel, H3Render, *CHUNK_NODES, H3HyperFlowPatch]


async def comfy_entrypoint():
    return MNodesExtension()
