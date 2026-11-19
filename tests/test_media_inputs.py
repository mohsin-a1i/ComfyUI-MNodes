"""File sharing, mask precision, and release of consumed tensor inputs."""

import gc
import json
from pathlib import Path
import types
from unittest.mock import patch
import weakref

from support import MediaTestCase
from PIL import Image
import torch
import av
import folder_paths
from comfy_api.latest import InputImpl
from comfy_execution.graph import DynamicPrompt

from mnodes_test.media.cache import get_cache
from mnodes_test.media.ingest import file_backed, ingest_mask
from mnodes_test.media.windows import read_mask_window
from mnodes_test.image.nodes import MNodesLoadImage
from mnodes_test.minimax import nodes as h3nodes
from mnodes_test.workflow.cache import WorkflowCache, ingest_requests
from mnodes_test.workflow.inputs import loader_inputs, release_consumed_media


class MediaInputTests(MediaTestCase):
    def test_load_image_file_is_shared_by_placements_and_references(self):
        source = Path(folder_paths.get_input_directory()) / "source.png"
        Image.new("RGBA", (128, 64), (20, 80, 160, 127)).save(source)
        with patch("mnodes_test.media.image.image_tensor", side_effect=AssertionError("loader created a tensor")):
            result = MNodesLoadImage.execute(str(source), .25, 0, .5, 1)
        image_file = result[0]
        entries = json.loads(get_cache().index_path.read_text())["entries"]
        self.assertEqual(len(entries), 1)
        with patch("mnodes_test.media.image.run_ffmpeg", side_effect=AssertionError("image encoded again")):
            protected = h3nodes.H3PlaceImage.execute(image_file, 1, mode="protect")[0]
            guide = h3nodes.H3PlaceImage.execute(image_file, 1, mode="guide")[0]
            reference = h3nodes.slots({"ref_image_0": image_file}, "image", {}, "ref_images")
        self.assertEqual(protected.items[0].media.path, image_file.path)
        self.assertEqual(guide.items[0].media.path, image_file.path)
        self.assertEqual(reference[0][1].path, image_file.path)
        self.assertEqual(json.loads(get_cache().index_path.read_text())["entries"], entries)
        prompt = {"1": {"class_type": "MNodesLoadImage", "inputs": {"source": str(source),
                   "crop_x": .25, "crop_y": 0, "crop_width": .5, "crop_height": 1}},
                  "2": {"class_type": "MNodesH3PlaceImage", "inputs": {"image": ["1", 0], "start_frame": 1}}}
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([(0, "next", prompt)], []))
        WorkflowCache(types.SimpleNamespace(prompt_queue=queue)).on_prompt_start("next")
        self.assertTrue(Path(image_file.path).exists())

    def test_mask_spills_preserve_grays_and_single_frame_broadcast(self):
        mask = torch.full((1,32,64),.4)
        path = ingest_mask(mask)
        self.assertEqual(path.suffix,".png")
        values = read_mask_window(path,20,4,64,32)
        self.assertTrue(torch.allclose(values,torch.full_like(values,.4),atol=1/65535))
        temporal = torch.arange(5).view(5,1,1).expand(5,32,64).float()/4
        path = ingest_mask(temporal)
        self.assertEqual(path.suffix,".mkv")
        with av.open(str(path)) as container:
            self.assertEqual(container.streams.video[0].format.name,"gray16le")
        values = read_mask_window(path,0,5,64,32)
        self.assertTrue(torch.allclose(values,temporal,atol=2/65535))

    def test_file_sources_are_reused_and_identical_tensors_encode_once(self):
        frames = torch.zeros(22,32,64,3)
        path = file_backed(frames,"video")
        with patch("mnodes_test.media.ingest.subprocess.Popen",side_effect=AssertionError("encoded twice")):
            self.assertEqual(file_backed(frames,"video"),path)
        native = InputImpl.VideoFromFile(str(path))
        self.assertIs(file_backed(native,"video"),native)

    def test_preflight_retains_only_matching_ingested_inputs(self):
        prompt = {"1":{"class_type":"ExampleImages","inputs":{"setting":1}},
                  "2":{"class_type":"MNodesH3PlaceVideo","inputs":{"video":["1",0],"start_frame":1,"mode":"protect"}}}
        descriptor = loader_inputs(prompt,"2")["video"]
        path = file_backed(torch.zeros(22,32,64,3),"video",ingest_requests("video",descriptor))
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([(0,"run",prompt)],[]))
        workflow = WorkflowCache(types.SimpleNamespace(prompt_queue=queue))
        workflow.on_prompt_start("run")
        self.assertTrue(path.exists())
        prompt["1"]["inputs"]["setting"] = 2
        workflow.on_prompt_start("run")
        self.assertFalse(path.exists())

    def test_release_drops_tensor_caches_without_mutating_shared_inputs(self):
        prompt = {"1":{"class_type":"Images","inputs":{}},
                  "2":{"class_type":"Pad","inputs":{"image":["1",0]}},
                  "3":{"class_type":"Place","inputs":{"video":["2",0]}},
                  "4":{"class_type":"Other","inputs":{"image":["2",0]}}}
        original = torch.ones(1,32,64,3)
        padded = torch.ones(1,32,128,3)
        values = {"1":types.SimpleNamespace(outputs=[[original]]),"2":types.SimpleNamespace(outputs=[[padded]])}
        scheduler = types.SimpleNamespace(dynprompt=DynamicPrompt(prompt),pendingNodes={"3","4"},
            output_cache=types.SimpleNamespace(cache=values,cache_key_set=types.SimpleNamespace(get_data_key=lambda key:key),
                                               get_local=lambda key:values.get(key)),
            execution_cache={"3":{"2":values["2"]}})
        cls = types.SimpleNamespace(hidden=types.SimpleNamespace(execution_list=scheduler,unique_id="3"))
        release_consumed_media(cls,("video",))
        self.assertNotIn("1",values)
        self.assertIsNotNone(values["2"])
        self.assertTrue(torch.all(padded == 1))
        scheduler.pendingNodes.remove("4")
        ref = weakref.ref(padded)
        del padded
        release_consumed_media(cls,("video",))
        gc.collect()
        self.assertNotIn("2",values)
        self.assertIsNone(ref())

