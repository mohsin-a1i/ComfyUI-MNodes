"""ModelPatcher adapter for the Ref2VA HyperFlow interval embedding and IC weights."""

from contextvars import ContextVar
from copy import deepcopy
import json

import torch
from torch.nn import functional as F
from safetensors import safe_open

import comfy.model_management as memory
from comfy.model_patcher import CoreModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
import folder_paths

from .nodes import CATEGORY


def adapters(path):
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        pairs = {key.removesuffix(".lora_A.weight"): (file.get_tensor(key),
                 file.get_tensor(key.removesuffix(".lora_A.weight") + ".lora_B.weight"))
                 for key in file.keys() if key.endswith(".lora_A.weight")}
    return metadata, pairs


def native_targets(name, up):
    name = name.removeprefix("transformer.").removeprefix("diffusion_model.")
    name = name.replace("transformer_blocks.", "blocks.").replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    if name.startswith("time_embedder."):
        name = name.replace(".linear_1", ".proj_in").replace(".linear_2", ".proj_out")
    offset = None
    component = name.rsplit(".", 1)[-1]
    if component in ("to_q", "to_k", "to_v"):
        size = up.shape[0]
        offset = (0, size * ("to_q", "to_k", "to_v").index(component), size)
        name = name.rsplit(".", 1)[0] + ".qkv_proj"
    elif name.endswith(".ff.net.0.proj"):
        value, gate = up.chunk(2, dim=0)
        name = "diffusion_model." + name.removesuffix(".ff.net.0.proj") + ".mlp.fc1.weight"
        # Native H3 packs the gate before the value. Patch each half without materializing a reordered LoRA.
        return ((name, (0, 0, gate.shape[0]), gate), (name, (0, gate.shape[0], value.shape[0]), value))
    else:
        name = name.replace(".attn.to_out.0", ".attn.out_proj").replace(".ff.net.2", ".mlp.fc2")
        if name == "norm_out.linear":
            name = "final_layer.adaln_proj.linear"
    return (("diffusion_model." + name + ".weight", offset, up),)


def apply_adapters(model, pairs, alpha=None, strength=1.0):
    weights = model.model_state_dict()
    patches = {}
    for name, (down, up) in pairs.items():
        for target, offset, rows in native_targets(name, up):
            if target not in weights:
                raise ValueError(f"The selected Ref2VA checkpoint has no {target} for {name}.")
            expected = weights[target].shape
            if offset is not None:
                parts = 3 if target.endswith(".qkv_proj.weight") else 2
                expected = (expected[0] // parts, expected[1])
            if (rows.shape[0], down.shape[1]) != tuple(expected) or rows.shape[1] != down.shape[0]:
                raise ValueError(f"The adapter does not match the dimensions of {target}.")
            key = target if offset is None else (target, offset, None)
            patches[key] = LoRAAdapter(set(), (rows, down, alpha, None, None, None))
    if len(model.add_patches(patches, strength)) != len(patches):
        raise ValueError("ComfyUI could not apply every refinement adapter.")


class HyperFlowTime:
    def __init__(self, original, endpoint, gate, sharp_curve):
        self.original = original
        self.endpoint = endpoint
        self.gate = gate
        self.sharp_curve = sharp_curve
        self.step = ContextVar("h3_hyperflow_step")
        self.curve = ContextVar("h3_sharp_coordinates", default=None)

    def diffusion(self, executor, x, timestep, context, transformer_options, **kwargs):
        sigma = timestep.flatten()[0].float() / 1000
        sigmas = transformer_options["sample_sigmas"]
        index = (sigmas - sigma).abs().argmin().reshape(1)
        endpoint = sigmas.gather(0, (index + 1).clamp(max=len(sigmas) - 1))[0]
        step = self.step.set((sigma, endpoint))
        coordinates = self.curve.set(None)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.curve.reset(coordinates)
            self.step.reset(step)

    def time_embedding(self, times):
        sigma, next_sigma = self.step.get()
        end_times = torch.where((times - (1 - sigma)).abs() <= 1e-6, 1 - next_sigma, times)
        if self.sharp_curve is not None:
            table = memory.cast_to(self.sharp_curve, device=times.device)
            position = times.clamp(0, 1) * (len(table) - 1)
            low = position.floor().long().clamp(max=len(table) - 2)
            self.curve.set(torch.lerp(table[low], table[low + 1], (position - low).unsqueeze(-1)))
        return torch.lerp(self.original(times), self.endpoint(end_times), self.gate)

    def curve_branch(self, forward, delta):
        def project(x):
            base = forward(x)
            curve = self.curve.get()
            return base + F.linear(curve, memory.cast_to(delta, device=curve.device)).to(base.dtype)
        return project


def patch_hyperflow(model, hyperflow, ic, sharp, curve, sharp_strength, mode):
    diffusion = model.get_model_object("diffusion_model")
    if getattr(diffusion, "use_adaln_curves", True) or not hasattr(diffusion, "time_embedder"):
        raise ValueError("HyperFlow requires a full MiniMax H3 Ref2VA checkpoint with its time embedder.")
    metadata, pairs = adapters(hyperflow)
    if metadata.get("hyperflow") != "true":
        raise ValueError("Select the HyperFlow H3 8-step adapter.")
    alpha = float(metadata["lora_alpha"])
    endpoint = deepcopy(diffusion.time_embedder)
    for name in ("linear_1", "linear_2"):
        down, up = pairs.pop(f"transformer.endpoint_time_embedder.{name}")
        layer = endpoint.proj_in if name == "linear_1" else endpoint.proj_out
        layer.weight = torch.nn.Parameter(layer.weight.detach().float().addmm(up.float(), down.float(), alpha=alpha / down.shape[0]), requires_grad=False)

    shift = float(metadata["hyperflow_video_shift"])
    audio_shift = float(metadata["hyperflow_audio_shift"])
    model = MiniMaxH3SigmaShift.execute(model, shift, audio_shift)[0]
    apply_adapters(model, pairs, alpha)
    patch = HyperFlowTime(diffusion.time_embedder.forward, endpoint, float(metadata["hyperflow_gate"]), curve)
    if sharp_strength:
        _, sharp_pairs = adapters(sharp)
        for name, (down, up) in list(sharp_pairs.items()):
            if name.endswith(".adaln_proj.linear") and down.shape[1] == 8:
                path = name if name.startswith("diffusion_model.") else "diffusion_model." + name
                projection = model.get_model_object(path)
                model.add_object_patch(path + ".forward", patch.curve_branch(projection.forward, up.float() @ down.float() * sharp_strength))
                del sharp_pairs[name]
        apply_adapters(model, sharp_pairs, strength=sharp_strength)
    _, ic_pairs = adapters(ic)
    apply_adapters(model, ic_pairs)
    model.add_object_patch("diffusion_model.time_embedder.forward", patch.time_embedding)
    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mnodes_hyperflow", patch.diffusion)
    memory.archive_model_dtypes(endpoint)
    endpoint_model = CoreModelPatcher(endpoint, load_device=model.load_device, offload_device=model.offload_device)
    model.set_additional_models("mnodes_hyperflow_endpoint", [endpoint_model])
    raw = torch.tensor(json.loads(metadata["hyperflow_sigmas"]), dtype=torch.float32)
    sigmas = shift * raw / (1 + (shift - 1) * raw)
    return model, sigmas[{"up3": 5, "up4": 4, "hf8": 0}[mode]:]


class H3HyperFlowPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3HyperFlowPatch", display_name="H3 HyperFlow Model Patch", category=CATEGORY,
            description="Apply the HyperFlow interval embedding and IC refinement LoRA. Use Euler, CFG 1, and the supplied sigmas.",
            inputs=[io.Model.Input("model"), io.String.Input("hyperflow"), io.String.Input("ic"),
                    io.Combo.Input("mode", options=["up3", "up4", "hf8"], default="up3"),
                    io.Float.Input("sharp_strength", default=1.0, min=0, max=2, step=.05),
                    io.String.Input("sharp", optional=True, default=""), io.String.Input("curve", optional=True, default="")],
            outputs=[io.Model.Output(), io.Sigmas.Output()])

    @classmethod
    def execute(cls, model, hyperflow, ic, mode="up3", sharp_strength=1., sharp="", curve=""):
        def lora(filename):
            return folder_paths.get_full_path_or_raise("loras", filename)
        if sharp_strength:
            with safe_open(folder_paths.get_full_path_or_raise("model_patches", curve), framework="pt", device="cpu") as file:
                table = file.get_tensor("adaln_t_table")
        else:
            table = None
        return io.NodeOutput(*patch_hyperflow(model, lora(hyperflow), lora(ic), lora(sharp) if sharp_strength else None,
                                             table, sharp_strength, mode))
