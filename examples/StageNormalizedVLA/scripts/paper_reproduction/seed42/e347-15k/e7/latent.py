"""Exploratory terminal-state probe. Candidates only use demonstrated motion perturbations."""

import inspect
import json
import os
from pathlib import Path

import torch
import yaml
from accelerate import init_empty_weights
from PIL import Image
from qwen_vl_utils import process_vision_info
from stage_normalized import StageNormalizedWorldModel
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

D = Path(__file__).resolve().parent
P = D.parents[2]
root = P / "Checkpoints/paper-15k-1b7e827" / os.environ.get("LATENT_RUN", "libero_goal_full_s42")
cfg = yaml.safe_load((root / "config.full.yaml").read_text())
stats = json.loads((root / "dataset_statistics.json").read_text())["franka"]["action"]
small = cfg["framework"]["stage_world_model"]
vlm = cfg["framework"]["qwenvl"]["base_vlm"]
torch.set_num_threads(int(os.environ.get("LATENT_THREADS", 3)))
ck = torch.load(root / "final_model/pytorch_model.pt", mmap=True, map_location="cpu", weights_only=True)


def subset(prefix):
    return {k[len(prefix) :]: v for k, v in ck.items() if k.startswith(prefix)}


wm = StageNormalizedWorldModel(
    latent_dim=2048,
    action_dim=7,
    action_horizon=8,
    **{k: v for k, v in small.items() if k in inspect.signature(StageNormalizedWorldModel).parameters},
)
wm.load_state_dict(subset("stage_world_model."))
wm.eval()
config = AutoConfig.from_pretrained(vlm, local_files_only=True)
config._attn_implementation = "sdpa"
with init_empty_weights(include_buffers=False):
    model = Qwen2_5_VLModel(config)
model.load_state_dict(subset("qwen_vl_interface.model.model."), strict=True, assign=True)
model.eval()
processor = AutoProcessor.from_pretrained(vlm, local_files_only=True)
processor.tokenizer.padding_side = "left"
print("loaded", model.dtype, flush=True)


def encode(frames, task):
    prompts = []
    for views in frames:
        images = [
            Image.fromarray(x).resize(
                (224, 224), Image.Resampling.BICUBIC if os.getenv("LATENT_RUN") else Image.Resampling.BILINEAR
            )
            for x in views
        ]
        c = [{"type": "image", "image": x} for x in images]
        c.append({"type": "text", "text": cfg["datasets"]["vla_data"]["CoT_prompt"].replace("{instruction}", task)})
        prompts.append([dict(role="user", content=c)])
    text = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
    imgs, vids = process_vision_info(prompts)
    data = processor(text=text, images=imgs, videos=vids, padding=True, return_tensors="pt")
    out = model(**data, use_cache=False, return_dict=True).last_hidden_state
    mask = data.attention_mask.unsqueeze(-1).to(out.dtype)
    return ((out * mask).sum(1) / mask.sum(1)).float()
