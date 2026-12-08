"""Champion: SDXL + ControlNet-union + IP-Adapter + PIL text, driven by the team's data.

    from champion import Champion, creator_profile
    champ = Champion()                                    # loads ~12 GB of weights once (~25 s)
    prof = creator_profile("colinfurze")                  # what works for this creator (train split)
    cond = prof.condition(topic="I built a jet-powered go kart", overlay_text="IT FLIES")
    img = champ.generate(cond, prof.refs, seed=0)

    img = champ.restyle(source_img, refs_from_other_genre, prompt)   # cross-genre (Option 2)

How the data sets the condition (creator_profile):
  - style references: the creator's highest-lift train thumbnails (Collin's lift metric)
  - face: whether to show one, from the share of the creator's top-tercile thumbnails with a face,
    and where, from the median largest-face box of those thumbnails (Nick's detections)
  - text: the median "overlayed text" box of the top tercile (Nathan's detections)
  - palette: dominant colours of the style references
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from safetensors.torch import load_file

from conditions import ThumbnailCondition, build_prompt, extract_palette, render_pose_map
from data import load_table
from text_overlay import overlay_text

SIZE = (1344, 768)  # SDXL's native 16:9 bucket; outputs are resized to 1280x720
MODE_OPENPOSE, MODE_CANNY = 0, 3  # xinsir ControlNet-union control types


@dataclass
class CreatorProfile:
    creator: str
    genre: str
    refs: list[Image.Image]
    ref_ids: list[str]
    face_rate: float
    face_box: tuple | None
    text_rate: float
    text_box: tuple | None
    palette: list = field(default_factory=list)
    n_top: int = 0

    def condition(self, topic: str, overlay_text: str = "", expression: str = "surprised",
                  face: bool | None = None) -> ThumbnailCondition:
        use_face = self.face_rate >= 0.5 if face is None else face
        return ThumbnailCondition(topic=topic, overlay_text=overlay_text,
                                  face_box=self.face_box if use_face else None, expression=expression,
                                  text_box=self.text_box if overlay_text else None, palette=self.palette)

    def summary(self) -> dict:
        return {"creator": self.creator, "genre": self.genre, "top_tercile_n": self.n_top,
                "face_rate": round(self.face_rate, 3), "face_box": self.face_box,
                "text_rate": round(self.text_rate, 3), "text_box": self.text_box,
                "ref_ids": self.ref_ids, "palette": self.palette}


def _median_box(df: pd.DataFrame, prefix: str):
    cols = [f"{prefix}_{k}" for k in "xywh"]
    d = df[cols].dropna()
    return tuple(round(float(v), 3) for v in d.median()) if len(d) else None


def creator_profile(creator: str, n_refs: int = 3, table: pd.DataFrame | None = None) -> CreatorProfile:
    t = load_table() if table is None else table
    tr = t[(t.creator == creator) & (t.split == "train")]
    if tr.empty:
        raise ValueError(f"unknown creator {creator!r}")
    top = tr[tr.perf == "high"]
    top = top if len(top) >= 5 else tr  # tiny channels: fall back to all train thumbnails
    best = top[top.exists].sort_values("lift", ascending=False).head(n_refs)
    refs = [Image.open(p).convert("RGB") for p in best.path]
    face_default = (0.6, 0.12, 0.22, 0.42)
    text_default = (0.04, 0.08, 0.48, 0.42)
    return CreatorProfile(
        creator=creator, genre=str(tr.genre.iloc[0]), refs=refs, ref_ids=best.video_id.tolist(),
        face_rate=float(top.has_face.mean()), face_box=_median_box(top[top.has_face == 1], "face") or face_default,
        text_rate=float(top.has_text.mean()), text_box=_median_box(top[top.has_text == 1], "text") or text_default,
        palette=extract_palette(refs) if refs else [], n_top=len(top))


def device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class Champion:
    def __init__(self, ip_scale: float = 0.4):
        from diffusers import (AutoencoderKL, ControlNetUnionModel, DPMSolverMultistepScheduler,
                               StableDiffusionXLControlNetUnionPipeline)
        self.device, dtype = device_and_dtype()
        repo = "xinsir/controlnet-union-sdxl-1.0"  # "promax" weights: union of 10+ control types
        cfg = json.loads(Path(hf_hub_download(repo, "config_promax.json")).read_text())
        cn = ControlNetUnionModel.from_config(cfg)
        cn.load_state_dict(load_file(hf_hub_download(repo, "diffusion_pytorch_model_promax.safetensors")))
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)  # stock VAE NaNs in fp16
        self.pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0", controlnet=cn.to(dtype), vae=vae, torch_dtype=dtype,
            variant="fp16")
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config,
                                                                      use_karras_sigmas=True)
        self.pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.safetensors")
        self.pipe.set_ip_adapter_scale(ip_scale)
        self.pipe.to(self.device)
        self.pipe.vae.enable_tiling()
        self.pipe.set_progress_bar_config(disable=True)

    def _run(self, prompt, negative, control, mode, scale, refs, seed, steps, guidance, ip_scale):
        self.pipe.set_ip_adapter_scale(ip_scale if refs else 0.0)
        refs = refs or [Image.new("RGB", (224, 224))]  # IP-Adapter needs an image even at scale 0
        g = torch.Generator("cpu").manual_seed(seed)
        img = self.pipe(prompt=prompt, negative_prompt=negative, control_image=[control], control_mode=[mode],
                        controlnet_conditioning_scale=scale, ip_adapter_image=[refs], width=SIZE[0],
                        height=SIZE[1], num_inference_steps=steps, guidance_scale=guidance, generator=g).images[0]
        return img.resize((1280, 720), Image.LANCZOS)

    def generate(self, cond: ThumbnailCondition, refs: list[Image.Image], seed: int = 0, steps: int = 25,
                 guidance: float = 6.0, control_scale: float = 0.7, ip_scale: float = 0.4,
                 with_text: bool = True) -> tuple[Image.Image, Image.Image]:
        """Returns (final thumbnail with text, raw image without text)."""
        prompt, negative = build_prompt(cond)
        pose = render_pose_map(cond.face_box, SIZE)
        raw = self._run(prompt, negative, pose, MODE_OPENPOSE, control_scale if cond.face_box else 0.0, refs,
                        seed, steps, guidance, ip_scale)
        final = overlay_text(raw, cond.overlay_text, cond.text_box) if with_text else raw
        return final, raw

    def restyle(self, source: Image.Image, refs: list[Image.Image], prompt: str, seed: int = 0, steps: int = 25,
                guidance: float = 6.0, control_scale: float = 0.6, ip_scale: float = 0.6) -> tuple[Image.Image, Image.Image]:
        """Cross-genre: keep the source thumbnail's layout (its edges, via ControlNet canny) and take the
        look from `refs` (another genre's top thumbnails, via IP-Adapter). Returns (output, edge map)."""
        import cv2
        src = np.asarray(source.convert("RGB").resize(SIZE))
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = Image.fromarray(np.stack([cv2.Canny(gray, 80, 180)] * 3, -1))
        negative = "blurry, lowres, deformed face, watermark, jpeg artifacts, dull colors"
        out = self._run(prompt + ", youtube thumbnail, high contrast, sharp focus", negative, edges, MODE_CANNY,
                        control_scale, refs, seed, steps, guidance, ip_scale)
        return out, edges.resize((1280, 720))
