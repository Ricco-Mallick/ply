# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""SAM 3 text prompts on one image, many prompts at a time (transformers Sam3Model, facebook/sam3).

Sam3Model.forward (transformers 5.19.0, the version the Modal image pins; read from its source, not run on this
machine) takes the batch size from `vision_embeds.fpn_hidden_states[0]` and the prompt from `text_embeds.pooler_output`
with `attention_mask` as its mask. So one frame's vision features, encoded once, can be repeated along the batch and
answered for B prompts in one call, and the CLIP text encoder runs once per prompt for the whole job instead of once
per prompt per frame (the old loop passed input_ids every time). The image backbone was already shared; what batching
saves is the per-call overhead of 25 small sequential forwards, the text encoder, and one post-processing pass. The
DETR encoder and the mask decoder are conditioned on the prompt, so their compute still grows with the prompt count:
dropping prompts that never fire (`label --label-prompts auto`) is the other half of the saving.

`detect` falls back to one prompt per call when the batched call fails (an API change, memory), and says so once.
The label stage uses this; anything else that wants SAM 3 instances for text prompts can too (`load` is
plypipe.people.load_sam3's weights).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def load():
    """(model, processor, torch): the gated facebook/sam3 weights, bf16 on Ampere and newer, fp32 below (people.sam3_dtype)."""
    from plypipe.people import load_sam3
    return load_sam3()


class Prompts:
    """Text prompts encoded once: CLIP text features projected to the detector's width, and their padding mask."""

    def __init__(self, model, proc, prompts: list[str], torch):
        self.prompts = list(prompts)
        t = proc(text=self.prompts, return_tensors="pt")  # the processor pads every prompt to 32 tokens itself
        ids, mask = t["input_ids"].to("cuda"), t["attention_mask"].to("cuda")
        with torch.no_grad():
            self.embeds = model.get_text_features(input_ids=ids, attention_mask=mask).pooler_output
        self.mask = mask

    def subset(self, keep: list[str]) -> "Prompts":
        idx = [self.prompts.index(p) for p in keep]
        out = object.__new__(Prompts)
        out.prompts, out.embeds, out.mask = list(keep), self.embeds[idx], self.mask[idx]
        return out


def _repeat(ve, b: int):
    """The frame's vision features as a batch of b (views, no copy)."""
    rep = lambda x: x.expand(b, *x.shape[1:]) if x.shape[0] == 1 else x
    return type(ve)(fpn_hidden_states=tuple(rep(h) for h in ve.fpn_hidden_states),
                    fpn_position_encoding=tuple(rep(p) for p in ve.fpn_position_encoding))


_warned: set[str] = set()


def detect(model, proc, torch, rgb: np.ndarray, prompts: Prompts, threshold: float = 0.5, out_size: tuple[int, int] | None = None,
           chunk: int = 32, legacy: dict | None = None) -> list[dict]:
    """Every instance of every prompt in one RGB frame: [{cls, score, box (xyxy, full-size pixels), mask (bool at out_size
    (w, h), default the frame's size)}]. `chunk`: prompts per call (a T4 in fp32 wants fewer). `legacy`: prompt ->
    processor text inputs, used only by the one-prompt-per-call fallback."""
    from PIL import Image

    from plypipe.people import sam3_dtype
    H, W = rgb.shape[:2]
    w, h = out_size or (W, H)
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to("cuda")
    dt = sam3_dtype(torch)
    out: list[dict] = []

    def collect(res, names):
        for name, r in zip(names, res):
            for m, s, b in zip(r["masks"], r["scores"], r["boxes"]):
                bb = (b.float().cpu().numpy() * np.array([W / w, H / h, W / w, H / h])).tolist()
                out.append({"cls": name, "score": float(s), "box": bb, "mask": m.bool().cpu().numpy()})

    with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
        ve = model.get_vision_features(pixel_values=inputs.pixel_values.to(dt))
        if "batched" not in _warned:
            try:
                for i in range(0, len(prompts.prompts), chunk):
                    names = prompts.prompts[i:i + chunk]
                    b = len(names)
                    o = model(vision_embeds=_repeat(ve, b), text_embeds=SimpleNamespace(pooler_output=prompts.embeds[i:i + b]),
                              attention_mask=prompts.mask[i:i + b])
                    collect(proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=0.5, target_sizes=[[h, w]] * b), names)
                return out
            except Exception as e:  # pragma: no cover - GPU only
                if "oom" in str(e).lower() or "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    if chunk > 1:
                        return detect(model, proc, torch, rgb, prompts, threshold, out_size, max(1, chunk // 2), legacy)
                _warned.add("batched")
                print(f"[label] batched SAM 3 prompts failed ({type(e).__name__}: {str(e)[:160]}); one prompt per call from here", flush=True)
                out.clear()
        for name in prompts.prompts:
            t = (legacy or {}).get(name) or proc(text=name, return_tensors="pt").to("cuda")
            o = model(vision_embeds=ve, input_ids=t.input_ids, attention_mask=t.get("attention_mask"))
            collect(proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=0.5, target_sizes=[[h, w]]), [name])
    return out
