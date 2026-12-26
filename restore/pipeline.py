"""Two steps for an old photograph: give it color, then make it four times as large.

What is different from the first version (inference_api.py):

* Color. The first version could not colorize.
* The picture keeps its shape. The first version pressed every picture into a square of 512 x 512.
* The enlarging network is a transformer from 2024 that was trained on damaged web photos.
* Large pictures are done in overlapping tiles, so that a laptop graphics card is enough.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from PIL import Image

COLOR = ("piddnad/ddcolor_modelscope", "pytorch_model.bin")                          # Apache 2.0
UPSCALERS = {
    "dat2": ("Phips/4xRealWebPhoto_v4_dat2", "4xRealWebPhoto_v4_dat2.safetensors"),   # CC BY 4.0, Philip Hofmann
    "atd": ("Phips/4xNomosWebPhoto_atd", "4xNomosWebPhoto_atd.safetensors"),          # CC BY 4.0, Philip Hofmann
}


def weights(source: tuple[str, str] | str) -> str:
    """A local file, or one from Hugging Face that is downloaded on first use."""
    if isinstance(source, str):
        return source
    from huggingface_hub import hf_hub_download

    return hf_hub_download(*source)


class Restorer:
    def __init__(self, upscaler: str = "dat2", device: str | None = None):
        """`upscaler` is dat2, atd or the path of any file that the package spandrel can read."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.device.type == "cuda"
        self.upscaler_name, self._color, self._up = upscaler, None, None

    # -------------------------------------------------------------------------------- color
    @property
    def color_model(self):
        if self._color is None:
            from .ddcolor import DDColor

            state = torch.load(weights(os.environ.get("RESTORE_DDCOLOR") or COLOR), map_location="cpu", weights_only=True)
            model = DDColor()
            model.load_state_dict(state.get("params", state))
            self._color = model.to(self.device).eval()
        return self._color

    @torch.inference_mode()
    def colorize(self, image: Image.Image, size: int = 512) -> Image.Image:
        """Only the brightness of the picture is used. It stays exactly as it is, the network adds the colors."""
        rgb = np.asarray(image.convert("RGB"), np.float32) / 255
        light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, :1]
        small = cv2.cvtColor(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
        small[:, :, 1:] = 0
        gray = torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_LAB2RGB)).permute(2, 0, 1)[None].to(self.device)
        with torch.autocast(self.device.type, torch.float16, enabled=self.half):
            ab = self.color_model(gray)
        ab = torch.nn.functional.interpolate(ab.float(), light.shape[:2], mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
        out = cv2.cvtColor(np.concatenate([light, ab], 2), cv2.COLOR_LAB2RGB)
        return Image.fromarray((out.clip(0, 1) * 255).round().astype(np.uint8))

    # ------------------------------------------------------------------------------ enlarge
    @property
    def up_model(self):
        if self._up is None:
            from spandrel import ModelLoader

            name = self.upscaler_name
            path = os.environ.get(f"RESTORE_{name.upper()}") if name in UPSCALERS else name
            model = ModelLoader(device="cpu").load_from_file(weights(path or UPSCALERS[name]))
            self._up = model.to(self.device).eval()
            if self.half and model.supports_half:
                self._up.model.half()
        return self._up

    @torch.inference_mode()
    def enlarge(self, image: Image.Image, tile: int = 192, overlap: int = 24, progress=None) -> Image.Image:
        """Enlarge by the factor of the network (four). Tiles overlap and are blended, so that no seams are visible."""
        model, x = self.up_model, torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None]
        s, (h, w), kind = model.scale, x.shape[-2:], next(model.model.parameters()).dtype
        total, share = torch.zeros(1, 3, h * s, w * s), torch.zeros(1, 1, h * s, w * s)
        def starts(n: int) -> list[int]:
            return [0] if n <= tile else [*range(0, n - tile, tile - overlap), n - tile]
        places = [(a, b) for a in starts(h) for b in starts(w)]
        for k, (a, b) in enumerate(places, 1):
            part = x[:, :, a : a + tile, b : b + tile].to(self.device, kind)
            y = model(part).float().cpu().clamp(0, 1)
            ph, pw = y.shape[-2:]
            ramp = lambda n: torch.minimum(torch.arange(1, n + 1), torch.arange(n, 0, -1)).clamp(max=overlap * s) / (overlap * s)
            mask = (ramp(ph)[:, None] * ramp(pw)[None])[None, None]
            total[:, :, a * s : a * s + ph, b * s : b * s + pw] += y * mask
            share[:, :, a * s : a * s + ph, b * s : b * s + pw] += mask
            if progress:
                progress(k, len(places))
        out = (total / share)[0].permute(1, 2, 0).numpy()
        return Image.fromarray((out.clip(0, 1) * 255).round().astype(np.uint8))

    def restore(self, image: Image.Image, color: bool = True, scale: int = 4, progress=None) -> Image.Image:
        if color:
            image = self.colorize(image)
        if scale > 1:
            size = (image.width * scale, image.height * scale)
            image = self.enlarge(image, progress=progress)
            if image.size != size:
                image = image.resize(size, Image.LANCZOS)
        return image
