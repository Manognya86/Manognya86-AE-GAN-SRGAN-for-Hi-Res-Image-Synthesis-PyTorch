"""Measure colorizing and enlarging on photographs whose real colors are known.

    python -m restore.evaluate

Sergei Prokudin-Gorskii photographed the Russian Empire between 1905 and 1915 with a red, a green and a blue
filter. Together the three plates show the real colors of that time. The Library of Congress has scanned them, and
no restrictions on publication are known. For the test the pictures are made gray and small. Then the program has to
bring back what was taken away, and the result is compared with the original.

Some plates have aged unevenly and have a strong color cast. They are left out by a fixed rule: the brightest parts of
a picture, such as clouds or white walls, must still be close to white (distance in Lab at most 9).
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .pipeline import Restorer

SOURCE = "https://tile.loc.gov/storage-services/service/pnp/prokc/{0}00/{1}v.jpg"
# buildings and landscapes, taken from pages all over the collection
PLATES = """20203 20204 20210 20211 20212 20217 20326 20327 20328 20330 20331 20333 20511 20512 20514 20517 20518 20519 20709
20731 20732 20733 20904 20910 20913 20914 20915 20916 21110 21113 21115 21305 21311 21313 21483 21487 21488 21489
21491 21686 21693 21698 21700 21701 21703 21876 21879 21881 21888 21899""".split()


def photo(folder: Path, plate: str) -> Image.Image:
    path = folder / f"{plate}v.jpg"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE.format(plate[:3], plate), path)
        time.sleep(1)
    im = Image.open(path).convert("RGB")
    w, h = im.size
    im = im.crop((int(0.09 * w), int(0.11 * h), int(0.91 * w), int(0.86 * h)))      # the edges of the three plates do not meet
    return im.crop((0, 0, im.width // 4 * 4, im.height // 4 * 4))


def lab(im: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(im.convert("RGB"), np.float32) / 255, cv2.COLOR_RGB2LAB)


def color_error(a: np.ndarray, b: np.ndarray) -> float:
    """Average distance between the colors, brightness left out."""
    return float(np.linalg.norm(a[:, :, 1:] - b[:, :, 1:], axis=2).mean())


def cast(x: np.ndarray) -> float:
    """How far the brightest tenth of the picture is from white or gray."""
    low, high = np.percentile(x[:, :, 0], (90, 99))
    return float(np.linalg.norm(x[(x[:, :, 0] >= low) & (x[:, :, 0] <= high)][:, 1:].mean(0)))


def colorfulness(x: np.ndarray) -> float:
    return float(np.linalg.norm(x[:, :, 1:], axis=2).mean())


def psnr(a: Image.Image, b: Image.Image) -> float:
    x, y = (np.asarray(i.convert("L"), np.float32) for i in (a, b))
    return float(10 * np.log10(255**2 / max(1e-9, ((x - y) ** 2).mean())))


def ssim(a: Image.Image, b: Image.Image) -> float:
    x, y = (np.asarray(i.convert("L"), np.float32) for i in (a, b))
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, both = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    return float((((2 * mx * my + 6.5025) * (2 * both + 58.5225)) / ((mx**2 + my**2 + 6.5025) * (vx + vy + 58.5225))).mean())


class Look:
    """How alike two pictures are for a network that has learned to see (DINOv2, Meta, Apache 2.0): 1 means the same."""

    def __init__(self, device: str):
        from transformers import AutoModel

        self.model, self.device = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval(), device

    @torch.inference_mode()
    def __call__(self, a: Image.Image, b: Image.Image) -> float:
        size = (a.width // 14 * 14, a.height // 14 * 14)
        x = torch.stack([torch.from_numpy(np.asarray(i.convert("RGB").resize(size, Image.BICUBIC), np.float32) / 255).permute(2, 0, 1) for i in (a, b)])
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        f = torch.nn.functional.normalize(self.model(x.to(self.device)).last_hidden_state[:, 1:], dim=-1)
        return float((f[0] * f[1]).sum(-1).mean())


def main() -> None:
    p = argparse.ArgumentParser(prog="restore.evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--photos", type=Path, default=Path("restore/photos"))
    p.add_argument("--out", type=Path, default=Path("restore/results"))
    p.add_argument("--esrgan", help="weights of the enlarging network of the first version")
    p.add_argument("--only", type=int, help="only the first photos, for a quick try")
    a = p.parse_args()

    photos = {n: photo(a.photos, n) for n in PLATES}
    photos = {n: im for n, im in photos.items() if cast(lab(im)) <= 9}
    photos = dict(list(photos.items())[: a.only])
    print(f"{len(photos)} of {len(PLATES)} photographs have no strong color cast", flush=True)

    networks = {"dat2": Restorer("dat2"), "atd": Restorer("atd")} | ({"esrgan": Restorer(a.esrgan)} if a.esrgan else {})
    look, color, sizes = Look("cuda" if torch.cuda.is_available() else "cpu"), [], []
    for net in networks.values():
        net.enlarge(Image.new("RGB", (192, 192), "gray"))          # loads the weights, so that this is not part of the time
    for n, im in photos.items():
        truth, gray = lab(im), im.convert("L").convert("RGB")
        made = lab(networks["dat2"].colorize(gray))
        color.append({"photo": n, "gray": color_error(lab(gray), truth), "made": color_error(made, truth), "colorful": colorfulness(made), "colorful_truth": colorfulness(truth)})
        small = im.resize((im.width // 4, im.height // 4), Image.BICUBIC)
        buffer = io.BytesIO()
        small.save(buffer, "JPEG", quality=75)
        damaged = Image.open(buffer).convert("RGB")
        row = {"photo": n}
        for name in ("bicubic", *networks):
            start = time.time()
            big = damaged.resize(im.size, Image.BICUBIC) if name == "bicubic" else networks[name].enlarge(damaged)
            seconds = time.time() - start
            row[name] = {"psnr": psnr(big, im), "ssim": ssim(big, im), "look": look(big, im), "seconds": seconds}
        sizes.append(row)
        print(n, f"color error {color[-1]['gray']:.1f} -> {color[-1]['made']:.1f}", {k: round(v["look"], 3) for k, v in row.items() if k != "photo"}, flush=True)

    mean = lambda v: float(np.mean(list(v)))
    report = {"photos": len(photos), "color": {k: mean(c[k] for c in color) for k in ("gray", "made", "colorful", "colorful_truth")}
              | {"closer_than_gray": mean(c["made"] < c["gray"] for c in color)},
              "enlarge": {name: {k: mean(r[name][k] for r in sizes) for k in ("psnr", "ssim", "look", "seconds")} for name in ("bicubic", *networks)}, "each": {"color": color, "enlarge": sizes}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("photos", "color", "enlarge")}, indent=1))


if __name__ == "__main__":
    main()
