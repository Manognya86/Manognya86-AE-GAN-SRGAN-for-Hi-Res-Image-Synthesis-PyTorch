"""python -m restore old.jpg new.png               color, and four times as large
python -m restore old.jpg new.png --scale 1     only color
python -m restore old.jpg new.png --no-color    only enlarge"""
import argparse
import time
from pathlib import Path

from PIL import Image, ImageOps

from .pipeline import UPSCALERS, Restorer

p = argparse.ArgumentParser(prog="restore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("source", type=Path)
p.add_argument("target", type=Path)
p.add_argument("--no-color", action="store_true")
p.add_argument("--scale", type=int, default=4, choices=(1, 2, 4))
p.add_argument("--upscaler", default="dat2", help=f"{', '.join(UPSCALERS)} or a file")
a = p.parse_args()
start = time.time()
picture = ImageOps.exif_transpose(Image.open(a.source)).convert("RGB")
result = Restorer(a.upscaler).restore(picture, color=not a.no_color, scale=a.scale, progress=lambda k, n: print(f"\rpart {k} of {n}", end="", flush=True))
result.save(a.target)
print(f"\n{picture.width} x {picture.height} -> {result.width} x {result.height} in {time.time() - start:.1f} s: {a.target}")
