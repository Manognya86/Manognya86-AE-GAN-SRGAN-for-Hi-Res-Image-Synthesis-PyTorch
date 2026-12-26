"""The web page of version 2: drop an old photograph, compare before and after.

    python -m restore.app          then open http://127.0.0.1:8000

The picture stays on this computer.
"""
from __future__ import annotations

import argparse
import io
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .pipeline import Restorer

app, restorer, one_at_a_time, state = FastAPI(title="Restore old photographs"), None, threading.Lock(), {"part": 0, "parts": 0}
LARGEST = 1400          # longest side of the uploaded picture; the result is up to four times as large


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return (Path(__file__).parent / "page.html").read_text(encoding="utf8")


@app.get("/progress")
def progress() -> dict:
    return state


@app.post("/restore")
def restore(photo: UploadFile = File(...), color: bool = Form(True), scale: int = Form(4)) -> Response:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(photo.file.read()))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "This file is not a picture.")
    if scale not in (1, 2, 4):
        raise HTTPException(400, "The scale must be 1, 2 or 4.")
    image.thumbnail((LARGEST, LARGEST), Image.LANCZOS)
    with one_at_a_time:
        state.update(part=0, parts=0)
        start = time.time()
        out = restorer.restore(image, color=color, scale=scale, progress=lambda k, n: state.update(part=k, parts=n))
        took = time.time() - start
    data = io.BytesIO()
    out.save(data, "PNG", compress_level=1)
    return Response(data.getvalue(), media_type="image/png", headers={"X-Size": f"{image.width}x{image.height} {out.width}x{out.height}", "X-Seconds": f"{took:.1f}"})


def main() -> None:
    global restorer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--upscaler", default="dat2")
    a = p.parse_args()
    restorer = Restorer(a.upscaler)
    restorer.restore(Image.new("RGB", (64, 64), "gray"))          # load both networks now
    print(f"Open http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
