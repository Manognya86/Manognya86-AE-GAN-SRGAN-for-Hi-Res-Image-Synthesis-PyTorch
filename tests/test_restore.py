"""python -m pytest tests        The networks are replaced by simple stand-ins, so nothing is downloaded."""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore import evaluate  # noqa: E402
from restore.ddcolor import DDColor  # noqa: E402
from restore.pipeline import Restorer  # noqa: E402


class FourTimes(torch.nn.Module):
    """Repeats every pixel. Any seam between two tiles would show as a wrong pixel."""

    scale, supports_half = 4, False

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(1, 1)

    def forward(self, x):
        assert max(x.shape[-2:]) <= 192
        return x.repeat_interleave(4, 2).repeat_interleave(4, 3)


@pytest.fixture
def restorer():
    r = Restorer(device="cpu")
    r._up = FourTimes()
    r._color = lambda gray: torch.stack([torch.full(gray.shape[-2:], 20.0), torch.full(gray.shape[-2:], -10.0)])[None]
    return r


@pytest.fixture
def photo():
    y, x = np.mgrid[0:211, 0:317]
    return Image.fromarray(np.stack([(x * 0.7) % 256, (y * 1.1) % 256, (x + y) % 256], 2).astype(np.uint8))


@pytest.mark.parametrize("size", [(317, 211), (90, 60), (192, 193), (500, 40)])
def test_tiles_leave_no_seams(restorer, photo, size):
    small = photo.resize(size)
    big = np.asarray(restorer.enlarge(small), int)
    assert np.abs(big - np.asarray(small, int).repeat(4, 0).repeat(4, 1)).max() <= 1


def test_the_picture_keeps_its_shape(restorer, photo):
    assert restorer.restore(photo, scale=4).size == (4 * 317, 4 * 211)
    assert restorer.restore(photo, scale=2).size == (2 * 317, 2 * 211)
    assert restorer.restore(photo, scale=1).size == photo.size


def test_color_does_not_touch_the_brightness(restorer, photo):
    gray = photo.convert("L").convert("RGB")
    before, after = evaluate.lab(gray), evaluate.lab(restorer.colorize(gray))
    inside = (before[:, :, 0] > 30) & (before[:, :, 0] < 80)          # very dark and very light colors do not exist in RGB
    assert np.abs(before[:, :, 0] - after[:, :, 0])[inside].max() < 1.5
    assert np.abs(after[:, :, 1:].mean((0, 1)) - (20, -10)).max() < 3
    assert evaluate.colorfulness(before) < 0.5


def test_the_color_network_has_the_published_size():
    with torch.device("meta"):
        model = DDColor()
    assert sum(p.numel() for p in model.parameters()) == pytest.approx(227.9e6, rel=0.001)


def test_the_measures():
    a = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    assert evaluate.color_error(evaluate.lab(a), evaluate.lab(a)) == 0
    assert evaluate.ssim(a, a) == pytest.approx(1)
    assert evaluate.psnr(a, a) > 60 > evaluate.psnr(a, a.rotate(90))


def test_every_computer_gets_its_own_keys(tmp_path, monkeypatch):
    for name in ("SECRET_KEY", "JWT_SECRET_KEY", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    code = (Path(__file__).resolve().parents[1] / "local_settings.py").read_text(encoding="utf8").replace("\nload()\n", "\n")
    space = {"__file__": str(tmp_path / "local_settings.py")}
    exec(code, space)
    space["load"](tmp_path / "one.env")
    first = os.environ["SECRET_KEY"], os.environ["JWT_SECRET_KEY"]
    assert first[0] != first[1] and min(map(len, first)) == 64
    for name in ("SECRET_KEY", "JWT_SECRET_KEY"):
        monkeypatch.delenv(name)
    with open(tmp_path / "one.env", "a") as f:
        f.write('# comment = no\nDATABASE_URL="sqlite:///other.db"\n')
    space["load"](tmp_path / "one.env")                                        # the next start: the same keys
    assert (os.environ["SECRET_KEY"], os.environ["JWT_SECRET_KEY"]) == first and os.environ["DATABASE_URL"] == "sqlite:///other.db"


def test_the_web_page(restorer, photo, monkeypatch):
    from fastapi.testclient import TestClient

    from restore import app

    monkeypatch.setattr(app, "restorer", restorer)
    web, data = TestClient(app.app), io.BytesIO()
    photo.save(data, "PNG")
    assert "Restore old photographs" in web.get("/").text
    reply = web.post("/restore", files={"photo": ("a.png", data.getvalue())}, data={"color": "true", "scale": "2"})
    assert reply.headers["X-Size"] == "317x211 634x422" and Image.open(io.BytesIO(reply.content)).size == (634, 422)
    assert web.post("/restore", files={"photo": ("a.txt", b"no picture")}).status_code == 400
    assert web.post("/restore", files={"photo": ("a.png", data.getvalue())}, data={"scale": "3"}).status_code == 400
