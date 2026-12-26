"""DDColor, a network that gives black-and-white pictures their colors.

Kang et al., "DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders", ICCV 2023,
https://github.com/piddnad/DDColor, Apache License 2.0. This is a shorter version of the published
network, for use only and not for training. The layers have the original names, so that the published weights fit.

A ConvNeXt reads the picture. One decoder brings its features back to full size, a second one keeps
100 color queries that look at the picture and decide which colors belong to which kind of thing.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm, self.pwconv1, self.pwconv2 = nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    def __init__(self, depths=(3, 3, 27, 3), dims=(192, 384, 768, 1536)):
        super().__init__()
        self.downsample_layers = nn.ModuleList([nn.Sequential(nn.Conv2d(3, dims[0], 4, 4), ChannelNorm(dims[0], eps=1e-6))])
        self.downsample_layers.extend(nn.Sequential(ChannelNorm(a, eps=1e-6), nn.Conv2d(a, b, 2, 2)) for a, b in zip(dims, dims[1:]))
        self.stages = nn.ModuleList(nn.Sequential(*(Block(d) for _ in range(n))) for n, d in zip(depths, dims))
        for i, d in enumerate(dims):
            setattr(self, f"norm{i}", ChannelNorm(d, eps=1e-6))
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)       # part of the weights, not needed here

    def forward(self, x):
        out = []
        for i in range(4):
            x = self.stages[i](self.downsample_layers[i](x))
            out.append(getattr(self, f"norm{i}")(x))
        return out


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.arch = ConvNeXt()

    def forward(self, x):
        return self.arch(x)


class Enlarge(nn.Module):
    """Pixel shuffle, then a small blur against checkerboard patterns."""

    def __init__(self, a: int, b: int, scale: int = 2, norm: bool = True):
        super().__init__()
        self.conv = nn.Sequential(spectral_norm(nn.Conv2d(a, b * scale**2, 1, bias=not norm)), *([nn.BatchNorm2d(b * scale**2)] if norm else []))
        self.scale = scale

    def forward(self, x):
        x = F.pixel_shuffle(F.relu(self.conv(x)), self.scale)
        return F.avg_pool2d(F.pad(x, (1, 0, 1, 0), mode="replicate"), 2, stride=1)


class Join(nn.Module):
    def __init__(self, below: int, side: int, out: int):
        super().__init__()
        self.shuf, self.bn = Enlarge(below, out), nn.BatchNorm2d(side)
        self.conv = nn.Sequential(spectral_norm(nn.Conv2d(out + side, out, 3, padding=1, bias=False)), nn.ReLU(), nn.BatchNorm2d(out))

    def forward(self, below, side):
        return self.conv(F.relu(torch.cat([self.shuf(below), self.bn(side)], 1)))


class Cross(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.multihead_attn, self.norm = nn.MultiheadAttention(dim, heads), nn.LayerNorm(dim)

    def forward(self, x, place, picture, where):
        return self.norm(x + self.multihead_attn(x + place, picture + where, picture, need_weights=False)[0])


class Among(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.self_attn, self.norm = nn.MultiheadAttention(dim, heads), nn.LayerNorm(dim)

    def forward(self, x, place):
        return self.norm(x + self.self_attn(x + place, x + place, x, need_weights=False)[0])


class Feed(nn.Module):
    def __init__(self, dim: int, wide: int):
        super().__init__()
        self.linear1, self.linear2, self.norm = nn.Linear(dim, wide), nn.Linear(wide, dim), nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.linear2(F.relu(self.linear1(x))))


class Mlp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))

    def forward(self, x):
        return self.layers[2](F.relu(self.layers[1](F.relu(self.layers[0](x)))))


def waves(x: torch.Tensor, n: int) -> torch.Tensor:
    """Sine and cosine waves that tell the attention where in the picture a feature stands."""
    h, w = x.shape[-2:]
    y = (torch.arange(1, h + 1, device=x.device, dtype=torch.float32) / (h + 1e-6) * 2 * math.pi)[:, None].expand(h, w)
    z = (torch.arange(1, w + 1, device=x.device, dtype=torch.float32) / (w + 1e-6) * 2 * math.pi)[None].expand(h, w)
    t = 10000 ** (2 * (torch.arange(n, device=x.device, dtype=torch.float32) // 2) / n)
    both = [torch.stack(((p[..., None] / t)[..., 0::2].sin(), (p[..., None] / t)[..., 1::2].cos()), -1).flatten(-2) for p in (y, z)]
    return torch.cat(both, -1).view(h * w, 1, 2 * n).to(x.dtype)


class ColorDecoder(nn.Module):
    def __init__(self, sizes=(512, 512, 256), dim: int = 256, queries: int = 100, heads: int = 8, layers: int = 9):
        super().__init__()
        self.transformer_self_attention_layers = nn.ModuleList(Among(dim, heads) for _ in range(layers))
        self.transformer_cross_attention_layers = nn.ModuleList(Cross(dim, heads) for _ in range(layers))
        self.transformer_ffn_layers = nn.ModuleList(Feed(dim, 2048) for _ in range(layers))
        self.decoder_norm, self.color_embed = nn.LayerNorm(dim), Mlp(dim)
        self.query_feat, self.query_embed, self.level_embed = nn.Embedding(queries, dim), nn.Embedding(queries, dim), nn.Embedding(len(sizes), dim)
        self.input_proj, self.dim = nn.ModuleList(nn.Conv2d(s, dim, 1) for s in sizes), dim

    def forward(self, features, picture):
        n = picture.shape[0]
        where = [waves(f, self.dim // 2) for f in features]
        flat = [(p(f).flatten(2) + e[None, :, None]).permute(2, 0, 1) for p, f, e in zip(self.input_proj, features, self.level_embed.weight)]
        place, x = (e.weight[:, None].expand(-1, n, -1) for e in (self.query_embed, self.query_feat))
        for i, (cross, among, feed) in enumerate(zip(self.transformer_cross_attention_layers, self.transformer_self_attention_layers, self.transformer_ffn_layers)):
            k = i % len(features)
            x = feed(among(cross(x, place, flat[k], where[k]), place))
        return torch.einsum("bqc,bchw->bqhw", self.color_embed(self.decoder_norm(x).transpose(0, 1)), picture)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Join(1536, 768, 512), Join(512, 384, 512), Join(512, 192, 256)])
        self.last_shuf, self.color_decoder = Enlarge(256, 256, scale=4, norm=False), ColorDecoder()

    def forward(self, features):
        x, steps = features[3], []
        for layer, side in zip(self.layers, (features[2], features[1], features[0])):
            x = layer(x, side)
            steps.append(x)
        return self.color_decoder(steps, self.last_shuf(x))


class DDColor(nn.Module):
    """Gray picture (batch x 3 x height x width, 0 to 1) in, the two color channels of Lab out."""

    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()
        self.refine_net = nn.Sequential(nn.Sequential(spectral_norm(nn.Conv2d(103, 2, 1))))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, gray):
        x = (gray - self.mean) / self.std
        return self.refine_net(torch.cat([self.decoder(self.encoder(x)), x], 1))
