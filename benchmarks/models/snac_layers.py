"""SNAC tracing layers for local attention, fixed noise and multi-rate codes."""
from types import MethodType

import torch
from torch import nn


def snake(self, x):
    return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


def rotate(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def attention(self, x):
    """Fold windows and heads into the batch axis for 3-D matrix products."""
    batch, channels, length = x.shape
    y = self.norm(x.transpose(1, 2))
    windows, width = length // self.window_size, self.window_size
    heads = self.heads
    depth = channels // heads
    groups = batch * windows
    count = groups * heads
    q, k, v = self.to_qkv(y).chunk(3, dim=-1)

    def split(z):
        grouped = z.view(batch, windows, width, heads, depth).permute(0, 1, 3, 2, 4)
        return grouped.reshape(count, width, depth)

    q, k, v = split(q), split(k), split(v)
    if hasattr(self, "_rotary_cos"):
        q = q * self._rotary_cos + rotate(q) * self._rotary_sin
        k = k * self._rotary_cos + rotate(k) * self._rotary_sin
    weights = torch.bmm(q * float(depth) ** -0.5, k.transpose(1, 2))
    out = torch.bmm(weights.softmax(dim=-1), v)
    out = out.reshape(groups, heads, width, depth).permute(0, 2, 1, 3).reshape(batch, length, channels)
    return self.to_out(out).transpose(1, 2) + x


def noise(self, x):
    return x + self._fixed_noise * self.linear(x)


@torch.no_grad()
def prepare(wrapper, codes):
    lengths = {}
    handles = []

    def remember(layer, inputs, output):
        lengths[layer] = inputs[0].shape[-1]

    for layer in wrapper.modules():
        kind = type(layer).__name__
        if kind == "Snake1d":
            layer.forward = MethodType(snake, layer)
        elif kind == "LocalMHA":
            if layer.rel_pos is not None:
                freq = layer.rel_pos.inv_freq.detach()
                phases = torch.outer(torch.arange(layer.window_size, dtype=freq.dtype), freq)
                phases = torch.cat((phases, phases), dim=-1)
                layer.register_buffer("_rotary_cos", phases.cos().unsqueeze(0))
                layer.register_buffer("_rotary_sin", phases.sin().unsqueeze(0))
                layer.rel_pos = None
            layer.forward = MethodType(attention, layer)
        elif kind == "NoiseBlock":
            handles.append(layer.register_forward_hook(remember))

    if handles:
        wrapper(codes)
        for handle in handles:
            handle.remove()
        rng = torch.Generator().manual_seed(54321)
        for layer, length in lengths.items():
            layer.register_buffer("_fixed_noise", torch.randn(1, 1, length, generator=rng))
            layer.forward = MethodType(noise, layer)


class SNACDecoderWrapper(nn.Module):
    def __init__(self, model, books):
        super().__init__()
        self.quantizers = nn.ModuleList(model.quantizer.quantizers[i] for i in range(books))
        self.decoder = model.decoder

    def forward(self, audio_codes):
        length = audio_codes.shape[2]
        total = None
        for i, q in enumerate(self.quantizers):
            stride = int(q.stride)
            codes = audio_codes[:, i, :]
            if stride > 1:
                codes = codes[:, ::stride]
            values = q.out_proj(q.decode_code(codes))
            if stride > 1:
                values = values.repeat_interleave(stride, dim=-1)[..., :length]
            total = values if total is None else total + values
        return self.decoder(total)
