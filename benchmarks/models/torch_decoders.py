"""Trace neural decoders from integer codebooks to waveform samples."""
import math

import torch
from torch import nn
from torch.nn import functional as F

import snac_layers


class EncodecDecoderWrapper(nn.Module):
    def __init__(self, model, books):
        super().__init__()
        self.decoder = model.decoder
        self.codebook_weights = nn.ParameterList(
            nn.Parameter(model.quantizer.layers[i].codebook.embed.detach().squeeze(0).clone(), requires_grad=False)
            for i in range(books)
        )

    def forward(self, audio_codes, audio_scales):
        total = F.embedding(audio_codes[:, 0, :], self.codebook_weights[0])
        for i in range(1, len(self.codebook_weights)):
            total = total + F.embedding(audio_codes[:, i, :], self.codebook_weights[i])
        audio = self.decoder(total.permute(0, 2, 1))
        return audio * audio_scales.unsqueeze(-1).unsqueeze(-1)


class DACDecoderWrapper(nn.Module):
    def __init__(self, model, books):
        super().__init__()
        self.decoder = model.decoder
        quantizers = [model.quantizer.quantizers[i] for i in range(books)]
        self.codebook_embeddings = nn.ModuleList(q.codebook for q in quantizers)
        self.out_projs = nn.ModuleList(q.out_proj for q in quantizers)

    def forward(self, audio_codes):
        total = None
        for i, embed in enumerate(self.codebook_embeddings):
            values = self.out_projs[i](embed(audio_codes[:, i, :]).transpose(1, 2))
            total = values if total is None else total + values
        return self.decoder(total)


def load(codec, variant):
    if codec == "snac":
        from snac import SNAC
        source = f"hubertsiuzdak/snac_{variant}"
        model = SNAC.from_pretrained(source)
    elif codec == "encodec":
        from transformers import EncodecModel
        source = f"facebook/encodec_{variant}"
        model = EncodecModel.from_pretrained(source)
    else:
        from transformers import DacModel
        source = f"descript/dac_{variant}"
        model = DacModel.from_pretrained(source)
    return model.eval(), source


def trace(model, source, codec, books, opset, path):
    torch.manual_seed(1000 * books)
    snac = codec == "snac"
    cfg = model if snac else model.config
    hop = cfg.hop_length if snac else math.prod(
        cfg.upsampling_ratios if codec == "encodec" else cfg.downsampling_ratios)
    rate = cfg.sampling_rate / hop
    size = cfg.codebook_size
    bits = round(math.log2(size))
    info = dict(codec=codec, hf_model_id=source, sample_rate=cfg.sampling_rate,
                hop_length=hop, frame_rate_hz=rate, codebook_size=size,
                bits_per_codebook=bits, n_codebooks=books)
    batch = "batch" if snac else "batch_size"
    axes = {"audio_codes": {0: batch}, "audio_values": {0: batch, 2: "num_samples"}}
    if snac:
        strides = list(cfg.vq_strides[:books])
        multiple = math.lcm(strides[0], cfg.attn_window_size or 1)
        steps = math.ceil(math.ceil(rate) / multiple) * multiple
        wrapper = snac_layers.SNACDecoderWrapper(model, books)
        info.update(vq_strides=strides, codebook_dim=cfg.codebook_dim, t_base=steps,
                    bitrate_kbps=round(sum(bits * rate / s for s in strides) / 1000, 6),
                    bitrate_method="multi_rate_rvq", multi_rate_rvq="true")
    else:
        steps = 100
        axes["audio_codes"][2] = "time_steps"
        wrapper = (EncodecDecoderWrapper if codec == "encodec" else DACDecoderWrapper)(model, books)
        info.update(bitrate_kbps=books * bits * rate / 1000)

    wrapper.eval()
    codes = torch.randint(0, size, (1, books, steps))
    inputs = {"audio_codes": codes}
    if codec == "encodec":
        inputs["audio_scales"] = torch.ones(1)
        axes["audio_scales"] = {0: batch}
    if snac:
        snac_layers.prepare(wrapper, codes)

    args = tuple(inputs.values())
    with torch.no_grad():
        expected = wrapper(*args).numpy()
    torch.onnx.export(wrapper, args, str(path), dynamo=False, opset_version=opset,
                      input_names=list(inputs), output_names=["audio_values"], dynamic_axes=axes)
    return info, {k: v.numpy() for k, v in inputs.items()}, expected
