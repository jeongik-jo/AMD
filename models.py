"""
DDGAN-like models.py for AMD code.

Drop-in public API:
    gen(x_tp1, t) -> x0_like
    gen(x_tp1, t, z=None) -> x0_like       optional DDGAN latent
    dis(x0_like, t) -> logit               when hp.cond_dis=False
    dis(x0_like, x_tp1, t) -> logit         when hp.cond_dis=True

This is intentionally close to NVlabs/denoising-diffusion-gan:
    G: NCSN++/BigGAN U-Net, positional t embedding, latent z mapping, AdaGN.
    D: DDGAN DownConvBlock stack, t bias in each block, minibatch stddev head.

The FIR downsampler / upsampler is kept in the user's requested explicit 1-3-3-1 style.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import _calculate_fan_in_and_fan_out

import hyperparameters as hp


# =========================================================
# Hyperparameter helpers
# =========================================================


def _get(name: str, default):
    return getattr(hp, name, default)


def _get_any(names: Sequence[str], default):
    for name in names:
        if hasattr(hp, name):
            return getattr(hp, name)
    return default


def _as_tuple(value, default: Sequence[int] = ()) -> Tuple[int, ...]:
    if value is None:
        value = default
    if isinstance(value, str):
        value = value.replace("[", "").replace("]", "")
        value = value.replace("(", "").replace(")", "")
        value = value.replace(",", " ").split()
    if isinstance(value, int):
        return (int(value),)
    return tuple(int(v) for v in value)


def _as_resolution_tuple(value, default: Sequence[int] = ()) -> Tuple[int, ...]:
    return _as_tuple(value, default)


def _num_groups(ch: int, requested: Optional[int] = None) -> int:
    ch = int(ch)
    if requested is None:
        requested = min(ch // 4, 32)
    requested = max(1, int(requested))
    g = min(requested, ch)
    while g > 1 and ch % g != 0:
        g -= 1
    return max(1, g)


def _is_power_of_two(x: int) -> bool:
    x = int(x)
    return x > 0 and (x & (x - 1)) == 0


def _default_ch_mult(res: int) -> Tuple[int, ...]:
    # DDGAN official 256 configs use 1 1 2 2 4 4.
    # For 128 this also lands at 4x4; for 64/32 use the CIFAR-like shorter path.
    res = int(res)
    if res == 256:
        return (1, 1, 2, 2, 4, 4)
    if res == 128:
        return (1, 2, 2, 4, 4)
    if res == 64:
        return (1, 2, 2, 2)
    if res == 32:
        return (1, 2, 2, 2)
    levels = max(1, int(math.log2(res)) - 2)
    return tuple(min(2 ** max(0, i - 1), 4) for i in range(levels))


# =========================================================
# Global config
# =========================================================


IMG_RES = int(_get_any(["img_res", "image_size"], 128))
IMG_CHN = int(_get_any(["img_chn", "num_channels", "in_channels"], 3))
IMG_SCL = float(_get("img_scl", math.sqrt(3.0)))
COND_DIS = bool(_get("cond_dis", False))

# Generator defaults follow the DDGAN README command style.
GEN_BASE_CH = int(_get_any(["num_channels_dae", "gen_base_ch"], 64))
GEN_CH_MULT = _as_tuple(_get_any(["ch_mult", "gen_ch_mult"], _default_ch_mult(IMG_RES)))
GEN_NUM_RES_BLOCKS = int(_get_any(["num_res_blocks", "gen_num_res_blocks"], 2))
GEN_ATTN_RESOLUTIONS = _as_resolution_tuple(_get_any(["attn_resolutions", "gen_attn_resolutions"], (16,)))
GEN_DROPOUT = float(_get("dropout", _get("gen_dropout", 0.0)))
GEN_RESAMP_WITH_CONV = bool(_get("resamp_with_conv", True))
GEN_SKIP_RESCALE = bool(_get("skip_rescale", True))
GEN_FIR = bool(_get("fir", True))
GEN_RESBLOCK_TYPE = str(_get("resblock_type", "biggan")).lower()
GEN_PROGRESSIVE = str(_get("progressive", "none")).lower()             # DDGAN default: none
GEN_PROGRESSIVE_INPUT = str(_get("progressive_input", "residual")).lower() # DDGAN default: residual
GEN_PROGRESSIVE_COMBINE = str(_get("progressive_combine", "sum")).lower()
GEN_EMBEDDING_TYPE = str(_get("embedding_type", "positional")).lower()  # positional | fourier
GEN_FOURIER_SCALE = float(_get("fourier_scale", 16.0))
GEN_CONDITIONAL = bool(_get("conditional", True))
GEN_NZ = int(_get("nz", 100))
GEN_Z_EMB_DIM = int(_get("z_emb_dim", 256))
GEN_N_MLP = int(_get("n_mlp", 4))
GEN_USE_Z = bool(_get("gen_z", True))
GEN_USE_T = bool(_get("gen_t", True))
GEN_NOT_USE_TANH = bool(_get("not_use_tanh", False))
GEN_OUTPUT_SCALE = float(_get("gen_output_scale", IMG_SCL))
GEN_USE_CHECKPOINT = bool(_get_any(["gen_checkpoint", "use_checkpoint"], False))

# Discriminator defaults follow DDGAN's small/large discriminator files.
DIS_NGF = int(_get_any(["ngf", "dis_base_ch"], 64))
DIS_TIME_EMB_DIM = int(_get_any(["t_emb_dim", "dis_time_embed_dim"], 256))
DIS_ARCH = str(_get("dis_arch", "auto")).lower()  # auto | small | large
DIS_USE_FIR = bool(_get_any(["dis_fir", "fir"], True))
DIS_MBSTD_GROUP = int(_get_any(["dis_stddev_group", "dis_mbstd_group"], 4))
DIS_MBSTD_FEAT = int(_get_any(["dis_stddev_feat", "dis_mbstd_feat"], 1))


# =========================================================
# DDGAN-style initialization / layers
# =========================================================


def _variance_scaling_init_(tensor: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    # Same fan_avg uniform family used by DDGAN dense_layer.py.
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    fan = (fan_in + fan_out) / 2.0
    scale = 1e-10 if float(scale) == 0.0 else float(scale)
    bound = math.sqrt(3.0 * scale / max(1.0, fan))
    with torch.no_grad():
        return tensor.uniform_(-bound, bound)


def dense(in_ch: int, out_ch: int, init_scale: float = 1.0, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(int(in_ch), int(out_ch), bias=bool(bias))
    _variance_scaling_init_(layer.weight, init_scale)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def conv2d(
    in_ch: int,
    out_ch: int,
    kernel_size=3,
    stride: int = 1,
    padding: Optional[int] = None,
    bias: bool = True,
    init_scale: float = 1.0,
) -> nn.Conv2d:
    if isinstance(kernel_size, tuple):
        k = int(kernel_size[0])
    else:
        k = int(kernel_size)
    if padding is None:
        padding = k // 2
    layer = nn.Conv2d(
        int(in_ch),
        int(out_ch),
        kernel_size=kernel_size,
        stride=int(stride),
        padding=int(padding),
        bias=bool(bias),
    )
    _variance_scaling_init_(layer.weight, init_scale)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def conv1x1(in_ch: int, out_ch: int, bias: bool = True, init_scale: float = 1.0) -> nn.Conv2d:
    return conv2d(in_ch, out_ch, kernel_size=1, padding=0, bias=bias, init_scale=init_scale)


def conv3x3(in_ch: int, out_ch: int, bias: bool = True, init_scale: float = 1.0) -> nn.Conv2d:
    return conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=bias, init_scale=init_scale)


def checkpoint_if_needed(fn, args, use_checkpoint: bool):
    if not use_checkpoint:
        return fn(*args)
    if not any(torch.is_tensor(a) and a.requires_grad for a in args):
        return fn(*args)
    try:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(fn, *args, use_reentrant=False)
    except TypeError:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(fn, *args)


# =========================================================
# Time / latent embeddings
# =========================================================


def _time_vector(t, batch: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if t is None:
        raise ValueError("t is required: use gen(x_tp1, t) and dis(x, t).")
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=device)
    t = t.to(device=device, dtype=dtype).view(-1)
    if t.numel() == 1:
        t = t.expand(batch)
    if t.numel() != batch:
        raise ValueError(f"Expected t to contain 1 or {batch} values, got {t.numel()}.")
    return t


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, max_positions: int = 10_000) -> torch.Tensor:
    # DDPM / DDGAN positional timestep embedding.
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    emb = math.log(max_positions) / max(half_dim - 1, 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1), mode="constant")
    return emb


class GaussianFourierProjection(nn.Module):
    def __init__(self, embedding_size: int = 256, scale: float = 16.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(int(embedding_size)) * float(scale), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x.float()[:, None] * self.W[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class DDGANTimeEmbedding(nn.Module):
    def __init__(self, base_dim: int, out_dim: int, embedding_type: str = "positional", act: Optional[nn.Module] = None):
        super().__init__()
        self.base_dim = int(base_dim)
        self.out_dim = int(out_dim)
        self.embedding_type = str(embedding_type).lower()
        self.act = act if act is not None else nn.SiLU()

        if self.embedding_type == "fourier":
            self.fourier = GaussianFourierProjection(self.base_dim, GEN_FOURIER_SCALE)
            in_dim = 2 * self.base_dim
        elif self.embedding_type == "positional":
            self.fourier = None
            in_dim = self.base_dim
        else:
            raise ValueError("embedding_type must be 'positional' or 'fourier'.")

        self.lin1 = dense(in_dim, self.out_dim)
        self.lin2 = dense(self.out_dim, self.out_dim)

    def forward(self, t, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = _time_vector(t, batch, device, dtype=torch.float32)
        if self.embedding_type == "fourier":
            emb = self.fourier(torch.log(t.clamp_min(1e-8)))
        else:
            emb = get_timestep_embedding(t, self.base_dim)
        emb = self.lin1(emb)
        emb = self.lin2(self.act(emb))
        return emb.to(dtype=dtype)


class TimestepEmbeddingD(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int, output_dim: int, act: Optional[nn.Module] = None):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.act = act if act is not None else nn.LeakyReLU(0.2)
        self.main = nn.Sequential(
            dense(embedding_dim, hidden_dim),
            self.act,
            dense(hidden_dim, output_dim),
        )

    def forward(self, t, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = _time_vector(t, batch, device, dtype=torch.float32)
        temb = get_timestep_embedding(t, self.embedding_dim)
        temb = self.main(temb)
        return temb.to(dtype=dtype)


class PixelNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-8)


class AdaptiveGroupNorm(nn.Module):
    def __init__(self, channels: int, style_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), int(channels), affine=False, eps=1e-6)
        self.style = dense(int(style_dim), int(channels) * 2)
        with torch.no_grad():
            self.style.bias[:channels].fill_(1.0)
            self.style.bias[channels:].zero_()

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        style = self.style(style).type(x.dtype)[:, :, None, None]
        gamma, beta = style.chunk(2, dim=1)
        return gamma * self.norm(x.float()).type(x.dtype) + beta


class GroupNorm32(nn.GroupNorm):
    def __init__(self, channels: int):
        super().__init__(_num_groups(channels), int(channels), eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(dtype=x.dtype)


# =========================================================
# FIR resampling, user's requested style
# =========================================================


class FIR2d(nn.Module):
    @staticmethod
    def _blur_1331(x: torch.Tensor, pad: Tuple[int, int, int, int]) -> torch.Tensor:
        x = F.pad(x, pad, mode="replicate")
        x = x[:, :, :, 0:-3] + 3.0 * x[:, :, :, 1:-2] + 3.0 * x[:, :, :, 2:-1] + x[:, :, :, 3:]
        x = x[:, :, 0:-3, :] + 3.0 * x[:, :, 1:-2, :] + 3.0 * x[:, :, 2:-1, :] + x[:, :, 3:, :]
        return x * (1.0 / 64.0)

    def down(self, x: torch.Tensor) -> torch.Tensor:
        x = self._blur_1331(x, pad=(1, 1, 1, 1))
        return x[:, :, ::2, ::2].contiguous()

    def up(self, x: torch.Tensor) -> torch.Tensor:
        # FIR upsample: nearest 2x upsample followed by explicit 1-3-3-1 blur.
        # Constant images remain constant because the separable kernel sums to 64.
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self._blur_1331(x, pad=(1, 2, 1, 2)).contiguous()


class Downsample(nn.Module):
    def __init__(self, use_fir: bool = True):
        super().__init__()
        self.use_fir = bool(use_fir)
        self.fir = FIR2d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fir:
            return self.fir.down(x)
        return F.avg_pool2d(x, kernel_size=2, stride=2)


class Upsample(nn.Module):
    def __init__(self, use_fir: bool = True):
        super().__init__()
        self.use_fir = bool(use_fir)
        self.fir = FIR2d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fir:
            return self.fir.up(x)
        return F.interpolate(x, scale_factor=2, mode="nearest")


# =========================================================
# Generator: DDGAN NCSN++ / BigGAN-AdaGN U-Net
# =========================================================


class NIN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, init_scale: float = 1.0):
        super().__init__()
        self.conv = conv1x1(in_ch, out_ch, init_scale=init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttnBlockpp(nn.Module):
    def __init__(self, channels: int, skip_rescale: bool = True, init_scale: float = 0.0):
        super().__init__()
        self.norm = GroupNorm32(channels)
        self.q = NIN(channels, channels)
        self.k = NIN(channels, channels)
        self.v = NIN(channels, channels)
        self.proj = NIN(channels, channels, init_scale=init_scale)
        self.skip_rescale = bool(skip_rescale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.norm(x)
        q = self.q(normed).reshape(b, c, h * w)
        k = self.k(normed).reshape(b, c, h * w)
        v = self.v(normed).reshape(b, c, h * w)

        attn = torch.einsum("bcn,bcm->bnm", q, k) * (c ** -0.5)
        attn = F.softmax(attn.float(), dim=-1).type(x.dtype)
        out = torch.einsum("bnm,bcm->bcn", attn, v).reshape(b, c, h, w)
        out = self.proj(out)
        if self.skip_rescale:
            return (x + out) * (1.0 / math.sqrt(2.0))
        return x + out


class DDGANResnetBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: Optional[int] = None,
        temb_dim: Optional[int] = None,
        zemb_dim: Optional[int] = None,
        up: bool = False,
        down: bool = False,
        dropout: float = 0.0,
        skip_rescale: bool = True,
        init_scale: float = 0.0,
        one_adagn: bool = False,
    ):
        super().__init__()
        out_ch = int(out_ch or in_ch)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.up = bool(up)
        self.down = bool(down)
        self.skip_rescale = bool(skip_rescale)
        self.one_adagn = bool(one_adagn)
        self.act = nn.SiLU()

        self.norm0 = AdaptiveGroupNorm(self.in_ch, zemb_dim)
        self.conv0 = conv3x3(self.in_ch, self.out_ch)
        self.temb_proj = dense(temb_dim, self.out_ch) if temb_dim is not None else None
        if self.one_adagn:
            self.norm1 = GroupNorm32(self.out_ch)
        else:
            self.norm1 = AdaptiveGroupNorm(self.out_ch, zemb_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.conv1 = conv3x3(self.out_ch, self.out_ch, init_scale=init_scale)
        self.skip = conv1x1(self.in_ch, self.out_ch) if (self.in_ch != self.out_ch or self.up or self.down) else nn.Identity()

        # Important DDGAN-style correction:
        # upsample now follows GEN_FIR instead of always using nearest-only.
        self.upsample = Upsample(use_fir=GEN_FIR)
        self.downsample = Downsample(use_fir=GEN_FIR)

    def _forward(self, x: torch.Tensor, temb: Optional[torch.Tensor], zemb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm0(x, zemb))
        x_skip = x

        if self.up:
            h = self.upsample(h)
            x_skip = self.upsample(x_skip)
        elif self.down:
            h = self.downsample(h)
            x_skip = self.downsample(x_skip)

        h = self.conv0(h)
        if temb is not None and self.temb_proj is not None:
            h = h + self.temb_proj(self.act(temb)).type(h.dtype)[:, :, None, None]

        if self.one_adagn:
            h = self.act(self.norm1(h))
        else:
            h = self.act(self.norm1(h, zemb))
        h = self.dropout(h)
        h = self.conv1(h)

        x_skip = self.skip(x_skip)
        if self.skip_rescale:
            return (x_skip + h) * (1.0 / math.sqrt(2.0))
        return x_skip + h

    def forward(self, x: torch.Tensor, temb: Optional[torch.Tensor], zemb: torch.Tensor) -> torch.Tensor:
        return checkpoint_if_needed(self._forward, (x, temb, zemb), GEN_USE_CHECKPOINT)


class InputSkipCombine(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, method: str = "sum"):
        super().__init__()
        self.proj = conv1x1(in_ch, out_ch)
        self.method = str(method).lower()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.method == "cat":
            return torch.cat([x, y], dim=1)
        if self.method == "sum":
            return x + y
        raise ValueError("progressive_combine must be 'sum' or 'cat'.")


class ResidualPyramidDownsample(nn.Module):
    """DDGAN / NCSN++ progressive_input='residual'.

    Official DDGAN uses a downsample with convolution on the input pyramid,
    then combines it with the current feature map by residual addition.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = Downsample(use_fir=GEN_FIR)
        self.conv = conv3x3(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.down(x))


class ResidualPyramidUpsample(nn.Module):
    """DDGAN / NCSN++ progressive='residual' support.

    This is not the DDGAN default for the generator output path, but the
    official implementation supports it, so this file keeps the option valid.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = Upsample(use_fir=GEN_FIR)
        self.conv = conv3x3(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class DDGANNCSNppGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        if not _is_power_of_two(IMG_RES):
            raise ValueError("hp.img_res / hp.image_size must be a power of two.")
        if GEN_PROGRESSIVE not in {"none", "output_skip", "residual"}:
            raise ValueError("progressive must be 'none', 'output_skip', or 'residual'.")
        if GEN_PROGRESSIVE_INPUT not in {"none", "input_skip", "residual"}:
            raise ValueError("progressive_input must be 'none', 'input_skip', or 'residual'.")
        if GEN_PROGRESSIVE_COMBINE not in {"sum", "cat"}:
            raise ValueError("progressive_combine must be 'sum' or 'cat'.")

        self.nf = GEN_BASE_CH
        self.ch_mult = GEN_CH_MULT
        self.num_resolutions = len(GEN_CH_MULT)
        self.all_resolutions = [IMG_RES // (2 ** i) for i in range(self.num_resolutions)]
        if min(self.all_resolutions) < 2:
            raise ValueError(f"ch_mult={GEN_CH_MULT} is too deep for img_res={IMG_RES}.")
        self.act = nn.SiLU()
        self.temb_dim = GEN_BASE_CH * 4
        self.one_adagn = GEN_RESBLOCK_TYPE == "biggan_oneadagn"

        self.time_embed = DDGANTimeEmbedding(
            base_dim=GEN_BASE_CH,
            out_dim=self.temb_dim,
            embedding_type=GEN_EMBEDDING_TYPE,
            act=self.act,
        )

        mapping_layers = [PixelNorm(), dense(GEN_NZ, GEN_Z_EMB_DIM), self.act]
        for _ in range(GEN_N_MLP):
            mapping_layers += [dense(GEN_Z_EMB_DIM, GEN_Z_EMB_DIM), self.act]
        self.z_transform = nn.Sequential(*mapping_layers)

        self.input_conv = conv3x3(IMG_CHN, GEN_BASE_CH)

        self.down_levels = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.input_skip_downs = nn.ModuleList()
        self.input_skip_combiners = nn.ModuleList()
        self.input_residual_downs = nn.ModuleList()

        hs_c = [GEN_BASE_CH]
        in_ch = GEN_BASE_CH
        input_pyramid_ch = IMG_CHN

        for i_level, mult in enumerate(GEN_CH_MULT):
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            out_ch = GEN_BASE_CH * int(mult)
            for _ in range(GEN_NUM_RES_BLOCKS):
                level_blocks.append(
                    DDGANResnetBlock(
                        in_ch=in_ch,
                        out_ch=out_ch,
                        temb_dim=self.temb_dim,
                        zemb_dim=GEN_Z_EMB_DIM,
                        dropout=GEN_DROPOUT,
                        skip_rescale=GEN_SKIP_RESCALE,
                        init_scale=0.0,
                        one_adagn=self.one_adagn,
                    )
                )
                in_ch = out_ch
                if self.all_resolutions[i_level] in GEN_ATTN_RESOLUTIONS:
                    level_attns.append(AttnBlockpp(in_ch, skip_rescale=GEN_SKIP_RESCALE, init_scale=0.0))
                else:
                    level_attns.append(nn.Identity())
                hs_c.append(in_ch)
            self.down_levels.append(nn.ModuleDict({"blocks": level_blocks, "attns": level_attns}))

            if i_level != self.num_resolutions - 1:
                if GEN_RESBLOCK_TYPE == "ddpm":
                    self.downsamples.append(nn.Sequential(Downsample(use_fir=GEN_FIR), conv3x3(in_ch, in_ch)))
                else:
                    self.downsamples.append(
                        DDGANResnetBlock(
                            in_ch=in_ch,
                            out_ch=in_ch,
                            temb_dim=self.temb_dim,
                            zemb_dim=GEN_Z_EMB_DIM,
                            down=True,
                            dropout=GEN_DROPOUT,
                            skip_rescale=GEN_SKIP_RESCALE,
                            init_scale=0.0,
                            one_adagn=self.one_adagn,
                        )
                    )
                if GEN_PROGRESSIVE_INPUT == "input_skip":
                    self.input_skip_downs.append(Downsample(use_fir=GEN_FIR))
                    self.input_skip_combiners.append(InputSkipCombine(input_pyramid_ch, in_ch, GEN_PROGRESSIVE_COMBINE))
                    if GEN_PROGRESSIVE_COMBINE == "cat":
                        in_ch *= 2
                    input_pyramid_ch = IMG_CHN
                elif GEN_PROGRESSIVE_INPUT == "residual":
                    self.input_residual_downs.append(ResidualPyramidDownsample(input_pyramid_ch, in_ch))
                    input_pyramid_ch = in_ch
                hs_c.append(in_ch)

        self.middle_block1 = DDGANResnetBlock(
            in_ch=in_ch,
            out_ch=in_ch,
            temb_dim=self.temb_dim,
            zemb_dim=GEN_Z_EMB_DIM,
            dropout=GEN_DROPOUT,
            skip_rescale=GEN_SKIP_RESCALE,
            init_scale=0.0,
            one_adagn=self.one_adagn,
        )
        self.middle_attn = AttnBlockpp(in_ch, skip_rescale=GEN_SKIP_RESCALE, init_scale=0.0)
        self.middle_block2 = DDGANResnetBlock(
            in_ch=in_ch,
            out_ch=in_ch,
            temb_dim=self.temb_dim,
            zemb_dim=GEN_Z_EMB_DIM,
            dropout=GEN_DROPOUT,
            skip_rescale=GEN_SKIP_RESCALE,
            init_scale=0.0,
            one_adagn=self.one_adagn,
        )

        self.up_levels = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.pyramid_norms = nn.ModuleList()
        self.pyramid_convs = nn.ModuleList()
        self.pyramid_residual_norms = nn.ModuleList()
        self.pyramid_residual_convs = nn.ModuleList()
        self.pyramid_residual_upsamples = nn.ModuleList()
        pyramid_ch = 0

        for i_level in reversed(range(self.num_resolutions)):
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            out_ch = GEN_BASE_CH * int(GEN_CH_MULT[i_level])
            for _ in range(GEN_NUM_RES_BLOCKS + 1):
                skip_ch = hs_c.pop()
                level_blocks.append(
                    DDGANResnetBlock(
                        in_ch=in_ch + skip_ch,
                        out_ch=out_ch,
                        temb_dim=self.temb_dim,
                        zemb_dim=GEN_Z_EMB_DIM,
                        dropout=GEN_DROPOUT,
                        skip_rescale=GEN_SKIP_RESCALE,
                        init_scale=0.0,
                        one_adagn=self.one_adagn,
                    )
                )
                in_ch = out_ch
                if self.all_resolutions[i_level] in GEN_ATTN_RESOLUTIONS:
                    level_attns.append(AttnBlockpp(in_ch, skip_rescale=GEN_SKIP_RESCALE, init_scale=0.0))
                else:
                    level_attns.append(nn.Identity())
            self.up_levels.append(nn.ModuleDict({"blocks": level_blocks, "attns": level_attns, "level": nn.ModuleList()}))

            if GEN_PROGRESSIVE == "output_skip":
                self.pyramid_norms.append(GroupNorm32(in_ch))
                self.pyramid_convs.append(conv3x3(in_ch, IMG_CHN, init_scale=0.0))
            elif GEN_PROGRESSIVE == "residual":
                if i_level == self.num_resolutions - 1:
                    self.pyramid_residual_norms.append(GroupNorm32(in_ch))
                    self.pyramid_residual_convs.append(conv3x3(in_ch, in_ch, init_scale=0.0))
                    pyramid_ch = in_ch
                else:
                    self.pyramid_residual_upsamples.append(ResidualPyramidUpsample(pyramid_ch, in_ch))
                    pyramid_ch = in_ch

            if i_level != 0:
                if GEN_RESBLOCK_TYPE == "ddpm":
                    # Important DDGAN-style correction:
                    # DDPM-style explicit upsample branch also follows GEN_FIR.
                    self.upsamples.append(nn.Sequential(Upsample(use_fir=GEN_FIR), conv3x3(in_ch, in_ch)))
                else:
                    self.upsamples.append(
                        DDGANResnetBlock(
                            in_ch=in_ch,
                            out_ch=in_ch,
                            temb_dim=self.temb_dim,
                            zemb_dim=GEN_Z_EMB_DIM,
                            up=True,
                            dropout=GEN_DROPOUT,
                            skip_rescale=GEN_SKIP_RESCALE,
                            init_scale=0.0,
                            one_adagn=self.one_adagn,
                        )
                    )

        if hs_c:
            raise RuntimeError("Internal DDGAN U-Net channel bookkeeping error.")

        if GEN_PROGRESSIVE != "output_skip":
            self.out_norm = GroupNorm32(in_ch)
            self.out_conv = conv3x3(in_ch, IMG_CHN, init_scale=0.0)
        self.pyramid_upsample = Upsample(use_fir=GEN_FIR)

    def _make_z(self, x: torch.Tensor, z: Optional[torch.Tensor]) -> torch.Tensor:
        if not GEN_USE_Z:
            # hp.gen_z=False: deterministic generator.
            # Keep the z/AdaGN pathway structurally intact, but feed the same
            # nonzero latent every time instead of stochastic noise. We ignore
            # any externally supplied z to make the flag authoritative.
            return torch.ones(x.shape[0], GEN_NZ, device=x.device, dtype=x.dtype)

        # hp.gen_z=True: DDGAN-style stochastic latent.
        # If z is supplied by the sampler, reuse it. This allows keeping the
        # same z across all reverse steps in one generation chain.
        if z is None:
            z = torch.randn(x.shape[0], GEN_NZ, device=x.device, dtype=x.dtype)
        else:
            z = z.to(device=x.device, dtype=x.dtype).view(x.shape[0], -1)
            if z.shape[1] != GEN_NZ:
                raise ValueError(f"Expected z with {GEN_NZ} dims, got {z.shape[1]}.")
        return z

    def _bound_output(self, h: torch.Tensor) -> torch.Tensor:
        if GEN_NOT_USE_TANH:
            return h
        return GEN_OUTPUT_SCALE * torch.tanh(h)

    def forward(self, x: torch.Tensor, t, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Generator expects BCHW input, got {tuple(x.shape)}.")
        if x.shape[1] != IMG_CHN:
            raise ValueError(f"Generator expected {IMG_CHN} channels, got {x.shape[1]}.")

        batch = x.shape[0]
        if not GEN_USE_T:
            t = torch.zeros(batch, device=x.device, dtype=torch.float32)
        temb = self.time_embed(t, batch=batch, device=x.device, dtype=x.dtype) if GEN_CONDITIONAL else None
        zemb = self.z_transform(self._make_z(x, z)).type(x.dtype)

        hs = [self.input_conv(x)]
        h = hs[-1]
        input_pyramid = x
        downsample_idx = 0
        input_skip_idx = 0
        input_residual_idx = 0

        for i_level, level in enumerate(self.down_levels):
            for block, attn in zip(level["blocks"], level["attns"]):
                h = block(h, temb, zemb)
                h = attn(h)
                hs.append(h)

            if i_level != self.num_resolutions - 1:
                down = self.downsamples[downsample_idx]
                if isinstance(down, DDGANResnetBlock):
                    h = down(h, temb, zemb)
                else:
                    h = down(h)

                if GEN_PROGRESSIVE_INPUT == "input_skip":
                    input_pyramid = self.input_skip_downs[input_skip_idx](input_pyramid)
                    h = self.input_skip_combiners[input_skip_idx](input_pyramid, h)
                    input_skip_idx += 1
                elif GEN_PROGRESSIVE_INPUT == "residual":
                    input_pyramid = self.input_residual_downs[input_residual_idx](input_pyramid)
                    input_residual_idx += 1
                    if GEN_SKIP_RESCALE:
                        h = (input_pyramid + h) * (1.0 / math.sqrt(2.0))
                    else:
                        h = input_pyramid + h
                    input_pyramid = h

                hs.append(h)
                downsample_idx += 1

        h = self.middle_block1(h, temb, zemb)
        h = self.middle_attn(h)
        h = self.middle_block2(h, temb, zemb)

        pyramid = None
        upsample_idx = 0
        pyramid_idx = 0
        pyramid_res_norm_idx = 0
        pyramid_res_up_idx = 0

        for rev_i, level in enumerate(self.up_levels):
            for block, attn in zip(level["blocks"], level["attns"]):
                skip = hs.pop()
                if h.shape[-2:] != skip.shape[-2:]:
                    h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
                h = torch.cat([h, skip], dim=1)
                h = block(h, temb, zemb)
                h = attn(h)

            if GEN_PROGRESSIVE == "output_skip":
                out = self.pyramid_convs[pyramid_idx](self.act(self.pyramid_norms[pyramid_idx](h)))
                if pyramid is None:
                    pyramid = out
                else:
                    pyramid = self.pyramid_upsample(pyramid)
                    if pyramid.shape[-2:] != out.shape[-2:]:
                        pyramid = F.interpolate(pyramid, size=out.shape[-2:], mode="nearest")
                    pyramid = pyramid + out
                pyramid_idx += 1
            elif GEN_PROGRESSIVE == "residual":
                if pyramid is None:
                    pyramid = self.pyramid_residual_convs[pyramid_res_norm_idx](
                        self.act(self.pyramid_residual_norms[pyramid_res_norm_idx](h))
                    )
                    pyramid_res_norm_idx += 1
                else:
                    pyramid = self.pyramid_residual_upsamples[pyramid_res_up_idx](pyramid)
                    pyramid_res_up_idx += 1
                    if pyramid.shape[-2:] != h.shape[-2:]:
                        pyramid = F.interpolate(pyramid, size=h.shape[-2:], mode="nearest")
                    if GEN_SKIP_RESCALE:
                        pyramid = (pyramid + h) * (1.0 / math.sqrt(2.0))
                    else:
                        pyramid = pyramid + h
                    h = pyramid

            # self.up_levels is reversed over original levels; upsample after every level except final high-res level.
            if rev_i != len(self.up_levels) - 1:
                up = self.upsamples[upsample_idx]
                if isinstance(up, DDGANResnetBlock):
                    h = up(h, temb, zemb)
                else:
                    h = up(h)
                upsample_idx += 1

        if hs:
            raise RuntimeError("Internal DDGAN U-Net skip bookkeeping error: unused skips remain.")

        if GEN_PROGRESSIVE == "output_skip":
            h = pyramid
        else:
            h = self.out_conv(self.act(self.out_norm(h)))
        return self._bound_output(h)


# =========================================================
# Discriminator: DDGAN DownConvBlock stack
# =========================================================


class DownConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        t_emb_dim: int = 128,
        downsample: bool = False,
        act: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.downsample = bool(downsample)
        self.act = act if act is not None else nn.LeakyReLU(0.2)
        self.conv1 = conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding)
        self.conv2 = conv2d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, init_scale=0.0)
        self.dense_t1 = dense(t_emb_dim, out_ch)
        self.skip = conv1x1(in_ch, out_ch, bias=False)
        self.down = Downsample(use_fir=DIS_USE_FIR)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(x)
        h = self.conv1(h)
        h = h + self.dense_t1(t_emb).type(h.dtype)[:, :, None, None]
        h = self.act(h)
        if self.downsample:
            h = self.down(h)
            x = self.down(x)
        h = self.conv2(h)
        x = self.skip(x)
        return (h + x) * (1.0 / math.sqrt(2.0))


def minibatch_stddev(x: torch.Tensor, group_size: int = 4, num_new_features: int = 1) -> torch.Tensor:
    if int(num_new_features) <= 0:
        return x
    b, c, h, w = x.shape
    group = min(int(group_size), b)
    while group > 1 and b % group != 0:
        group -= 1
    feat = min(int(num_new_features), c)
    while feat > 1 and c % feat != 0:
        feat -= 1

    y = x.view(group, -1, feat, c // feat, h, w)
    y = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-8)
    y = y.mean(dim=(2, 3, 4), keepdim=True).squeeze(2)
    y = y.repeat(group, 1, h, w)
    return torch.cat([x, y], dim=1)


class DDGANDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.LeakyReLU(0.2)
        self.in_ch = IMG_CHN * (2 if COND_DIS else 1)
        self.t_embed = TimestepEmbeddingD(
            embedding_dim=DIS_TIME_EMB_DIM,
            hidden_dim=DIS_TIME_EMB_DIM,
            output_dim=DIS_TIME_EMB_DIM,
            act=self.act,
        )

        arch = DIS_ARCH
        if arch == "auto":
            arch = "small" if IMG_RES <= 64 else "large"
        if arch not in {"small", "large"}:
            raise ValueError("dis_arch must be 'auto', 'small', or 'large'.")
        self.arch = arch

        ngf = DIS_NGF
        self.start_conv = conv1x1(self.in_ch, ngf * 2)

        if arch == "small":
            self.blocks = nn.ModuleList([
                DownConvBlock(ngf * 2, ngf * 2, t_emb_dim=DIS_TIME_EMB_DIM, downsample=False, act=self.act),
                DownConvBlock(ngf * 2, ngf * 4, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 4, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
            ])
            final_ch = ngf * 8
            final_init = 0.0
        else:
            self.blocks = nn.ModuleList([
                DownConvBlock(ngf * 2, ngf * 4, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 4, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
                DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=DIS_TIME_EMB_DIM, downsample=True, act=self.act),
            ])
            final_ch = ngf * 8
            final_init = 1.0

        self.final_conv = conv3x3(final_ch + DIS_MBSTD_FEAT, final_ch, init_scale=final_init)
        self.end_linear = dense(final_ch, 1)

    def forward(self, x: torch.Tensor, t, x_t: Optional[torch.Tensor] = None, return_all: bool = False) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Discriminator expects BCHW input, got {tuple(x.shape)}.")
        if COND_DIS:
            if x_t is None:
                raise ValueError("hp.cond_dis=True requires dis(x0_like, x_tp1, t).")
            x = torch.cat([x, x_t], dim=1)
        if x.shape[1] != self.in_ch:
            raise ValueError(f"Discriminator expected {self.in_ch} channels, got {x.shape[1]}.")

        batch = x.shape[0]
        t_emb = self.act(self.t_embed(t, batch=batch, device=x.device, dtype=x.dtype))

        h = self.start_conv(x)
        for block in self.blocks:
            h = block(h, t_emb)

        h = minibatch_stddev(h, DIS_MBSTD_GROUP, DIS_MBSTD_FEAT)
        h = self.final_conv(h)
        h = self.act(h)
        h = h.view(h.shape[0], h.shape[1], -1).sum(dim=2)
        h = self.end_linear(h)
        if return_all:
            return h
        return h.squeeze(1)


# =========================================================
# Public wrappers
# =========================================================


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = DDGANNCSNppGenerator()

    def forward(self, x_tp1: torch.Tensor, t, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(x_tp1, t, z=z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = DDGANDiscriminator()

    def forward(self, x: torch.Tensor, x_tp1_or_t=None, t=None, return_all: bool = False) -> torch.Tensor:
        """
        Non-conditional D:
            dis(x0_like, t)

        DDGAN-style conditional D when hp.cond_dis=True:
            dis(x0_like, x_tp1, t)
        """
        if t is None:
            if COND_DIS:
                raise ValueError("hp.cond_dis=True requires dis(x0_like, x_tp1, t).")
            t = x_tp1_or_t
            x_t = None
        else:
            if not COND_DIS:
                raise ValueError("hp.cond_dis=False requires dis(x0_like, t), not dis(x0_like, x_tp1, t).")
            x_t = x_tp1_or_t
        return self.net(x, t, x_t=x_t, return_all=return_all)