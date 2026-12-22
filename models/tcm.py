from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models import CompressionModel
from compressai.layers import (
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.layers import DropPath, trunc_normal_


SCALES_MIN = 0.11
SCALES_MAX = 256
SCALES_LEVELS = 64


def conv1x1(in_ch: int, out_ch: int, stride: int=1) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


def get_scale_table(min=SCALES_MIN, max=SCALES_MAX, levels=SCALES_LEVELS):
    return torch.exp(torch.linspace(math.log(min), math.log(max), levels))


def ste_round(x: Tensor) -> Tensor:
    return torch.round(x) - x.detach() + x


def find_named_buffer(module, query):
    return next((b for (n, b) in module.named_buffers() if n == query), None)


def _update_registered_buffer(module, buffer_name, state_dict_key, state_dict, policy='resize_if_empty', dtype=torch.int):
    new_size = state_dict[state_dict_key].size()
    registered_buf = find_named_buffer(module, buffer_name)
    if policy in ('resize_if_empty', 'resize'):
        if registered_buf is None:
            raise RuntimeError(f'buffer "{buffer_name}" was not registered')
        if policy == 'resize' or registered_buf.numel() == 0:
            registered_buf.resize_(new_size)
    elif policy == 'register':
        if registered_buf is not None:
            raise RuntimeError(f'buffer "{buffer_name}" was already registered')
        module.register_buffer(buffer_name, torch.empty(new_size, dtype=dtype).fill_(0))
    else:
        raise ValueError(f'Invalid policy "{policy}"')


def update_registered_buffers(module, module_name, buffer_names, state_dict, policy='resize_if_empty', dtype=torch.int):
    if not module:
        return
    valid_buffer_names = [n for (n, _) in module.named_buffers()]
    for buffer_name in buffer_names:
        if buffer_name not in valid_buffer_names:
            raise ValueError(f'Invalid buffer name "{buffer_name}"')
    for buffer_name in buffer_names:
        _update_registered_buffer(module, buffer_name, f'{module_name}.{buffer_name}', state_dict, policy, dtype)


def conv(in_channels, out_channels, kernel_size=5, stride=2):
    return nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2)


class WMSA(nn.Module):
    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super(WMSA, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** (-0.5)
        self.n_heads = input_dim // head_dim
        self.window_size = window_size
        self.type = type
        self.embedding_layer = nn.Linear(self.input_dim, 3 * self.input_dim, bias=True)
        self.relative_position_params = nn.Parameter(torch.zeros((2 * window_size - 1) * (2 * window_size - 1), self.n_heads))
        self.linear = nn.Linear(self.input_dim, self.output_dim)
        trunc_normal_(self.relative_position_params, std=0.02)
        self.relative_position_params = torch.nn.Parameter(self.relative_position_params.view(2 * window_size - 1, 2 * window_size - 1, self.n_heads).transpose(1, 2).transpose(0, 1))

    def generate_mask(self, h, w, p, shift):
        attn_mask = torch.zeros(h, w, p, p, p, p, dtype=torch.bool, device=self.relative_position_params.device)
        if self.type == 'W':
            return attn_mask
        s = p - shift
        attn_mask[-1, :, :s, :, s:, :] = True
        attn_mask[-1, :, s:, :, :s, :] = True
        attn_mask[:, -1, :, :s, :, s:] = True
        attn_mask[:, -1, :, s:, :, :s] = True
        attn_mask = rearrange(attn_mask, 'w1 w2 p1 p2 p3 p4 -> 1 1 (w1 w2) (p1 p2) (p3 p4)')
        return attn_mask

    def forward(self, x):
        if self.type != 'W':
            x = torch.roll(x, shifts=(-(self.window_size // 2), -(self.window_size // 2)), dims=(1, 2))
        x = rearrange(x, 'b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c', p1=self.window_size, p2=self.window_size)
        h_windows = x.size(1)
        w_windows = x.size(2)
        x = rearrange(x, 'b w1 w2 p1 p2 c -> b (w1 w2) (p1 p2) c', p1=self.window_size, p2=self.window_size)
        qkv = self.embedding_layer(x)
        (q, k, v) = rearrange(qkv, 'b nw np (threeh c) -> threeh b nw np c', c=self.head_dim).chunk(3, dim=0)
        sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * self.scale
        sim = sim + rearrange(self.relative_embedding(), 'h p q -> h 1 1 p q')
        if self.type != 'W':
            attn_mask = self.generate_mask(h_windows, w_windows, self.window_size, shift=self.window_size // 2)
            sim = sim.masked_fill_(attn_mask, float('-inf'))
        probs = nn.functional.softmax(sim, dim=-1)
        output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)
        output = rearrange(output, 'b (w1 w2) (p1 p2) c -> b (w1 p1) (w2 p2) c', w1=h_windows, p1=self.window_size)
        if self.type != 'W':
            output = torch.roll(output, shifts=(self.window_size // 2, self.window_size // 2), dims=(1, 2))
        return output

    def relative_embedding(self):
        cord = torch.tensor(np.array([[i, j] for i in range(self.window_size) for j in range(self.window_size)]))
        relation = cord[:, None, :] - cord[None, :, :] + self.window_size - 1
        return self.relative_position_params[:, relation[:, :, 0].long(), relation[:, :, 1].long()]


class Block(nn.Module):

    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        super(Block, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ['W', 'SW']
        self.type = type
        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(nn.Linear(input_dim, 4 * input_dim), nn.GELU(), nn.Linear(4 * input_dim, output_dim))

    def forward(self, x):
        x = x + self.drop_path(self.msa(self.ln1(x)))
        x = x + self.drop_path(self.mlp(self.ln2(x)))
        return x


class ConvTransBlock(nn.Module):

    def __init__(self, conv_dim, trans_dim, head_dim, window_size, drop_path, type='W'):
        super(ConvTransBlock, self).__init__()
        self.conv_dim = conv_dim
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.window_size = window_size
        self.drop_path = drop_path
        self.type = type
        assert self.type in ['W', 'SW']
        self.trans_block = Block(self.trans_dim, self.trans_dim, self.head_dim, self.window_size, self.drop_path, self.type)
        self.conv1_1 = nn.Conv2d(self.conv_dim + self.trans_dim, self.conv_dim + self.trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(self.conv_dim + self.trans_dim, self.conv_dim + self.trans_dim, 1, 1, 0, bias=True)
        self.conv_block = ResidualBlock(self.conv_dim, self.conv_dim)

    def forward(self, x):
        (conv_x, trans_x) = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = Rearrange('b c h w -> b h w c')(trans_x)
        trans_x = self.trans_block(trans_x)
        trans_x = Rearrange('b h w c -> b c h w')(trans_x)
        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
        x = x + res
        return x


class SWAtten(AttentionBlock):

    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path, inter_dim=192) -> None:
        if inter_dim is not None:
            super().__init__(N=inter_dim)
            self.non_local_block = SwinBlock(inter_dim, inter_dim, head_dim, window_size, drop_path)
        else:
            super().__init__(N=input_dim)
            self.non_local_block = SwinBlock(input_dim, input_dim, head_dim, window_size, drop_path)
        if inter_dim is not None:
            self.in_conv = conv1x1(input_dim, inter_dim)
            self.out_conv = conv1x1(inter_dim, output_dim)

    def forward(self, x):
        x = self.in_conv(x)
        identity = x
        z = self.non_local_block(x)
        a = self.conv_a(x)
        b = self.conv_b(z)
        out = a * torch.sigmoid(b)
        out += identity
        out = self.out_conv(out)
        return out


class SwinBlock(nn.Module):

    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path) -> None:
        super().__init__()
        self.block_1 = Block(input_dim, output_dim, head_dim, window_size, drop_path, type='W')
        self.block_2 = Block(input_dim, output_dim, head_dim, window_size, drop_path, type='SW')
        self.window_size = window_size

    def forward(self, x):
        resize = False
        if x.size(-1) <= self.window_size or x.size(-2) <= self.window_size:
            padding_row = (self.window_size - x.size(-2)) // 2
            padding_col = (self.window_size - x.size(-1)) // 2
            x = F.pad(x, (padding_col, padding_col + 1, padding_row, padding_row + 1))
        trans_x = Rearrange('b c h w -> b h w c')(x)
        trans_x = self.block_1(trans_x)
        trans_x = self.block_2(trans_x)
        trans_x = Rearrange('b h w c -> b c h w')(trans_x)
        if resize:
            x = F.pad(x, (-padding_col, -padding_col - 1, -padding_row, -padding_row - 1))
        return trans_x


def subpel_conv3x3_tiny_grouped(in_ch: int, r: int=1, groups: int=1, out_ch: int=None) -> nn.Sequential:
    shuffled_channels = in_ch // r ** 2
    out_ch = in_ch if out_ch is None else out_ch
    effective_groups = math.gcd(math.gcd(shuffled_channels, out_ch), groups)
    return nn.Sequential(nn.PixelShuffle(r), nn.Conv2d(shuffled_channels, out_ch, kernel_size=3, padding=1, groups=effective_groups))


class qs_unit(nn.Module):

    def __init__(self, in_channels, up_num, enc=True):
        super(qs_unit, self).__init__()
        if enc:
            self.conv = nn.Conv2d(2 * in_channels, in_channels, kernel_size=3, padding=1, groups=4)
            self.attn = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, padding=1, groups=4)
            self.qs_attn = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=4), nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=4))
            self.up_qs = subpel_conv3x3_tiny_grouped(320, r=2 ** up_num, groups=4, out_ch=in_channels)
        else:
            self.conv = nn.Conv2d(in_channels // 2, in_channels, kernel_size=3, padding=1, groups=2)
            self.attn = nn.Conv2d(in_channels=in_channels, out_channels=in_channels // 4, kernel_size=3, padding=1, groups=2)
            self.qs_attn = nn.Sequential(nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=1, groups=2), nn.Conv2d(in_channels // 4, in_channels // 4, kernel_size=3, padding=1, groups=2))
            self.up_qs = subpel_conv3x3_tiny_grouped(320, r=2 ** up_num, groups=2, out_ch=in_channels)

    def forward(self, x, qs_info):
        qs_info = self.up_qs(qs_info)
        qs_info = self.qs_attn(qs_info)
        x_ = self.attn(x)
        res = self.conv(torch.cat([x_, qs_info], dim=1))
        return x + res


class hs(nn.Module):

    def __init__(self, num_slices):
        super(hs, self).__init__()
        self.num_slices = int(num_slices)
        slice_channels = 320 // self.num_slices
        self.shared_transforms = nn.ModuleList((nn.Sequential(nn.Conv2d(320 + slice_channels * min(i, 5), 24, 3, padding=1, groups=2), nn.GELU(), nn.Conv2d(24, 12, 3, padding=1, groups=2), nn.GELU()) for i in range(self.num_slices)))
        self.csq_heads = nn.ModuleList((nn.Conv2d(12, slice_channels, 3, padding=1, groups=2) for _ in range(self.num_slices)))
        self.ccm_heads = nn.ModuleList((nn.Conv2d(12, slice_channels, 3, padding=1, groups=2) for _ in range(self.num_slices)))

    def forward(self, x, slice_idx):
        h = self.shared_transforms[slice_idx](x)
        return (self.csq_heads[slice_idx](h), self.ccm_heads[slice_idx](h))


class LowRankConv2d(nn.Module):

    def __init__(self, source: nn.Conv2d, rank: int, depth: int=0, initialize: bool=True):
        super().__init__()
        if source.groups != 1:
            raise ValueError(f'groups={source.groups} is not supported')
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel_size = source.kernel_size
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = 1
        self.rank = int(rank)
        self.depth = int(depth)
        self.spatial = nn.Conv2d(source.in_channels, rank, source.kernel_size, source.stride, source.padding, source.dilation, 1, bias=False, padding_mode=source.padding_mode)
        self.activation = nn.LeakyReLU(0.01, inplace=False)
        self.repeats = nn.ModuleList(
            nn.Conv2d(rank, rank, 3, stride=1, padding=1)
            for _ in range(self.depth)
        )
        self.mix = nn.Conv2d(rank, source.out_channels, 1, bias=source.bias is not None)
        if initialize:
            self.initialize_svd(source)

    @torch.no_grad()
    def initialize_svd(self, source):
        w = source.weight.detach().double().reshape(source.out_channels, -1)
        (u, s, vh) = torch.linalg.svd(w, full_matrices=False)
        r = self.rank
        root = torch.sqrt(s[:r])
        left = u[:, :r] * root.unsqueeze(0)
        right = root.unsqueeze(1) * vh[:r]
        self.spatial.weight.copy_(right.reshape_as(self.spatial.weight).to(source.weight))
        self.mix.weight.copy_(left.reshape(source.out_channels, r, 1, 1).to(source.weight))
        if source.bias is not None:
            self.mix.bias.copy_(source.bias)
        for layer in self.repeats:
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
        return float(s[:r].square().sum() / s.square().sum()) if float(s.square().sum()) else 1.0

    def forward(self, x):
        x = self.spatial(x)
        scale = 1.0 / max(1, self.depth)
        for layer in self.repeats:
            x = x + scale * layer(self.activation(x))
        return self.mix(x)



def effective_beta(raw_beta: Tensor) -> Tensor:
    activated = torch.exp(raw_beta / (1.0 + torch.abs(raw_beta)))
    beta = torch.clamp(activated, 0.8, 1.25)
    log_beta = torch.log(beta)
    log_mean = log_beta.mean(dim=(1, 2, 3), keepdim=True)
    return torch.clamp(torch.exp(log_beta - 0.5 * log_mean), 0.8, 1.25)


def value_to_symbol(x: Tensor, raw_beta: Tensor) -> Tensor:
    beta = effective_beta(raw_beta)
    magnitude = torch.clamp(torch.abs(x), min=1e-9)
    return x * torch.pow(magnitude, 1.0 / beta - 1.0)


def symbol_to_value(x: Tensor, raw_beta: Tensor) -> Tensor:
    beta = effective_beta(raw_beta)
    magnitude = torch.clamp(torch.abs(x), min=1e-9)
    return x * torch.pow(magnitude, beta - 1.0)


def gaussian_interval_probability(
    gaussian_conditional, lower: Tensor, upper: Tensor, scale: Tensor
) -> Tensor:
    lower_z = lower / scale
    upper_z = upper / scale
    cumulative = gaussian_conditional._standardized_cumulative
    direct = cumulative(upper_z) - cumulative(lower_z)
    reflected = cumulative(-lower_z) - cumulative(-upper_z)
    return torch.where(lower_z >= 0, reflected, direct)


def _replace_lowrank(root: nn.Module, dotted: str, rank: int, depth: int=0) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    leaf = parts[-1]
    source = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
    replacement = LowRankConv2d(source, rank, depth=depth, initialize=False)
    if leaf.isdigit():
        parent[int(leaf)] = replacement
    else:
        setattr(parent, leaf, replacement)


class NLIC(CompressionModel):
    def __init__(self, hg_slim: bool = False):
        super().__init__(entropy_bottleneck_channels=64)
        n, m = 64, 320
        head_dim = (8, 16, 32, 32, 16, 8)
        self.num_slices = 5
        self.max_support_slices = 5
        self.M = m
        window = 8

        down1 = [
            ConvTransBlock(n, n, head_dim[0], window, 0, kind)
            for kind in ("W", "SW")
        ] + [ResidualBlockWithStride(2 * n, 2 * n, stride=2)]
        down2 = [
            ConvTransBlock(n, n, head_dim[1], window, 0, kind)
            for kind in ("W", "SW")
        ] + [ResidualBlockWithStride(2 * n, 2 * n, stride=2)]
        down3 = [
            ConvTransBlock(n, n, head_dim[2], window, 0, kind)
            for kind in ("W", "SW")
        ] + [conv3x3(2 * n, m, stride=2)]
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, 2 * n, 2), *down1, *down2, *down3
        )

        up1 = [
            ConvTransBlock(n, n, head_dim[3], window, 0, kind)
            for kind in ("W", "SW")
        ] + [ResidualBlockUpsample(2 * n, 2 * n, 2)]
        up2 = [
            ConvTransBlock(n, n, head_dim[4], window, 0, kind)
            for kind in ("W", "SW")
        ] + [ResidualBlockUpsample(2 * n, 2 * n, 2)]
        up3 = [
            ConvTransBlock(n, n, head_dim[5], window, 0, kind)
            for kind in ("W", "SW")
        ] + [subpel_conv3x3(2 * n, 3, 2)]
        self.g_s = nn.Sequential(
            ResidualBlockUpsample(m, 2 * n, 2), *up1, *up2, *up3
        )

        self.g_a_hyper = copy.deepcopy(self.g_a)
        _replace_lowrank(
            self.g_a_hyper, "3.conv1", 32, depth=4 if hg_slim else 0
        )
        _replace_lowrank(
            self.g_a_hyper, "6.conv1", 32, depth=4 if hg_slim else 0
        )
        _replace_lowrank(
            self.g_a_hyper, "9", 80, depth=1 if hg_slim else 0
        )
        self.h_a_hyper = nn.Sequential(
            ResidualBlockWithStride(m, 2 * n, 2),
            ConvTransBlock(n, n, 32, 4, 0, "W"),
            ConvTransBlock(n, n, 32, 4, 0, "SW"),
            conv3x3(2 * n, 192, stride=2),
        )
        _replace_lowrank(
            self.h_a_hyper, "0.conv1", 80, depth=1 if hg_slim else 0
        )

        self.h_mean_s = nn.Sequential(
            ResidualBlockUpsample(192, 2 * n, 2),
            ConvTransBlock(n, n, 32, 4, 0, "W"),
            ConvTransBlock(n, n, 32, 4, 0, "SW"),
            subpel_conv3x3(2 * n, m, 2),
        )
        self.h_scale_s = nn.Sequential(
            ResidualBlockUpsample(192, 2 * n, 2),
            ConvTransBlock(n, n, 32, 4, 0, "W"),
            ConvTransBlock(n, n, 32, 4, 0, "SW"),
            subpel_conv3x3(2 * n, m, 2),
        )

        self.enc_qs = nn.ModuleList(
            qs_unit(2 * n, 3 - index, enc=True)
            for index in range(3)
        )
        self.dec_qs = nn.ModuleList(
            qs_unit(2 * n, index + 1, enc=False)
            for index in range(3)
        )

        self.csq_w = hs(self.num_slices)
        self.atten_mean = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    m + (m // self.num_slices) * min(index, 5),
                    m + (m // self.num_slices) * min(index, 5),
                    16,
                    window,
                    0,
                    inter_dim=128,
                )
            )
            for index in range(self.num_slices)
        )
        self.atten_scale = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    m + (m // self.num_slices) * min(index, 5),
                    m + (m // self.num_slices) * min(index, 5),
                    16,
                    window,
                    0,
                    inter_dim=128,
                )
            )
            for index in range(self.num_slices)
        )
        self.cc_mean_transforms = nn.ModuleList(
            nn.Sequential(
                conv(m + (m // self.num_slices) * min(index, 5), 224, 3, 1),
                nn.GELU(),
                conv(224, 128, 3, 1),
                nn.GELU(),
                conv(128, m // self.num_slices, 3, 1),
            )
            for index in range(self.num_slices)
        )
        self.cc_scale_transforms = nn.ModuleList(
            nn.Sequential(
                conv(m + (m // self.num_slices) * min(index, 5), 224, 3, 1),
                nn.GELU(),
                conv(224, 128, 3, 1),
                nn.GELU(),
                conv(128, m // self.num_slices, 3, 1),
            )
            for index in range(self.num_slices)
        )
        self.lrp_transforms = nn.ModuleList(
            nn.Sequential(
                conv(
                    m + (m // self.num_slices) * min(index + 1, 6),
                    224,
                    3,
                    1,
                ),
                nn.GELU(),
                conv(224, 128, 3, 1),
                nn.GELU(),
                conv(128, m // self.num_slices, 3, 1),
            )
            for index in range(self.num_slices)
        )
        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)

    def load_state_dict(self, state_dict, strict: bool = True):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, x: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        z = self.h_a_hyper(self.g_a_hyper(x))
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = ste_round(z - z_offset) + z_offset
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)

        hat_positions = (1, 4, 7)
        hat_index = 0
        y = self.g_a[0](x)
        for index in range(1, len(self.g_a)):
            if index in hat_positions:
                y = self.enc_qs[hat_index](y, latent_means)
                hat_index += 1
            y = self.g_a[index](y)
        y_shape = y.shape[2:]

        y_hat_slices = []
        y_likelihoods = []
        for index, y_slice in enumerate(y.chunk(self.num_slices, 1)):
            support = y_hat_slices[: self.max_support_slices]
            mean_features = self.atten_mean[index](
                torch.cat([latent_means] + support, dim=1)
            )
            mu = self.cc_mean_transforms[index](mean_features)
            mu = mu[:, :, : y_shape[0], : y_shape[1]]
            scale_features = self.atten_scale[index](
                torch.cat([latent_scales] + support, dim=1)
            )
            scale = self.cc_scale_transforms[index](scale_features)
            scale = scale[:, :, : y_shape[0], : y_shape[1]]
            scale = self.gaussian_conditional.lower_bound_scale(scale)

            raw_beta, chi = self.csq_w(
                torch.cat([latent_means] + support, dim=1), index
            )
            raw_beta = raw_beta[:, :, : y_shape[0], : y_shape[1]]
            chi = chi[:, :, : y_shape[0], : y_shape[1]]
            symbol_space = value_to_symbol(y_slice - mu, raw_beta)
            symbol = (
                ste_round(symbol_space)
                if self.training
                else torch.round(symbol_space)
            )
            rate_symbol = (
                symbol_space
                + torch.empty_like(symbol_space).uniform_(-0.5, 0.5)
                if self.training
                else symbol
            )
            upper_boundary = symbol_to_value(rate_symbol + 0.5, raw_beta)
            lower_boundary = symbol_to_value(rate_symbol - 0.5, raw_beta)
            likelihood = gaussian_interval_probability(
                self.gaussian_conditional,
                lower_boundary,
                upper_boundary,
                scale,
            )
            y_likelihoods.append(
                self.gaussian_conditional.likelihood_lower_bound(likelihood)
            )
            pre_ccm = symbol_to_value(symbol, raw_beta) + mu
            y_hat = symbol_to_value(symbol + 0.5 * torch.sin(chi), raw_beta) + mu
            lrp = self.lrp_transforms[index](
                torch.cat([mean_features, pre_ccm], dim=1)
            )
            y_hat_slices.append(y_hat + 0.5 * torch.tanh(lrp))

        y_hat = torch.cat(y_hat_slices, dim=1)
        x_hat = self.g_s[0](y_hat)
        hat_positions = (2, 5, 8)
        hat_index = 0
        for index in range(1, len(self.g_s)):
            x_hat = self.g_s[index](x_hat)
            if index in hat_positions:
                x_hat = self.dec_qs[hat_index](x_hat, latent_means)
                hat_index += 1
        return {
            "x_hat": x_hat,
            "likelihoods": {
                "y": torch.cat(y_likelihoods, dim=1),
                "z": z_likelihoods,
            },
        }
