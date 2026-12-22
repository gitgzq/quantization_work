from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import torch
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models.entropy_models import pmf_to_quantized_cdf
from compressai.models.base import SCALES_MAX, SCALES_MIN, get_scale_table

from models.tcm import NLIC, symbol_to_value, value_to_symbol


TAIL_STANDARD_DEVIATIONS = 20.0
CDF_PRECISION = 16
# The scale-dependent 20-sigma support is already deterministic at both ends.
# A small floor protects mildly under-estimated scales without forcing every
# near-zero CDF row to spend finite-precision mass on 33 symbols.
MIN_ABS_SYMBOL_SUPPORT = 4
CENTER4_BETA_TABLE = torch.tensor([0.80, 0.98, 1.02, 1.25], dtype=torch.float32)


@dataclass
class RealCodingResult:
    x_hat: torch.Tensor
    y_bytes: int
    z_bytes: int
    bitstream: bytes
    symbol_mismatches: int
    reconstruction_max_abs_error: float
    cdf_cache_rows: int

    @property
    def bitstream_bytes(self) -> int:
        return len(self.bitstream)


def _pack_bitstream(
    *,
    image_shape: tuple[int, int],
    z_shape: tuple[int, int],
    y_stream: bytes,
    z_stream: bytes,
) -> bytes:
    dimensions = (*image_shape, *z_shape)
    if any(value < 0 or value > 0xFFFF for value in dimensions):
        raise ValueError("Image/z dimensions must fit in an unsigned 16-bit field")
    header = struct.pack(
        "<4sB4H2I",
        b"NLIC",
        2,
        int(image_shape[0]),
        int(image_shape[1]),
        int(z_shape[0]),
        int(z_shape[1]),
        len(z_stream),
        len(y_stream),
    )
    return header + z_stream + y_stream


def prepare_real_coder_model(
    model: NLIC,
    scale_levels: int = 1024,
    scale_min: float = float(SCALES_MIN),
    scale_max: float = float(SCALES_MAX),
) -> None:
    scale_table = get_scale_table(min=scale_min, max=scale_max, levels=scale_levels)
    model.gaussian_conditional.update_scale_table(scale_table, force=True)


def _analysis_transform(model: NLIC, x: torch.Tensor, latent_means: torch.Tensor):
    positions = (1, 4, 7)
    hat_index = 0
    y = model.g_a[0](x)
    for index in range(1, len(model.g_a)):
        if index in positions:
            y = model.enc_qs[hat_index](y, latent_means)
            hat_index += 1
        y = model.g_a[index](y)
    return y


def _synthesis_transform(model: NLIC, y_hat: torch.Tensor, latent_means: torch.Tensor):
    x_hat = model.g_s[0](y_hat)
    positions = (2, 5, 8)
    hat_index = 0
    for index in range(1, len(model.g_s)):
        x_hat = model.g_s[index](x_hat)
        if index in positions:
            x_hat = model.dec_qs[hat_index](x_hat, latent_means)
            hat_index += 1
    return x_hat


def _context_parameters(
    model: NLIC,
    index: int,
    latent_means: torch.Tensor,
    latent_scales: torch.Tensor,
    support: list[torch.Tensor],
    shape: torch.Size,
):
    mean_features = model.atten_mean[index](torch.cat([latent_means] + support, dim=1))
    mu = model.cc_mean_transforms[index](mean_features)
    mu = mu[:, :, : shape[0], : shape[1]]
    scale_features = model.atten_scale[index](
        torch.cat([latent_scales] + support, dim=1)
    )
    scale = model.cc_scale_transforms[index](scale_features)
    scale = scale[:, :, : shape[0], : shape[1]]
    scale = model.gaussian_conditional.lower_bound_scale(scale)
    raw_beta, chi = model.csq_w(torch.cat([latent_means] + support, dim=1), index)
    raw_beta = raw_beta[:, :, : shape[0], : shape[1]]
    chi = chi[:, :, : shape[0], : shape[1]]
    return mean_features, mu, scale, raw_beta, chi


def _reconstruct_slice(
    model: NLIC,
    index: int,
    symbol: torch.Tensor,
    raw_beta: torch.Tensor,
    mu: torch.Tensor,
    chi: torch.Tensor,
    mean_features: torch.Tensor,
):
    pre_ccm = symbol_to_value(symbol, raw_beta) + mu
    y_hat = symbol_to_value(symbol + 0.5 * torch.sin(chi), raw_beta) + mu
    lrp = model.lrp_transforms[index](torch.cat([mean_features, pre_ccm], dim=1))
    return y_hat + 0.5 * torch.tanh(lrp)


class Center4CDF:
    def __init__(self, model: NLIC):
        self.gaussian_conditional = model.gaussian_conditional
        self.scale_table = model.gaussian_conditional.scale_table.detach().cpu()
        if self.scale_table.numel() == 0:
            raise RuntimeError("GaussianConditional scale table is empty")
        self.beta_table = CENTER4_BETA_TABLE
        self.beta_boundaries = (self.beta_table[:-1] + self.beta_table[1:]) * 0.5
        self.cache: dict[tuple[int, int], tuple[list[int], int, int]] = {}

    def beta_indexes(self, raw_beta: torch.Tensor):
        from models.tcm import effective_beta

        beta = effective_beta(raw_beta)
        boundaries = self.beta_boundaries.to(beta.device)
        return torch.bucketize(beta, boundaries).clamp_(0, 3).to(torch.int32)

    @staticmethod
    def gaussian_cdf(value: torch.Tensor):
        return 0.5 * torch.erfc(-value / math.sqrt(2.0))

    def distribution(self, scale_index: int, beta_index: int):
        key = (int(scale_index), int(beta_index))
        if key in self.cache:
            return self.cache[key]

        scale = float(self.scale_table[key[0]])
        beta = float(self.beta_table[key[1]])
        tail_value = scale * TAIL_STANDARD_DEVIATIONS
        maximum = max(
            MIN_ABS_SYMBOL_SUPPORT,
            int(math.ceil(max(1.0, tail_value ** (1.0 / beta)))),
        )
        symbols = torch.arange(-maximum, maximum + 1, dtype=torch.float64)
        upper_value = torch.sign(symbols + 0.5) * torch.abs(symbols + 0.5).pow(beta)
        lower_value = torch.sign(symbols - 0.5) * torch.abs(symbols - 0.5).pow(beta)
        upper = self.gaussian_cdf(upper_value / scale)
        lower = self.gaussian_cdf(lower_value / scale)
        pmf = upper - lower
        pmf[0] += lower[0]
        pmf[-1] += 1.0 - upper[-1]
        pmf = pmf.clamp_min(torch.finfo(torch.float64).eps)
        pmf /= pmf.sum()
        cdf = pmf_to_quantized_cdf(pmf.to(torch.float32), precision=CDF_PRECISION).tolist()
        record = (cdf, len(cdf), -maximum)
        self.cache[key] = record
        return record

    def coding_tables(self, scale: torch.Tensor, raw_beta: torch.Tensor):
        scale_indexes = self.gaussian_conditional.build_indexes(scale)
        beta_indexes = self.beta_indexes(raw_beta)
        scale_flat = scale_indexes.detach().cpu().reshape(-1).to(torch.int64)
        beta_flat = beta_indexes.detach().cpu().reshape(-1).to(torch.int64)
        pair_ids = scale_flat * int(self.beta_table.numel()) + beta_flat
        unique = sorted(set(pair_ids.tolist()))
        row_for_pair = {pair: row for row, pair in enumerate(unique)}
        indexes = [row_for_pair[pair] for pair in pair_ids.tolist()]
        cdfs, lengths, offsets = [], [], []
        for pair in unique:
            scale_index, beta_index = divmod(pair, int(self.beta_table.numel()))
            cdf, length, offset = self.distribution(scale_index, beta_index)
            cdfs.append(cdf)
            lengths.append(length)
            offsets.append(offset)
        return indexes, cdfs, lengths, offsets


def _encode_symbols(symbol: torch.Tensor, scale: torch.Tensor, raw_beta: torch.Tensor, cdf_model: Center4CDF):
    indexes, cdfs, lengths, offsets = cdf_model.coding_tables(scale, raw_beta)
    symbols = symbol.detach().cpu().reshape(-1).to(torch.int32).tolist()
    for value, row in zip(symbols, indexes):
        minimum = offsets[row]
        maximum = minimum + lengths[row] - 2
        if value < minimum or value > maximum:
            raise RuntimeError(f"Symbol {value} outside [{minimum}, {maximum}]")
    return symbols, indexes, cdfs, lengths, offsets


def _set_decoder_stream(decoder: RansDecoder, stream: bytes) -> None:
    if hasattr(decoder, "set_stream"):
        decoder.set_stream(stream)
        return
    raise RuntimeError("This CompressAI RansDecoder does not support set_stream().")


def _decode_from_state(decoder: RansDecoder, shape, indexes, cdfs, lengths, offsets):
    if hasattr(decoder, "decode_stream"):
        values = decoder.decode_stream(indexes, cdfs, lengths, offsets)
    else:
        values = decoder.decode_with_indexes(indexes, cdfs, lengths, offsets)
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


@torch.no_grad()
def real_entropy_coding_forward(
    model: NLIC,
    x: torch.Tensor,
    image_shape: tuple[int, int] | None = None,
) -> RealCodingResult:
    if x.shape[0] != 1:
        raise ValueError("Real entropy coding currently expects batch size 1.")
    if image_shape is None:
        image_shape = tuple(x.shape[-2:])

    cdf_model = Center4CDF(model)
    z = model.h_a_hyper(model.g_a_hyper(x))
    z_strings = model.entropy_bottleneck.compress(z)
    z_hat = model.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
    latent_scales = model.h_scale_s(z_hat)
    latent_means = model.h_mean_s(z_hat)
    y = _analysis_transform(model, x, latent_means)
    y_shape = y.shape[-2:]

    y_hat_slices: list[torch.Tensor] = []
    encoded_symbols: list[list[int]] = []
    encoded_tables = []
    y_encoder = BufferedRansEncoder()

    for index, y_slice in enumerate(y.chunk(model.num_slices, dim=1)):
        support = y_hat_slices[: model.max_support_slices]
        mean_features, mu, scale, raw_beta, chi = _context_parameters(
            model, index, latent_means, latent_scales, support, y_shape
        )
        symbol = torch.round(value_to_symbol(y_slice - mu, raw_beta))
        symbols, indexes, cdfs, lengths, offsets = _encode_symbols(
            symbol, scale, raw_beta, cdf_model
        )
        y_encoder.encode_with_indexes(symbols, indexes, cdfs, lengths, offsets)
        y_hat_slice = _reconstruct_slice(
            model, index, symbol, raw_beta, mu, chi, mean_features
        )
        y_hat_slices.append(y_hat_slice)
        encoded_symbols.append(symbols)
        encoded_tables.append((indexes, cdfs, lengths, offsets))

    y_stream = y_encoder.flush()
    encoder_x_hat = _synthesis_transform(model, torch.cat(y_hat_slices, dim=1), latent_means)

    z_hat = model.entropy_bottleneck.decompress([z_strings[0]], z.shape[-2:])
    latent_scales = model.h_scale_s(z_hat)
    latent_means = model.h_mean_s(z_hat)
    y_shape = latent_means.shape[-2:]
    y_hat_slices = []
    decoded_symbols: list[list[int]] = []
    decoder = RansDecoder()
    _set_decoder_stream(decoder, y_stream)

    for index in range(model.num_slices):
        support = y_hat_slices[: model.max_support_slices]
        mean_features, mu, scale, raw_beta, chi = _context_parameters(
            model, index, latent_means, latent_scales, support, y_shape
        )
        indexes, cdfs, lengths, offsets = cdf_model.coding_tables(scale, raw_beta)
        shape = (1, model.M // model.num_slices, *y_shape)
        symbol = _decode_from_state(decoder, shape, indexes, cdfs, lengths, offsets).to(x.device)
        y_hat_slice = _reconstruct_slice(
            model, index, symbol, raw_beta, mu, chi, mean_features
        )
        y_hat_slices.append(y_hat_slice)
        decoded_symbols.append(symbol.detach().cpu().reshape(-1).to(torch.int32).tolist())

    decoder_x_hat = _synthesis_transform(model, torch.cat(y_hat_slices, dim=1), latent_means)
    mismatches = sum(
        sum(a != b for a, b in zip(encoded, decoded))
        for encoded, decoded in zip(encoded_symbols, decoded_symbols)
    )
    reconstruction_error = float((encoder_x_hat - decoder_x_hat).abs().max().item())
    bitstream = _pack_bitstream(
        image_shape=image_shape,
        z_shape=tuple(z.shape[-2:]),
        y_stream=y_stream,
        z_stream=z_strings[0],
    )
    return RealCodingResult(
        x_hat=decoder_x_hat,
        y_bytes=len(y_stream),
        z_bytes=len(z_strings[0]),
        bitstream=bitstream,
        symbol_mismatches=mismatches,
        reconstruction_max_abs_error=reconstruction_error,
        cdf_cache_rows=len(cdf_model.cache),
    )
