from __future__ import annotations

from dataclasses import replace
import struct

import numpy as np
import torch

from cactus.convert.cactus_adapters.tensor_io import (
    FLAG_HAS_SCALES,
    GROUP_SIZE,
    save_depthwise_conv_int8_with_header,
    save_pointwise_conv1d_int8_with_header,
    save_tensor_with_header,
)
from cactus.convert.export.qdq import FLAG_INTERLEAVED_4ROW, FLAG_ORTHOGONAL_ROTATION, dequantize_cq_file, read_header
from cactus.convert.interleave_orthogonal_cq4 import interleave_orthogonal_cq4_file
from cactus.convert.quantization.cq import PRECISION_CQ, pack_indices_lsb, quantize_hadamard, quantize_orthogonal, write_cq_tensor


def test_pack_indices_lsb_bits():
    idx = np.arange(128, dtype=np.uint8).reshape(1, 128)
    for bits in [1, 2, 3, 4]:
        packed = pack_indices_lsb(idx % (1 << bits), 128, bits)
        assert packed.size == 128 * bits // 8


def test_cq_header_roundtrip(tmp_path):
    w = np.random.default_rng(0).standard_normal((3, 128), dtype=np.float32)
    cq = quantize_hadamard(w, bits=3)
    out = tmp_path / "x.weights"
    write_cq_tensor(out, cq)
    data = out.read_bytes()[:84]
    magic, flags, alignment, ndim = struct.unpack_from("<4sIII", data, 0)
    dims = struct.unpack_from("<QQQQ", data, 16)
    precision = struct.unpack_from("<I", data, 48)[0]
    data_bytes = struct.unpack_from("<Q", data, 52)[0]
    scales_bytes = struct.unpack_from("<Q", data, 60)[0]
    assert magic == b"CACT"
    assert flags == 0
    assert alignment == 32
    assert ndim == 2
    assert dims[:2] == (3, 128)
    assert precision == PRECISION_CQ[3]
    assert data_bytes > 0
    assert scales_bytes > 0


def test_orthogonal_embedding_is_cq4(tmp_path):
    w = np.random.default_rng(1).standard_normal((4, 16), dtype=np.float32)
    cq = quantize_orthogonal(w, bits=4)
    out = tmp_path / "embed.weights"
    write_cq_tensor(out, cq)
    precision = struct.unpack_from("<I", out.read_bytes(), 48)[0]
    assert precision == PRECISION_CQ[4]
    assert cq.rotation_family == "orthogonal"


def test_orthogonal_interleaved_cq4_qdq_matches_row_major(tmp_path):
    w = np.random.default_rng(2).standard_normal((8, 32), dtype=np.float32)
    cq = quantize_orthogonal(w, bits=4)
    row_path = tmp_path / "row.weights"
    inter_path = tmp_path / "inter.weights"
    write_cq_tensor(row_path, cq)
    write_cq_tensor(inter_path, replace(cq, interleaved_4row=True))

    inter_header = read_header(inter_path)
    assert inter_header.flags & FLAG_ORTHOGONAL_ROTATION
    assert inter_header.flags & FLAG_INTERLEAVED_4ROW

    row = dequantize_cq_file(row_path, read_header(row_path), torch.float32, 4)
    inter = dequantize_cq_file(inter_path, inter_header, torch.float32, 4)
    assert torch.max(torch.abs(row - inter)).item() <= 1e-6


def test_interleave_orthogonal_cq4_file_preserves_qdq(tmp_path):
    w = np.random.default_rng(3).standard_normal((8, 32), dtype=np.float32)
    src = tmp_path / "src.weights"
    dst = tmp_path / "dst.weights"
    write_cq_tensor(src, quantize_orthogonal(w, bits=4))
    interleave_orthogonal_cq4_file(src, dst)

    src_tensor = dequantize_cq_file(src, read_header(src), torch.float32, 4)
    dst_tensor = dequantize_cq_file(dst, read_header(dst), torch.float32, 4)
    assert torch.max(torch.abs(src_tensor - dst_tensor)).item() <= 1e-6


def test_int8_bias_uses_cactus_grouped_layout(tmp_path):
    bias = np.array([-1.0, 0.0, 2.0], dtype=np.float32)
    out = tmp_path / "bias.weights"
    save_tensor_with_header(bias, out, precision="INT8", allow_int8_bias=True)
    raw = out.read_bytes()
    magic, flags, alignment, ndim = struct.unpack_from("<4sIII", raw, 0)
    dims = struct.unpack_from("<QQQQ", raw, 16)
    precision = struct.unpack_from("<I", raw, 48)[0]
    data_bytes = struct.unpack_from("<Q", raw, 52)[0]
    scales_bytes = struct.unpack_from("<Q", raw, 60)[0]
    group_size = struct.unpack_from("<I", raw, 68)[0]
    num_groups = struct.unpack_from("<I", raw, 72)[0]
    assert magic == b"CACT"
    assert flags & FLAG_HAS_SCALES
    assert alignment == 32
    assert ndim == 1
    assert dims[0] == GROUP_SIZE
    assert precision == 0
    assert data_bytes == GROUP_SIZE
    assert scales_bytes == 2
    assert group_size == GROUP_SIZE
    assert num_groups == 1


def test_depthwise_conv_int8_preserves_kernel_shape(tmp_path):
    weight = np.array([[[1.0, -2.0, 0.5]], [[0.25, 0.0, -0.75]]], dtype=np.float32)
    out = tmp_path / "layer_0_conv_depthwise.weights"
    save_depthwise_conv_int8_with_header(weight, out)
    raw = out.read_bytes()
    magic, flags, alignment, ndim = struct.unpack_from("<4sIII", raw, 0)
    dims = struct.unpack_from("<QQQQ", raw, 16)
    precision = struct.unpack_from("<I", raw, 48)[0]
    data_bytes = struct.unpack_from("<Q", raw, 52)[0]
    scales_bytes = struct.unpack_from("<Q", raw, 60)[0]
    group_size = struct.unpack_from("<I", raw, 68)[0]
    num_groups = struct.unpack_from("<I", raw, 72)[0]
    assert magic == b"CACT"
    assert flags & FLAG_HAS_SCALES
    assert alignment == 32
    assert ndim == 3
    assert dims[:3] == (2, 1, 3)
    assert precision == 0
    assert data_bytes == 6
    assert scales_bytes == 4
    assert group_size == 3
    assert num_groups == 1


def test_pointwise_conv1d_int8_preserves_rank3_shape(tmp_path):
    weight = np.random.default_rng(0).standard_normal((3, GROUP_SIZE * 2, 1), dtype=np.float32)
    out = tmp_path / "layer_0_conv_pointwise1.weights"
    save_pointwise_conv1d_int8_with_header(weight, out)
    raw = out.read_bytes()
    magic, flags, alignment, ndim = struct.unpack_from("<4sIII", raw, 0)
    dims = struct.unpack_from("<QQQQ", raw, 16)
    precision = struct.unpack_from("<I", raw, 48)[0]
    data_bytes = struct.unpack_from("<Q", raw, 52)[0]
    scales_bytes = struct.unpack_from("<Q", raw, 60)[0]
    group_size = struct.unpack_from("<I", raw, 68)[0]
    num_groups = struct.unpack_from("<I", raw, 72)[0]
    assert magic == b"CACT"
    assert flags & FLAG_HAS_SCALES
    assert alignment == 32
    assert ndim == 3
    assert dims[:3] == (3, GROUP_SIZE * 2, 1)
    assert precision == 0
    assert data_bytes == 3 * GROUP_SIZE * 2
    assert scales_bytes == 3 * 2 * 2
    assert group_size == GROUP_SIZE
    assert num_groups == 2


def test_quantize_hadamard_chunked_matches_unpadded_and_torch_bf16():
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((2053, 200), dtype=np.float32)
    scale = rng.uniform(0.5, 2.0, size=(200,)).astype(np.float32)
    t_bf16 = torch.from_numpy(arr).to(torch.bfloat16)
    for bits in (1, 2, 3, 4):
        cq_np = quantize_hadamard(t_bf16.float().numpy(), bits=bits, input_scale=scale)
        cq_bf16 = quantize_hadamard(t_bf16, bits=bits, input_scale=scale)
        assert np.array_equal(cq_np.indices, cq_bf16.indices)
        assert np.array_equal(cq_np.norms, cq_bf16.norms)
        assert np.array_equal(cq_np.input_scale, cq_bf16.input_scale)


def test_quantize_orthogonal_chunked_matches_torch_bf16():
    rng = np.random.default_rng(11)
    arr = rng.standard_normal((2051, 32), dtype=np.float32)
    scale = rng.uniform(0.5, 2.0, size=(32,)).astype(np.float32)
    t_bf16 = torch.from_numpy(arr).to(torch.bfloat16)
    cq_np = quantize_orthogonal(t_bf16.float().numpy(), bits=4, input_scale=scale)
    cq_bf16 = quantize_orthogonal(t_bf16, bits=4, input_scale=scale)
    assert np.array_equal(cq_np.indices, cq_bf16.indices)
    assert np.array_equal(cq_np.norms, cq_bf16.norms)
    assert np.array_equal(cq_np.input_scale, cq_bf16.input_scale)


def test_pack_indices_lsb_chunked_across_4096_boundary():
    rng = np.random.default_rng(19)
    n, k = 4101, 256
    for bits in (1, 2, 3, 4):
        idx = rng.integers(0, 1 << bits, size=(n, k), dtype=np.uint8)
        packed = pack_indices_lsb(idx, 128, bits)
        assert packed.shape == (n, k * bits // 8)
        ref = np.vstack([pack_indices_lsb(idx[i : i + 1], 128, bits) for i in (0, 4095, 4096, 4100)])
        assert np.array_equal(packed[[0, 4095, 4096, 4100]], ref)
