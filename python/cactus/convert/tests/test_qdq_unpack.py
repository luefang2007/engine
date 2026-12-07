from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cactus.convert.cactus_adapters.tensor_io import save_tensor_with_header
from cactus.convert.export.qdq import dequantize_cq_file, read_header, unpack_lsb_values
from cactus.convert.quantization.cq import (
    pack_indices_lsb,
    quantize_hadamard,
    quantize_orthogonal,
    write_cq_tensor,
)


def _ref_unpack_1d(packed: np.ndarray, count: int, bits: int) -> np.ndarray:
    raw_bits = np.unpackbits(packed.astype(np.uint8, copy=False), bitorder="little")[: count * bits]
    raw_bits = raw_bits.reshape(count, bits)
    out = np.zeros(count, dtype=np.uint8)
    for bit in range(bits):
        out |= raw_bits[:, bit].astype(np.uint8) << np.uint8(bit)
    return out


def _pack_1d_lsb(values: np.ndarray, bits: int) -> np.ndarray:
    raw_bits = np.zeros((values.size, bits), dtype=np.uint8)
    for bit in range(bits):
        raw_bits[:, bit] = (values >> bit) & 1
    return np.packbits(raw_bits.reshape(-1), bitorder="little")


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("count", [13, 32, 128])
def test_unpack_lsb_values_matches_reference_for_1d_and_batched(bits, count):
    rng = np.random.default_rng(100 * bits + count)
    packed_bytes = math.ceil(count * bits / 8)
    values = rng.integers(0, 1 << bits, size=(5, 3, count), dtype=np.uint8)
    packed = np.empty((5, 3, packed_bytes), dtype=np.uint8)
    for r in range(5):
        for g in range(3):
            packed[r, g] = _pack_1d_lsb(values[r, g], bits)

    got_3d = unpack_lsb_values(packed, count, bits)
    assert got_3d.shape == (5, 3, count)
    assert got_3d.dtype == np.uint8
    assert np.array_equal(got_3d, values)

    got_2d = unpack_lsb_values(packed[0], count, bits)
    assert np.array_equal(got_2d, values[0])

    got_1d = unpack_lsb_values(packed[0, 0], count, bits)
    assert np.array_equal(got_1d, _ref_unpack_1d(packed[0, 0], count, bits))


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_unpack_lsb_values_roundtrips_pack_indices_lsb(bits):
    rng = np.random.default_rng(200 + bits)
    values = rng.integers(0, 1 << bits, size=(4, 256), dtype=np.uint8)
    packed = pack_indices_lsb(values, 128, bits).reshape(4, 2, 128 * bits // 8)
    unpacked = unpack_lsb_values(packed, 128, bits).reshape(4, 256)
    assert np.array_equal(unpacked, values)


def test_read_header_reads_only_header_without_full_file_load(tmp_path, monkeypatch):
    weights_path = tmp_path / "tensor.weights"
    save_tensor_with_header(torch.ones(4, 8, dtype=torch.float16), weights_path, precision="FP16")

    def _forbid_read_bytes(self):
        raise AssertionError("read_header must not read entire file via Path.read_bytes()")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    header = read_header(weights_path)
    assert header.shape == (4, 8)
    assert header.precision == 1


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_dequantize_cq_file_non_interleaved_roundtrip(tmp_path, bits):
    torch.manual_seed(42 + bits)
    w = torch.randn(8, 256, dtype=torch.float32)
    q = quantize_hadamard(w, bits=bits)
    path = tmp_path / f"cq{bits}.weights"
    write_cq_tensor(path, q)

    header = read_header(path)
    out = dequantize_cq_file(path, header, torch.float32, row_batch_size=4)
    assert out.shape == w.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_dequantize_cq_file_orthogonal_non_interleaved_roundtrip(tmp_path, bits):
    torch.manual_seed(142 + bits)
    w = torch.randn(8, 64, dtype=torch.float32)
    q = quantize_orthogonal(w, bits=bits)
    path = tmp_path / f"cq_ortho_{bits}.weights"
    write_cq_tensor(path, q)

    header = read_header(path)
    out = dequantize_cq_file(path, header, torch.float32, row_batch_size=4)
    assert out.shape == w.shape
    assert torch.isfinite(out).all()
