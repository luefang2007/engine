from __future__ import annotations

import json
import struct

import pytest

from cactus.convert.handoff_probe import _PROBE_FORMAT, _PROBE_LAYER, _PROBE_MAGIC, export_handoff_probe


@pytest.mark.parametrize("model_id", ["google/gemma-4-e2b-it", "Cactus-Compute/gemma-4-e2b-it-hybrid"])
def test_export_handoff_probe_supports_gemma4_e2b_variants(tmp_path, model_id):
    out_dir = tmp_path / "bundle"
    assert export_handoff_probe(out_dir, model_id) is True

    bin_path = out_dir / "handoff_probe.bin"
    meta_path = out_dir / "handoff_probe.json"
    assert bin_path.exists() and meta_path.exists()

    raw = bin_path.read_bytes()
    assert raw[:8] == _PROBE_MAGIC
    version, feat_dim, t_h, h1, h2 = struct.unpack("<IIIII", raw[8:28])
    assert (version, feat_dim, t_h, h1, h2) == (1, 1536, 32, 128, 64)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta == {"format": _PROBE_FORMAT, "layer": _PROBE_LAYER, "feat_dim": 1536, "t_h": 32}


def test_export_handoff_probe_skips_unrelated_models(tmp_path):
    assert export_handoff_probe(tmp_path / "other", "Qwen/Qwen3-0.6B") is False
    assert not (tmp_path / "other" / "handoff_probe.bin").exists()
