from __future__ import annotations

import stat

from cactus.convert.export.files import copy_runtime_files
from cactus.convert.export.qdq import copy_config_files


def test_copy_runtime_files_creates_writable_copies_from_readonly_sources(tmp_path):
    src = tmp_path / "snapshot"
    src.mkdir()
    tok = src / "tokenizer.json"
    tok.write_text('{"model": {"type": "BPE"}}', encoding="utf-8")
    tok.chmod(0o444)

    out = tmp_path / "out"
    out.mkdir()
    copy_runtime_files(src, out)

    copied = out / "tokenizer.json"
    assert copied.read_text(encoding="utf-8") == '{"model": {"type": "BPE"}}'
    assert stat.S_IMODE(copied.stat().st_mode) & stat.S_IWUSR
    copied.write_text('{"updated": true}', encoding="utf-8")

    copied.chmod(0o444)
    copy_runtime_files(src, out)
    assert stat.S_IMODE(copied.stat().st_mode) & stat.S_IWUSR


def test_copy_config_files_creates_writable_copies_from_readonly_sources(tmp_path):
    src = tmp_path / "bundle"
    src.mkdir()
    tok = src / "tokenizer.json"
    tok.write_text('{"model": {"type": "BPE"}}', encoding="utf-8")
    tok.chmod(0o444)

    out = tmp_path / "qdq"
    out.mkdir()
    copied = copy_config_files(src, out)

    assert copied == ["tokenizer.json"]
    target = out / "tokenizer.json"
    assert stat.S_IMODE(target.stat().st_mode) & stat.S_IWUSR
    target.write_text('{"updated": true}', encoding="utf-8")
