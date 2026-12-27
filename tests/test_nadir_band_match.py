"""Tests for ``scripts/analysis/nadir_band_match.band_tops`` (Rio Linda, #309).

Synthetic panos only: noise imagery with an identical patch pasted over the bottom rows.
The images are written at the script's working size (1024x512), so its resize is a no-op,
and losslessly (PNG bytes under a ``.jpg`` name, which PIL opens by content), so the
expected band top is exact.
"""
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))

import nadir_band_match as nbm  # noqa: E402

W, H = 1024, 512


def _write(dirpath, name, top_row, patch, rng):
    img = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    img[top_row:] = patch[top_row:]
    Image.fromarray(img).save(os.path.join(dirpath, f"{name}.jpg"), format="PNG")


def test_one_shared_patch_is_found_at_its_top_row(tmp_path):
    rng = np.random.default_rng(0)
    patch = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    for i in range(3):
        _write(tmp_path, f"p{i}", 400, patch, rng)
    tops = nbm.band_tops(str(tmp_path))
    assert tops == {f"p{i}": 400 / H for i in range(3)}


def test_two_mounts_with_two_panos_each_get_their_own_top(tmp_path):
    rng = np.random.default_rng(1)
    roof = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    rack = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    for i in range(3):
        _write(tmp_path, f"roof{i}", 400, roof, rng)
    for i in range(2):
        _write(tmp_path, f"rack{i}", 380, rack, rng)
    tops = nbm.band_tops(str(tmp_path))
    assert {k: v for k, v in tops.items() if k.startswith("roof")} == {
        f"roof{i}": 400 / H for i in range(3)}
    assert {k: v for k, v in tops.items() if k.startswith("rack")} == {
        f"rack{i}": 380 / H for i in range(2)}


def test_a_pano_with_no_shared_patch_gets_none(tmp_path):
    rng = np.random.default_rng(2)
    patch = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    for i in range(2):
        _write(tmp_path, f"p{i}", 400, patch, rng)
    Image.fromarray(rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)).save(
        os.path.join(tmp_path, "lone.jpg"), format="PNG")
    assert nbm.band_tops(str(tmp_path))["lone"] is None
