"""Stage 2 ``--yaw-shift`` (crosswalk arm A): off means off, on is an exact circular roll.

Load-bearing properties, each of which would fail silently on the cluster:

1. **Off is unchanged.** With ``yaw_shift_seed=None`` the dataset output still matches
   ``GOLDEN_OFF`` of tests/test_train_augment_82.py (the published recipe's data path).
2. **On, every map moves together.** For a sparse pano with ignore and negative points,
   the shifted (image, heatmap, weight) equals the unshifted triple rolled along x by the
   drawn shift, the image by 4x the heatmap's columns. So labels, ignore discs and negative
   discs wrap the 0/360 seam exactly as the pixels do.
3. **The shift never touches the global ``random`` stream,** so flips stay paired with a
   same-seed control, and it is a pure function of (seed, epoch, index), so a resume
   re-draws what an uninterrupted run would have.

CPU only, synthetic images, no network, no checkpoint.
"""
import json
import math
import os
import random
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402
import torchvision.transforms.functional as F  # noqa: E402
from torchvision import transforms  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))
sys.path.insert(0, os.path.join(REPO, "tests"))
from check_lr_schedule_135 import load_from_train_py  # noqa: E402
from rampnet import augment as A  # noqa: E402
from test_train_augment_82 import GOLDEN_OFF, _digest, _make_split  # noqa: E402

HM = (16, 32)       # heatmap (H, W); the synthetic images are 128 x 64, so the image is 4x wider


def _lift():
    return load_from_train_py(
        "EquiHeatmapDataset", "generate_heatmap_from_points", "generate_weight_from_points",
        "generate_dense_ignore_weight", "supervision_ignore_boxes", "supervision_negative_points",
        "add_negative_weight", "NEGATIVE_MIN_DIST", "supervision_mode", "SUPERVISION_MODES",
        "_point_list", "_nearest_dist_sq", "yaw_shift_cells", "roll_yaw",
        os=os, json=json, math=math, np=np, torch=torch, Image=Image, F=F,
        random=random, rank=0, A=A, Dataset=torch.utils.data.Dataset)


def _dataset(mod, root, **kw):
    return mod.EquiHeatmapDataset(
        root_dir=root, split="train", target_heatmap_shape=HM,
        transform_input=transforms.ToTensor(),
        points_to_heatmap_transform_fn=mod.generate_heatmap_from_points,
        apply_horizontal_flip=True, **kw)


def _sparse_split(root):
    """One sparse pano whose positive, ignore point and negative sit near the 0/360 seam."""
    split = os.path.join(root, "train")
    os.makedirs(split)
    arr = np.random.default_rng(1).integers(0, 256, size=(64, 128, 3), dtype=np.uint8)
    Image.fromarray(arr).save(os.path.join(split, "s0.png"))
    with open(os.path.join(split, "s0.json"), "w") as f:
        json.dump({"curb_ramp_points_normalized": [[0.98, 0.6]],
                   "supervision": {"mode": "sparse", "ignore_points": [[0.5, 0.6]],
                                   "negative_points": [[0.2, 0.7]]}}, f)
    return root


def test_off_is_bit_identical_to_the_published_dataset(tmp_path):
    mod = _lift()
    root = _make_split(str(tmp_path))
    assert _digest(_dataset(mod, root)) == GOLDEN_OFF
    assert _digest(_dataset(mod, root, yaw_shift_seed=None)) == GOLDEN_OFF


@pytest.mark.parametrize("epoch", [0, 1, 5])
def test_on_rolls_image_heatmap_and_weight_together(tmp_path, epoch):
    mod = _lift()
    root = _sparse_split(str(tmp_path))
    off = _dataset(mod, root, loss_mask=True)
    on = _dataset(mod, root, loss_mask=True, yaw_shift_seed=11)
    off.aug_epoch = on.aug_epoch = epoch
    random.seed(3)
    a = off[0]
    random.seed(3)
    b = on[0]
    k = mod.yaw_shift_cells(11, epoch, 0, HM[1])
    assert b[0].shape == a[0].shape and b[0].shape[-1] == 4 * HM[1]
    assert torch.equal(b[0], torch.roll(a[0], 4 * k, dims=-1))
    assert torch.equal(b[1], torch.roll(a[1], k, dims=-1))
    assert torch.equal(b[2], torch.roll(a[2], k, dims=-1))


def test_some_shift_moves_the_seam(tmp_path):
    """Across many epochs the draw is not stuck at 0 (else the flag would do nothing)."""
    mod = _lift()
    shifts = {mod.yaw_shift_cells(1, e, 0, HM[1]) for e in range(50)}
    assert len(shifts) > 10 and shifts <= set(range(HM[1]))


def test_flips_are_the_same_stream_and_global_random_is_untouched(tmp_path):
    mod = _lift()
    root = _make_split(str(tmp_path))
    out = {}
    for name, kw in (("off", {}), ("on", {"yaw_shift_seed": 5})):
        ds = _dataset(mod, root, **kw)
        random.seed(7)
        hms = [ds[i][1] for _ in range(3) for i in range(len(ds))]
        out[name] = (hms, random.random())
    assert out["off"][1] == out["on"][1]
    # each "on" heatmap is its "off" twin rolled: same flip, only the yaw differs
    for n, (a, b) in enumerate(zip(out["off"][0], out["on"][0])):
        i = n % 6
        k = mod.yaw_shift_cells(5, 0, i, HM[1])
        assert torch.equal(b, torch.roll(a, k, dims=-1))


def test_draw_is_a_pure_function_of_seed_epoch_index():
    mod = _lift()
    first = [mod.yaw_shift_cells(2, 0, i, 1024) for i in (5, 3, 9)]
    again = [mod.yaw_shift_cells(2, 0, i, 1024) for i in (9, 3, 5)][::-1]
    assert first == again
    assert any(mod.yaw_shift_cells(2, 0, i, 1024) != mod.yaw_shift_cells(3, 0, i, 1024)
               for i in range(10))


def test_roll_refuses_a_width_that_is_not_a_multiple():
    mod = _lift()
    with pytest.raises(ValueError):
        mod.roll_yaw((torch.zeros(1, 1, 10), torch.zeros(1, 1, 4)), 1)


def test_flag_parses_and_defaults_off():
    import argparse
    mod = load_from_train_py("parse_args", "PRESET_LR", "LR_SCHEDULES", argparse=argparse,
                             HISTORICAL_SEED=42, A=A)
    argv = sys.argv
    try:
        sys.argv = ["train.py"]
        assert mod.parse_args().yaw_shift is False
        sys.argv = ["train.py", "--yaw-shift"]
        assert mod.parse_args().yaw_shift is True
    finally:
        sys.argv = argv
