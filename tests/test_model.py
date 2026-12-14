"""Smoke tests for the canonical KeypointModel.

Run inside the project conda environment (torch/timm required):
    pytest tests/ -v

These guard the one invariant that matters for every released checkpoint:
the state_dict key layout of rampnet.model.KeypointModel must stay identical
to the layout the paper-era training scripts saved (feature_extractor as
Sequential over backbone.children()[:-2], plus the 4-layer head).
"""
import os
import sys

import timm
import torch
import torch.nn as nn
import pytest

from rampnet.model import (
    BACKBONE_NAME,
    CROP_HEATMAP_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PANO_HEATMAP_SIZE,
    KeypointModel,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class LegacyTrainKeypointModel(nn.Module):
    """Verbatim copy of the paper-era train-time construction (v1.0-iccv2025
    stage_two/train.py). All released checkpoints carry this key layout."""

    def __init__(self, heatmap_size):
        super().__init__()
        backbone = timm.create_model(BACKBONE_NAME, pretrained=False)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-2])
        in_channels = backbone.num_features
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(size=heatmap_size, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 1, kernel_size=1)
        )


@pytest.mark.parametrize("heatmap_size", [PANO_HEATMAP_SIZE, CROP_HEATMAP_SIZE])
def test_state_dict_keys_match_paper_checkpoints(heatmap_size):
    canonical = KeypointModel(heatmap_size=heatmap_size, pretrained_backbone=False)
    legacy = LegacyTrainKeypointModel(heatmap_size=heatmap_size)
    canonical_sd = canonical.state_dict()
    legacy_sd = legacy.state_dict()
    assert list(canonical_sd.keys()) == list(legacy_sd.keys())
    for key in canonical_sd:
        assert canonical_sd[key].shape == legacy_sd[key].shape, key


def test_legacy_checkpoint_loads_strictly():
    legacy = LegacyTrainKeypointModel(heatmap_size=PANO_HEATMAP_SIZE)
    canonical = KeypointModel(heatmap_size=PANO_HEATMAP_SIZE, pretrained_backbone=False)
    canonical.load_state_dict(legacy.state_dict())  # must not raise


@pytest.mark.parametrize("heatmap_size", [PANO_HEATMAP_SIZE, CROP_HEATMAP_SIZE])
def test_forward_shape(heatmap_size):
    model = KeypointModel(heatmap_size=heatmap_size, pretrained_backbone=False).eval()
    # Small input keeps this CPU-friendly; the Upsample head fixes the output
    # size regardless of input resolution.
    x = torch.zeros(1, 3, 128, 256)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, heatmap_size[0], heatmap_size[1])


# --- Selectable backbone (#107) ---------------------------------------------------------

from rampnet.model import (  # noqa: E402
    BACKBONE_ENV,
    DINOV3_CONVNEXT_BASE,
    check_normalization,
    resolve_backbone,
)


def test_resolve_backbone_precedence(monkeypatch):
    monkeypatch.delenv(BACKBONE_ENV, raising=False)
    assert resolve_backbone() == BACKBONE_NAME
    monkeypatch.setenv(BACKBONE_ENV, DINOV3_CONVNEXT_BASE)
    assert resolve_backbone() == DINOV3_CONVNEXT_BASE
    assert resolve_backbone(BACKBONE_NAME) == BACKBONE_NAME  # an argument beats the env


def test_default_backbone_when_env_unset(monkeypatch):
    monkeypatch.delenv(BACKBONE_ENV, raising=False)
    assert KeypointModel(pretrained_backbone=False).backbone_name == BACKBONE_NAME


def test_dinov3_convnext_same_head_and_stride():
    """#107's candidate drops into the same head: 1024 channels at stride 32."""
    if DINOV3_CONVNEXT_BASE not in timm.list_pretrained("convnext_base*"):
        pytest.skip("this timm has no DINOv3 ConvNeXt configs")
    model = KeypointModel(pretrained_backbone=False, backbone_name=DINOV3_CONVNEXT_BASE).eval()
    assert model.head[0].in_channels == 1024
    x = torch.zeros(1, 3, 128, 256)
    with torch.no_grad():
        assert model.feature_extractor(x).shape == (1, 1024, 4, 8)
        assert model(x).shape == (1, 1, *PANO_HEATMAP_SIZE)
    # It is ConvNeXt V1: LayerScale in all 36 blocks and no GRN, where V2 has a GRN in each.
    default = KeypointModel(pretrained_backbone=False, backbone_name=BACKBONE_NAME)
    grn = [sum(type(m).__name__ == "GlobalResponseNorm" for m in k.modules())
           for k in (model, default)]
    assert grn == [0, 36]
    assert sum(n.endswith("gamma") for n, _ in model.named_parameters()) == 36


def test_checkpoints_do_not_cross_backbones():
    """ConvNeXt V1 has no GRN parameters, so a strict load across backbones must raise."""
    if DINOV3_CONVNEXT_BASE not in timm.list_pretrained("convnext_base*"):
        pytest.skip("this timm has no DINOv3 ConvNeXt configs")
    default = KeypointModel(pretrained_backbone=False, backbone_name=BACKBONE_NAME)
    dinov3 = KeypointModel(pretrained_backbone=False, backbone_name=DINOV3_CONVNEXT_BASE)
    with pytest.raises(RuntimeError):
        dinov3.load_state_dict(default.state_dict())
    with pytest.raises(RuntimeError):
        default.load_state_dict(dinov3.state_dict())


class _Fake(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pretrained_cfg = cfg


@pytest.mark.parametrize("cfg,key", [
    ({'mean': (0.5, 0.5, 0.5), 'std': tuple(IMAGENET_STD)}, "mean"),
    ({'mean': tuple(IMAGENET_MEAN), 'std': (0.5, 0.5, 0.5)}, "std"),
    ({'mean': tuple(IMAGENET_MEAN), 'std': tuple(IMAGENET_STD[:2])}, "std"),
    ({}, "mean"), (None, "mean")])
def test_backbones_with_other_statistics_are_refused(monkeypatch, cfg, key):
    """Each statistic on its own, and a backbone that does not state them; by the check, and by
    the constructor that has to call it."""
    with pytest.raises(ValueError, match=f"with {key}="):
        check_normalization(_Fake(cfg), 'fake')
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _Fake(cfg))
    with pytest.raises(ValueError, match=f"with {key}="):
        KeypointModel(pretrained_backbone=False, backbone_name='fake')


def test_a_run_resumes_only_on_its_own_backbone():
    """train.py is a script, so the guard is lifted out of it and its call sites are read."""
    sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))
    from check_lr_schedule_135 import load_from_train_py
    check = load_from_train_py("check_resume_backbone",
                               BACKBONE_NAME=BACKBONE_NAME).check_resume_backbone
    check({}, BACKBONE_NAME)                                # written before --backbone existed
    check({'backbone': DINOV3_CONVNEXT_BASE}, DINOV3_CONVNEXT_BASE)
    for saved, asked in (({}, DINOV3_CONVNEXT_BASE),
                         ({'backbone': DINOV3_CONVNEXT_BASE}, BACKBONE_NAME)):
        with pytest.raises(SystemExit, match="trained with backbone"):
            check(saved, asked)
    with open(os.path.join(REPO, "stage_two", "train.py"), encoding="utf-8") as f:
        src = f.read()
    assert "    check_resume_backbone(checkpoint, backbone_name, checkpoint_file)\n" in src
    writes = src.count("torch.save({")
    assert writes == src.count("torch.save({**MASK_STATE, 'backbone': backbone_name,") == 4
