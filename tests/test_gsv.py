"""Tests for rampnet/gsv.py — the production GSV path after its lift (#103).

Three things are pinned here, each of which would silently corrupt the
street-level review instrument if wrong:

1. **The click-to-angle map agrees with the pipeline's own geometry** —
   ``perspective_col_to_azimuth_deg`` is asserted against
   ``crop_half_angle_deg()`` from ``stage1_offset_tolerance.py``, not against
   a literal, so there stays exactly one definition of the crop half-angle.
2. **The sign convention survives the render.** A feature placed at a known
   clockwise azimuth in a synthetic equirectangular pano must come out at the
   predicted *rightward* column of the perspective view — the §5j residual
   convention, end to end through the real ``equirectangular_to_perspective``.
3. **The module stays importable in CI**, which deliberately has no cv2 or
   requests (requirements-dev.txt): heavy deps must be function-local, and the
   tests that need them skip rather than fail.

The renderer tests use a small synthetic pano; nothing here touches the
network, a GPU, or a checkpoint.
"""
import math
import os
import py_compile
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))

import rampnet.gsv as gsv  # noqa: E402
from stage1_offset_tolerance import crop_half_angle_deg  # noqa: E402


# --------------------------------------------------------------------------- #
# import hygiene
# --------------------------------------------------------------------------- #
def test_module_import_pulled_in_no_heavy_deps():
    """cv2/requests/torch must be lazy: CI has no cv2 or requests, and the
    sheet builder imports this module just for the pure angle helpers."""
    for name in ("cv2", "requests", "torch"):
        assert not hasattr(gsv, name), (
            f"rampnet.gsv exposes '{name}' at module level; keep it "
            f"function-local or CI (which lacks it) cannot import the module"
        )


def test_download_dataset_still_compiles_after_the_lift():
    """The production script cannot be *imported* here (its
    inference_isolator loads a checkpoint that is not in the repo), but it
    must at least still parse — a botched rewire would otherwise surface only
    on the next Stage 1 run."""
    path = os.path.join(REPO, "stage_one", "dataset_generation", "download_dataset.py")
    py_compile.compile(path, doraise=True)


def test_download_dataset_imports_the_lifted_functions_not_local_copies():
    """One definition each. If someone re-inlines a copy, the two paths can
    drift — the exact disease the KeypointModel consolidation cured."""
    path = os.path.join(REPO, "stage_one", "dataset_generation", "download_dataset.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert "from rampnet.gsv import" in src
    assert "def fetch_panorama" not in src
    assert "def equirectangular_to_perspective" not in src
    assert "def perspective_to_equirectangular" not in src
    assert "def heading_to_azimuth" not in src


# --------------------------------------------------------------------------- #
# heading_to_azimuth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "heading,expected",
    [(0, 0), (90, 90), (179, 179), (180, -180), (270, -90), (350, -10),
     (360, 0), (540, -180), (-90, -90), (-350, 10)],
)
def test_heading_to_azimuth_known_values(heading, expected):
    assert gsv.heading_to_azimuth(heading) == expected


# --------------------------------------------------------------------------- #
# the click-to-angle map vs the pipeline's own geometry
# --------------------------------------------------------------------------- #
def test_strip_right_edge_is_exactly_the_crop_half_angle():
    """Column 682 (the exclusive right bound of persp[:, 341:682]) sits at
    +crop_half_angle_deg() — the same atan(170/512), from the same single
    definition."""
    assert gsv.perspective_col_to_azimuth_deg(682) == pytest.approx(
        crop_half_angle_deg(), abs=1e-12
    )


def test_strip_is_asymmetric_and_the_left_edge_is_wider():
    """341 px left of centre vs 340 right: the left edge is -18.4577 deg,
    strictly wider than the conservative half-angle. Symmetrising the overlay
    would misdraw the left boundary by ~0.09 deg."""
    left = gsv.perspective_col_to_azimuth_deg(341)
    assert left == pytest.approx(-math.degrees(math.atan(171 / 512)), abs=1e-12)
    assert abs(left) > crop_half_angle_deg()


def test_col_deg_roundtrip():
    for col in (0.0, 100.5, 341.0, 512.0, 682.0, 1024.0):
        deg = gsv.perspective_col_to_azimuth_deg(col)
        assert gsv.azimuth_deg_to_perspective_col(deg) == pytest.approx(col, abs=1e-9)


def test_centre_is_zero_and_signs_match_the_residual_convention():
    """Right of centre = positive = clockwise. This is the §5j sign; the
    renderer test below pins the same fact through the actual projection."""
    assert gsv.perspective_col_to_azimuth_deg(512) == 0.0
    assert gsv.perspective_col_to_azimuth_deg(700) > 0
    assert gsv.perspective_col_to_azimuth_deg(300) < 0


def test_the_map_is_not_linear_in_angle():
    """The naive linear conversion (90/1024 deg per px) overstates off-centre
    angles by up to 63%; anyone 'simplifying' this to a multiply would move
    every verdict."""
    at_edge = gsv.perspective_col_to_azimuth_deg(1024)
    assert at_edge == pytest.approx(45.0, abs=1e-9)
    halfway = gsv.perspective_col_to_azimuth_deg(768)
    assert halfway < 45.0 / 2 * 1.2
    assert halfway == pytest.approx(math.degrees(math.atan(0.5)), abs=1e-9)


def test_azimuth_beyond_ninety_degrees_has_no_column():
    with pytest.raises(ValueError):
        gsv.azimuth_deg_to_perspective_col(90.0)
    with pytest.raises(ValueError):
        gsv.azimuth_deg_to_perspective_col(-90.0)


# --------------------------------------------------------------------------- #
# the renderer, end to end on a synthetic pano
# --------------------------------------------------------------------------- #
def _synthetic_equi(width=512, height=256, stripe_az_deg=0.0, stripe_px=6):
    """Black equirect pano with a white vertical stripe at the given azimuth
    relative to the pano heading. Equirect column u maps to
    lon = (u/(W-1))*2pi - pi (the §5j fact), so azimuth az sits at
    u = (az+180)/360 * (W-1)."""
    equi = np.zeros((height, width, 3), dtype=np.uint8)
    u = int(round((stripe_az_deg + 180.0) / 360.0 * (width - 1)))
    lo = max(0, u - stripe_px // 2)
    equi[:, lo:u + stripe_px // 2 + 1, :] = 255
    return equi


def _stripe_centre_column(persp):
    """Intensity centroid, not argmax: the rendered stripe is a plateau of
    saturated columns and argmax returns its left edge, which reads as a
    systematic leftward bias that has nothing to do with the projection."""
    weights = persp.sum(axis=(0, 2)).astype(np.float64)
    cols = np.arange(weights.size)
    return float((cols * weights).sum() / weights.sum())


@pytest.mark.parametrize("stripe_az", [0.0, 10.0, -10.0, 30.0])
def test_render_puts_a_feature_at_its_predicted_column(stripe_az):
    """A stripe at clockwise azimuth `a`, rendered at theta=0, must appear at
    azimuth_deg_to_perspective_col(a) — positive azimuth to the RIGHT. This
    pins the §5j sign convention through the production renderer itself, so a
    convention error anywhere in the #103 overlay stack cannot survive CI."""
    pytest.importorskip("cv2")
    equi = _synthetic_equi(stripe_az_deg=stripe_az)
    persp = gsv.equirectangular_to_perspective(equi, 90, 0.0, 0, 256, 256)
    expected = gsv.azimuth_deg_to_perspective_col(stripe_az, width=256)
    assert abs(_stripe_centre_column(persp) - expected) <= 3
    assert persp.shape == (256, 256, 3)
    assert persp.dtype == np.uint8


def test_render_centres_the_stripe_when_theta_points_at_it():
    """theta is 'aim the view at this azimuth': rendering with theta equal to
    the stripe's azimuth recentres it — the production crop's whole premise
    (the government bearing becomes column 512 of 1024)."""
    pytest.importorskip("cv2")
    equi = _synthetic_equi(stripe_az_deg=25.0)
    persp = gsv.equirectangular_to_perspective(equi, 90, 25.0, 0, 256, 256)
    assert abs(_stripe_centre_column(persp) - 128) <= 3


# --------------------------------------------------------------------------- #
# fetch_panorama never returns a partial panorama
# --------------------------------------------------------------------------- #
@pytest.fixture
def tile_server(monkeypatch):
    """An 8x4-tile pano behind a fake tile endpoint. ``failures[(x, y)]`` is how
    many times that tile fails first, and ``failures["how"]`` is the failure:
    "http 500", "raise" or "truncated". ``failures["calls"]`` lists every request
    and, as ``("pause", seconds)``, every pause; nothing really sleeps.
    requests is stubbed to stay off the network, and cv2 so that the resize keeps
    whole tiles and columns stay countable."""
    import io
    import types
    from PIL import Image
    calls = []
    failures = {"how": "http 500", "calls": calls}
    monkeypatch.setattr(gsv, "time", types.SimpleNamespace(
        sleep=lambda s: calls.append(("pause", s))))

    class Session:
        def mount(self, *a):
            pass

        def get(self, url, **kw):
            q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
            x, y = int(q["x"]), int(q["y"])
            calls.append((x, y))
            failing = failures.get((x, y), 0) > 0
            if failing:
                failures[(x, y)] -= 1
                if failures["how"] == "raise":
                    raise OSError("connection reset")
                if failures["how"] == "http 500":
                    return types.SimpleNamespace(status_code=500, content=b"")
                if failures["how"] != "truncated":
                    # not an Exception, so fetch_panorama's own except cannot hide it
                    pytest.fail(f"unknown failure {failures['how']!r}")
            inside = x < 8 and y < 4
            buf = io.BytesIO()
            color = (20 * x + 20, 40 * y + 40, 200) if inside else (0, 0, 0)
            Image.new("RGB", (512, 512), color).save(buf, format="PNG")
            body = buf.getvalue()
            if failing:   # truncated: the header is whole, so Image.open accepts it
                body = body[:len(body) // 2]
            return types.SimpleNamespace(status_code=200, content=body)

    requests = types.ModuleType("requests")
    requests.Session = Session
    adapters = types.ModuleType("requests.adapters")
    adapters.HTTPAdapter = lambda **kw: None
    cv2 = types.ModuleType("cv2")
    cv2.INTER_LINEAR = cv2.COLOR_RGB2BGR = 1
    cv2.resize = lambda a, wh, interpolation=None: np.asarray(
        Image.fromarray(a).resize(wh, Image.NEAREST))
    cv2.cvtColor = lambda a, code: a[..., ::-1]
    for name, mod in (("requests", requests), ("requests.adapters", adapters), ("cv2", cv2)):
        monkeypatch.setitem(sys.modules, name, mod)
    return failures


@pytest.mark.parametrize("how", ["http 500", "raise", "truncated"])
@pytest.mark.parametrize("tile", [
    (4, 1), (7, 4), (7, 3), (8, 3),    # probes of the panorama's size
    (2, 2),                            # one of the other tiles
])
def test_a_tile_that_fails_once_is_fetched_again(tile_server, tile, how):
    whole = gsv.fetch_panorama("P")
    assert whole.shape == (2048, 4096, 3) and (whole.sum(axis=2) > 0).all()
    tile_server.update({tile: 1, "how": how})
    assert np.array_equal(gsv.fetch_panorama("P"), whole)


@pytest.mark.parametrize("how", ["http 500", "raise", "truncated"])
@pytest.mark.parametrize("tile", [(4, 1), (2, 2)])
def test_a_failing_tile_is_tried_exactly_twice(tile_server, tile, how):
    tile_server.update({tile: 99, "how": how})
    assert gsv.fetch_panorama("P") is None
    assert tile_server["calls"].count(tile) == 2


def test_a_healthy_tile_is_requested_once_with_no_pause(tile_server):
    assert gsv.fetch_panorama("P") is not None
    probed_past_the_edge = {(7, 4), (8, 3)}
    grid = {(x, y) for x in range(8) for y in range(4)}
    assert sorted(tile_server["calls"]) == sorted(grid | probed_past_the_edge)


def test_there_is_a_pause_before_the_second_try(tile_server):
    tile_server[(4, 1)] = 99
    assert gsv.fetch_panorama("P") is None
    assert gsv.TILE_RETRY_PAUSE_S > 0
    assert tile_server["calls"] == [(4, 1), ("pause", gsv.TILE_RETRY_PAUSE_S), (4, 1)]


def test_the_fixture_refuses_an_unknown_failure(tile_server):
    tile_server.update({(2, 2): 1, "how": "truncatd"})
    with pytest.raises(pytest.fail.Exception, match="truncatd"):
        gsv.fetch_panorama("P")


@pytest.mark.parametrize("lost", [
    [(2, 2)],                          # was a black hole in the image
    [(x, 0) for x in range(8)],        # was cropped off, and the rest stretched
    [(7, 3)],                          # was taken for the right edge; one column lost
])
def test_a_panorama_with_a_lost_tile_is_none(tile_server, lost):
    tile_server.update({xy: 99 for xy in lost})
    assert gsv.fetch_panorama("P") is None
