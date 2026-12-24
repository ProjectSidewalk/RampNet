"""Geometry and label-rule checks of the openrig track (CPU, no images)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts', 'openrig')]
import crop_place as C                                                          # noqa: E402
import harvest_geo as G                                                         # noqa: E402
from rampnet.stage1_geometry import equirect_point_to_strip                     # noqa: E402


def test_strip_matches_stage1_geometry():
    rng = np.random.default_rng(0)
    for _ in range(200):
        u, v, th = rng.random(), rng.random(), rng.uniform(-180, 180)
        x, y = C.ray_xy(*C.strip_rays(u, v, th))
        sx, sy = equirect_point_to_strip(float(x), float(y), th)
        assert abs(sx / (2048 / 3) - u) < 1e-6 and abs(sy / 2048 - v) < 1e-6


def test_polar_round_trip():
    b, d = np.array([10., 200., 359.]), np.array([4., 8., 14.])
    b2, d2 = G.xy_to_polar(300., G.polar_to_xy(300., b, d))
    assert np.allclose(b, b2) and np.allclose(d, d2)


def test_match_is_one_to_one_and_gated():
    m = G.match(np.array([10., 12.]), np.array([8., 8.]), np.array([11.]), np.array([8.]), 2.0)
    assert len(m) == 1
    assert G.match(np.array([10.]), np.array([8.]), np.array([190.]), np.array([8.]), 2.0) == []


def test_label_rule_drops_unreported_placements():
    """A placement the ensemble does not report becomes an ignore point, never a positive."""
    from build_labels import label_pano
    p = {'h': 0., 'creator': 'c', 'rig': 'x'}
    a, b = (G.polar_to_xy(0., np.array([t]), np.array([8.]))[0].tolist() for t in (40., 200.))
    r = {'strips': [[40., 8., 7, 1], [200., 8., 9, 1], [120., 8., -1, 0]],
         'peaks': [[[*a, .9, 40., np.degrees(np.arctan2(G.H, 8.))]], [[*b, .9, 200., np.degrees(np.arctan2(G.H, 8.))]],
                   [[.8, .6, .9, 120., 18.]]]}
    pos, st, inv, ign = label_pano(p, r, [[*a, .6]], G.H, 2., .4, 15., .30)
    assert inv == [7] and st == ['strong'] and np.allclose(pos, [a])
    assert any(np.allclose(q, b) for q in ign) and any(np.allclose(q, [.8, .6]) for q in ign)


def test_roots_have_equal_draws_and_no_reviewed_pano(tmp_path, monkeypatch):
    import json
    import build_roots
    rep = tmp_path / 'rep'; rep.mkdir(); st = tmp_path / 'st' / 'ab'; st.mkdir(parents=True)
    for i in range(30):
        (rep / f'g{i}.jpg').write_bytes(b''); (rep / f'g{i}.json').write_text('{}')
    rows = [{'pano_id': f'ab{i}', 'pano_meta': {'set': 'm'}, 'supervision': {'sources': ['strong']}} for i in range(3)]
    (tmp_path / 'lab').write_text('\n'.join(json.dumps(r) for r in rows)); (tmp_path / 'never').write_text('g3\n')
    monkeypatch.setattr(sys, 'argv', ['x', '--replay', str(rep), '--labels', str(tmp_path / 'lab'), '--stores',
                                      f"m={tmp_path / 'st'}", '--out', str(tmp_path / 'o'), '--never',
                                      str(tmp_path / 'never'), '--draws', '20'])
    build_roots.main()
    c, t = ((tmp_path / 'o' / f'{a}.ids').read_text().split() for a in 'CT')
    assert len(c) == len(t) == len(set(c)) == len(set(t)) == 20 and 'g3' not in c + t
    assert sum(x.startswith('ab') for x in t) == 10 and set(x for x in t if x[0] == 'g') <= set(c)


def test_tilted_ray_moves_and_level_ray_does_not():
    x0, y0 = C.ray_xy(np.array([0.]), np.array([-20.]))
    assert np.allclose([x0[0], y0[0]], [.5, .5 + 20 / 180])
    assert np.allclose(C.ray_xy(np.array([0.]), np.array([-20.]), (0., 0.)), [x0, y0])
    x1, y1 = C.ray_xy(np.array([0.]), np.array([-20.]), (5., 0.))       # nose down by 5: 5 degrees higher
    assert np.allclose(y1 - y0, -5 / 180, atol=1e-6) and np.allclose(x1, x0)
