"""Shared geometry of the openrig track: inventory points <-> pano pixels, and their matching.

Flat ground, camera at H metres, centre column = the compass heading (the labeler's convention for
Mapillary). Pose is not applied: flat is the labeler's measured default. numpy/scipy only.
"""
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

H = 2.6
M_LAT = 110950.0
RAMP_AREAS = ('philadelphia_pa', 'dc', 'boston_ma', 'arlington_va', 'fairfax_tysons_va', 'alexandria_va')


def m_lng(lat):
    return 111320.0 * math.cos(math.radians(lat))


def load_inventories(d):
    """{area: (n, 2) lng/lat of curb ramps the inventory calls present}. Missing, uninspected and
    'no curb ramp' records are dropped here and returned apart, in `absent`."""
    def rd(name, keep):
        yes, no = [], []
        for f in json.load(open(f'{d}/{name}.json'))['features']:
            g = f.get('geometry') or {}
            if not isinstance(g.get('x'), (int, float)):
                continue
            k = keep(f['attributes'])
            (yes if k else no if k is False else []).append((g['x'], g['y']))
        return np.array(yes, float).reshape(-1, 2), np.array(no, float).reshape(-1, 2)

    vd = lambda a: None if a['SURFACE'] is None else 'No Curb Ramp' not in a['SURFACE']   # noqa: E731
    f1, a1 = rd('vdot__fairfax_tysons_va', vd)
    f2, a2 = rd('vdot__alexandria_va', vd)
    raw = {
        # aerial inventory by the city, 2021
        'philadelphia_pa': rd('phl_eagleview__philadelphia_pa', lambda a: a['Status'] != 'No Ramp'),
        'dc': rd('dc_ada__dc', lambda a: {'Good': True, 'Fair': True, 'Non-Compliant': True,
                                          'Missing': False}.get(a['CONDITION'])),
        'boston_ma': rd('boston__boston_ma', lambda a: None if a['cond'].startswith('U') else True),
        'arlington_va': rd('arlington__arlington_va', lambda a: True),
        'fairfax_tysons_va': (f1, a1), 'alexandria_va': (f2, a2)}
    return {k: v[0] for k, v in raw.items()}, {k: v[1] for k, v in raw.items()}


def to_polar(pano, lnglat):
    """(bearing deg, distance m) of lng/lat points from a pano's position."""
    p = np.asarray(lnglat, float).reshape(-1, 2)
    e = (p[:, 0] - pano['lng']) * m_lng(pano['lat'])
    n = (p[:, 1] - pano['lat']) * M_LAT
    return np.degrees(np.arctan2(e, n)) % 360, np.hypot(e, n)


def polar_to_xy(heading, bearing, dist, h=H):
    """Pano fractions of ground points. >>> polar_to_xy(90., np.array([90.]), np.array([2.6]))[0][1]
    0.75"""
    x = (0.5 + (np.asarray(bearing) - heading) / 360.0) % 1.0
    y = 0.5 + np.degrees(np.arctan2(h, np.asarray(dist))) / 180.0
    return np.stack([x, y], -1)


def xy_to_polar(heading, xy, h=H):
    """Inverse of polar_to_xy; points at or above the horizon come back at distance inf."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    dip = np.radians((xy[:, 1] - 0.5) * 180.0)
    with np.errstate(divide='ignore'):
        d = np.where(dip > 1e-4, h / np.tan(np.maximum(dip, 1e-4)), np.inf)
    return (heading + (xy[:, 0] - 0.5) * 360.0) % 360, d


def cost(b_i, d_i, b_p, d_p, s_lat=1.5, s_r=(1.0, 0.15)):
    """Pairwise mismatch between inventory points and peaks, in sigmas: cross-ray metres and
    range metres (range error grows with distance)."""
    db = (np.asarray(b_p)[None, :] - np.asarray(b_i)[:, None] + 180) % 360 - 180
    di, dp = np.asarray(d_i)[:, None], np.asarray(d_p)[None, :]
    with np.errstate(invalid='ignore'):
        lat = np.where(np.abs(db) < 90, di * np.sin(np.radians(db)), 1e6)
        r = (dp - di) / (s_r[0] + s_r[1] * di)
    c = np.hypot(lat / s_lat, r)
    return np.where(np.isfinite(c), c, 1e6)


def match(b_i, d_i, b_p, d_p, gate, **kw):
    """One-to-one inventory -> peak assignment within `gate` sigmas. Returns [(i, j, cost)]."""
    if not len(b_i) or not len(b_p):
        return []
    c = np.minimum(cost(b_i, d_i, b_p, d_p, **kw), gate + 1e3)
    ii, jj = linear_sum_assignment(np.minimum(c, gate * 1.001))
    return [(int(i), int(j), float(c[i, j])) for i, j in zip(ii, jj) if c[i, j] <= gate]
