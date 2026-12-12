"""Ground-truth labeling tool: the spot-check gallery, ported onto the benchmark bundle.

Renders a self-contained, single-pano-at-a-time viewer (``index.html``) for producing
and revising the human ground truth that :mod:`rampnet.validation` scores. A reviewer
judges every model detection (correct / false positive / duplicate / unsure) *and*
scans the whole panorama for ramps the model missed, exporting a ``verdicts.json`` that
``scripts/score_validation.py`` turns into precision/recall.

This is the RampNet home of the tool that used to live in the deployment repo
(sidewalk-auto-labeler) and re-download imagery through its ``sources/``. Here it
instead consumes the **benchmark bundle** (issue #21): ``benchmark/<city>/`` with
``panos/<id>.<ext>`` (native-res images), ``records.jsonl`` (Stage-1 detections + pano
metadata), and an optional ``verdicts.json`` to prefill for revision. Nothing is
fetched from the network — the bundle is the single source of pixels and detections.

Fairness note (issue #26 #1): crops and the full-pano view are rendered at the model's
input resolution (4096x2048), **never** the native image. Mapillary panos are commonly
11000x5500; showing the reviewer more than the model saw would bias recall. The full
pano gets pan/zoom so a reviewer scanning for misses sees exactly the model's pixels.

The viewer's verdict schema and its "reviewed" gate mirror :func:`rampnet.validation.collect`
(``dets`` values ``true``/``false``/``"unsure"``/``"duplicate"``, ``missed`` marks, the
``no_missed`` false-negative confirmation) — keep the two in sync.

It also captures **reviewer notes**, which nothing scores: a split-level ``review_notes``
block (what fought the rubric, how confident the reviewer is in the pass) and a per-pano
``note``. Both round-trip — an existing verdicts.json prefills them and Export writes them
back — so re-reviewing a city revises its caveats instead of silently deleting them.
``scripts/score_validation.py`` prints ``review_notes`` above the numbers.

Usage:
    python scripts/gt_gallery.py benchmark/bend
    python scripts/gt_gallery.py benchmark/richmond --out /tmp/richmond_gallery
    python scripts/gt_gallery.py benchmark/bend --resample --sample 80   # re-sample a raw bundle

Then open the printed ``index.html`` (VS Code Live Server, ``python -m http.server``, or
just open the file), review, click "Export verdicts", and save the download back over
``benchmark/<city>/verdicts.json`` to re-score.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

# The pipeline runs the model at a fixed 2048x4096 input, so the gallery renders at that
# same resolution — the fair comparison. Native panos (up to 16384x8192 here) are only
# ever downscaled to this; they are never shown at full size. See issue #26 #1.
MODEL_WIDTH, MODEL_HEIGHT = 4096, 2048
CROP_SIZE = 512        # per-detection close-up, taken at model resolution
TOP_N_BY_COUNT = 5     # the densest panos are always included (group "top")
RENDER_WORKERS = 8

# Native panos exceed PIL's decompression-bomb guard (16384x8192 = 134 MP). These are
# our own vetted benchmark images, so lift the cap rather than have the resize error out.
Image.MAX_IMAGE_PIXELS = None

# Two validation panos closer than this almost certainly show the same physical curb
# ramps, so the sampler keeps selected panos at least this far apart: a reviewer never
# judges the same ramps twice, and precision/recall aren't inflated by correlated
# duplicates. Well above the Mapillary thinning spacing (~5 m) since that's coverage.
DEFAULT_MIN_SPACING_M = 30


# --- Spatially de-clustered sampler (ported verbatim from the deployment tool) -------

def _haversine_m(lat1, lng1, lat2, lng2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _coords(record):
    """(lat, lng) for a record, or None if it carries no position."""
    p = record['pano']
    lat, lng = p.get('lat'), p.get('lng')
    return (lat, lng) if lat is not None and lng is not None else None


class _SpatialIndex:
    """Grid of accepted points for fast 'is anything within min_spacing?' checks.

    Cell size == min_spacing, so any point within range lies in one of the nine
    neighbouring cells — the acceptance test touches a handful of points, not the
    whole accepted set, so selection stays cheap on city-sized candidate pools.
    """

    def __init__(self, min_spacing):
        self.s = max(min_spacing, 1e-9)
        self.cells = {}

    def _key(self, lat, lng):
        clat = self.s / 111320.0
        clng = self.s / (111320.0 * max(0.01, math.cos(math.radians(lat))))
        return (math.floor(lat / clat), math.floor(lng / clng))

    def far_enough(self, lat, lng):
        kx, ky = self._key(lat, lng)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for plat, plng in self.cells.get((kx + dx, ky + dy), ()):
                    if _haversine_m(lat, lng, plat, plng) < self.s:
                        return False
        return True

    def add(self, lat, lng):
        self.cells.setdefault(self._key(lat, lng), []).append((lat, lng))


def _spread(candidates, k, index, min_spacing):
    """Greedily take up to k candidates (in the given order) that sit at least
    min_spacing metres from every already-accepted point in the shared `index`.

    Records without coordinates are accepted without constraint (graceful degradation —
    a coordinate-less run can't be de-clustered, but must still render). Returns
    (picked, rejected_for_spacing)."""
    picked, rejected = [], 0
    for rec in candidates:
        if len(picked) >= k:
            break
        c = _coords(rec)
        if c is None:
            picked.append(rec)
        elif min_spacing <= 0 or index.far_enough(*c):
            picked.append(rec)
            index.add(*c)
        else:
            rejected += 1
    return picked, rejected


def choose_panos(records, sample, empty_sample, seed, min_spacing=DEFAULT_MIN_SPACING_M):
    """Return [(record, group)] for a spatially de-clustered validation sample.

    Three strata, all held at least `min_spacing` metres apart — *across* strata as well
    as within — so a reviewer never judges the same physical ramps twice and the
    precision/recall estimate isn't inflated by correlated duplicates:
      - 'top':    the densest *distinct* intersections (up to TOP_N_BY_COUNT) — a
                  dense-scene stress test, excluded from unbiased scoring.
      - 'random': a spatially spread sample of panos with detections.
      - 'empty':  a spatially spread sample of zero-detection panos (for recall).

    Deterministic given `seed`. `min_spacing=0` disables spacing (pure random). Records
    without lat/lng are included unconstrained. City-agnostic by design.
    """
    rng = random.Random(seed)
    with_det = [r for r in records if r['detections']]
    without_det = [r for r in records if not r['detections']]
    index = _SpatialIndex(min_spacing)

    # top: densest first, but only one pano per distinct location.
    by_density = sorted(with_det, key=lambda r: len(r['detections']), reverse=True)
    top, _ = _spread(by_density, TOP_N_BY_COUNT, index, min_spacing)
    top_ids = {r['pano']['panorama_id'] for r in top}

    # random: spread across the remaining detection panos.
    rest = [r for r in with_det if r['pano']['panorama_id'] not in top_ids]
    rng.shuffle(rest)
    n_random = max(0, sample - len(top))
    random_sel, rej_r = _spread(rest, n_random, index, min_spacing)

    # empty: spread across the zero-detection panos.
    empties = list(without_det)
    rng.shuffle(empties)
    empty_sel, rej_e = _spread(empties, empty_sample, index, min_spacing)

    # No silent caps: if spacing (not scarcity) kept us short of a target, say so.
    if min_spacing > 0 and rej_r and len(random_sel) < n_random:
        print(f"  spatial sampling: kept {len(random_sel)}/{n_random} detection panos "
              f"at >= {min_spacing} m spacing (area too dense for more).")
    if min_spacing > 0 and rej_e and len(empty_sel) < empty_sample:
        print(f"  spatial sampling: kept {len(empty_sel)}/{empty_sample} empty panos "
              f"at >= {min_spacing} m spacing.")

    return ([(r, 'top') for r in top]
            + [(r, 'random') for r in random_sel]
            + [(r, 'empty') for r in empty_sel])


# --- Bundle I/O + rendering ----------------------------------------------------------

def load_bundle(bundle_dir):
    """Read a benchmark bundle: records, the panos dir, and any existing verdicts.

    Returns (records, panos_dir, verdicts_panos, run_key, run_name, review_notes).
    verdicts_panos is the ``panos`` map from an existing verdicts.json (for
    prefill/revision) or {}; review_notes is its top-level ``review_notes`` block or
    {}. Both are round-tripped through the viewer so a re-review revises the notes
    rather than silently dropping them.
    """
    d = Path(bundle_dir)
    records_path, panos_dir = d / "records.jsonl", d / "panos"
    if not records_path.exists():
        sys.exit(f"Bundle must contain records.jsonl: {records_path}")
    if not panos_dir.is_dir():
        sys.exit(f"Bundle must contain a panos/ directory (native-res images): {panos_dir}")

    with open(records_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    verdicts_panos, run_key, run_name, review_notes = {}, d.name, d.name, {}
    verdicts_path = d / "verdicts.json"
    if verdicts_path.exists():
        vj = json.load(open(verdicts_path, encoding="utf-8"))
        verdicts_panos = vj.get("panos", {})
        run_key = vj.get("run_key", run_key)
        run_name = vj.get("run_name", run_name)
        review_notes = vj.get("review_notes") or {}
    return records, panos_dir, verdicts_panos, run_key, run_name, review_notes


def load_nadir_band(bundle_dir):
    """``{pano_id: band_top_y}`` from an optional ``nadir_band.json`` in the bundle.

    Some rigs burn an opaque overlay into the bottom of the equirect -- Bayonne's
    municipal Panoramax panos carry a white logo band from y ~0.79 (#159). Nothing
    under it is visible, so a reviewer must not mark ramps there, and the viewer
    shades it and asks before accepting a missed-ramp mark inside it. The file is
    written by ``scripts/analysis/bayonne_159.py band``; a bundle without one renders
    exactly as before. A pano with ``band_top_y: null`` has no band.
    """
    path = Path(bundle_dir) / "nadir_band.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        panos = json.load(f).get("panos", {})
    return {pid: e.get("band_top_y") for pid, e in panos.items()
            if e.get("band_top_y") is not None}


def load_nadir_band_labels(bundle_dir):
    """``{pano_id: label}`` for panos whose ``nadir_band.json`` entry names its overlay.

    Bayonne's band is a white logo band, the viewer's default wording. Other rigs blank
    the nadir differently: Lyon's Grand Lyon Ladybug panos are solid black below
    y ~0.81 because the rig has no downward camera (#159, #263). An entry's optional
    ``label`` ("black nadir (no camera)") replaces the default wording on that pano and
    in the banner; a bundle without labels renders exactly as before.
    """
    path = Path(bundle_dir) / "nadir_band.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        panos = json.load(f).get("panos", {})
    return {pid: e["label"] for pid, e in panos.items()
            if e.get("band_top_y") is not None and e.get("label")}


def viewer_url(pano):
    """Link to the pano in its source's own viewer, or '' when there is none.

    Panoramax is federated: a picture lives on one instance, and that instance's
    viewer opens it by id (``#focus=pic&pic=<id>``).
    """
    pid, src = pano['panorama_id'], pano.get('source', '')
    if src == 'mapillary':
        return f"https://www.mapillary.com/app/?pKey={pid}&focus=photo"
    if src == 'panoramax':
        inst = pano.get('panoramax_instance')
        return f"https://{inst}/#focus=pic&pic={pid}" if inst else ''
    return f"https://www.google.com/maps/@?api=1&map_action=pano&pano={pid}"


def _find_pano_image(panos_dir, pid):
    """The on-disk image for a pano id (any extension), or None."""
    for p in sorted(panos_dir.glob(f"{pid}.*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            return p
    return None


def _crop_boxes(record):
    """Per-detection (crop-box, geometry-dict) at model resolution. Geometry is a pure
    function of the normalized detections and the fixed model size (no pixels needed),
    so it's shared by image rendering and the --html-only path.
    """
    pid, sx, sy = record['pano']['panorama_id'], MODEL_WIDTH, MODEL_HEIGHT
    out = []
    for i, det in enumerate(record['detections']):
        px, py = det['x_normalized'] * sx, det['y_normalized'] * sy
        half = CROP_SIZE // 2
        left = int(min(max(px - half, 0), sx - CROP_SIZE))
        top = int(min(max(py - half, 0), sy - CROP_SIZE))
        geom = {'img': f"{pid}_det{i}.jpg", 'conf': round(det['confidence'], 4),
                # detection center: normalized in the pano, and in the crop
                'x': round(det['x_normalized'], 5),
                'y': round(det['y_normalized'], 5),
                'cx': round((px - left) / CROP_SIZE, 4),
                'cy': round((py - top) / CROP_SIZE, 4)}
        out.append(((left, top, left + CROP_SIZE, top + CROP_SIZE), geom))
    return out


def entry_meta(record, group, band_y=None, band_label=None, hide_credit=False):
    """The viewer entry (pano metadata + crop geometry) for one record, without any I/O.

    ``band_y`` is the top of a burned-in nadir overlay (see :func:`load_nadir_band`),
    or None; ``band_label`` names it when it is not a logo band
    (see :func:`load_nadir_band_labels`). ``hide_credit`` blinds the reviewer to the
    producer: no credit line and no link to the pano's page (which names it). For an
    audit whose verdict is read per producer (Lyon, #159); off by default. ``credit`` names the imagery producer and licence where the record
    carries them, so a reviewer sees whose pixels they are judging.
    """
    pano = record['pano']
    entry = {
        'pid': pano['panorama_id'],
        'source': pano.get('source', ''),
        'url': '' if hide_credit else viewer_url(pano),
        'date': str(pano.get('capture_date', '')),
        'group': group,
        'full': f"{pano['panorama_id']}_full.jpg",
        'crops': [g for _, g in _crop_boxes(record)],
    }
    if band_y is not None:
        entry['band'] = round(float(band_y), 4)
        if band_label:
            entry['band_label'] = str(band_label)
    credit = ' / '.join(str(pano[k]) for k in ('copyright', 'license') if pano.get(k))
    if credit and not hide_credit:
        entry['credit'] = credit
    return entry


def render_pano(record, group, images_dir, panos_dir, band_y=None, band_label=None,
                hide_credit=False):
    """Downscale one native pano to model resolution, save the clean full image and
    per-detection crops, and return the viewer entry (see :func:`entry_meta`).

    Images are saved clean (no burned-in markers) so the viewer can recolor detections
    live as verdicts change. Crops and the full image are taken at MODEL_WIDTH x
    MODEL_HEIGHT — the model's input size, never the native resolution (#26 #1).
    """
    pid = record['pano']['panorama_id']
    src = _find_pano_image(panos_dir, pid)
    if src is None:
        raise FileNotFoundError(f"no image in {panos_dir} for {pid}")

    # Downscale native -> model resolution once; all geometry is relative to that.
    img = Image.open(src).convert('RGB')
    if img.size != (MODEL_WIDTH, MODEL_HEIGHT):
        img = img.resize((MODEL_WIDTH, MODEL_HEIGHT), Image.BILINEAR)

    for box, geom in _crop_boxes(record):
        img.crop(box).save(images_dir / geom['img'], quality=85)
    img.save(images_dir / f"{pid}_full.jpg", quality=82)
    return entry_meta(record, group, band_y, band_label, hide_credit)


def initial_verdicts(verdicts_panos):
    """Convert a bundle verdicts.json ``panos`` map to the viewer's localStorage schema,
    so an existing bundle prefills for revision (e.g. to add the duplicate marks #26 #5
    calls out on Richmond). Bundle uses ``no_missed``; the viewer uses ``noMissed`` +
    ``seen``. dets values (incl. ``"duplicate"``) carry over unchanged, as does any
    per-pano ``note`` (free text, never scored).
    """
    out = {}
    for pid, e in verdicts_panos.items():
        out[pid] = {'dets': e.get('dets', []), 'missed': e.get('missed', []),
                    'noMissed': bool(e.get('no_missed', False)), 'seen': True,
                    'note': e.get('note', '')}
    return out


HTML_TEMPLATE = r"""<!doctype html>
<meta charset="utf-8">
<title>RampNet ground-truth labeler</title>
<style>
  :root{--ok:#1a9c3e;--bad:#d23;--dup:#8338ec;--unsure:#ff9f1c;--missed:#e534eb;--todo:#ffd400}
  body{font-family:sans-serif;margin:16px auto;max-width:1650px;background:#fafafa;color:#222}
  a{color:#06c}
  .bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
  .bar button,.bar select{font-size:15px;padding:6px 13px;cursor:pointer}
  .meta{color:#666;font-size:13px}
  .badge{font-size:12px;padding:2px 8px;border-radius:10px;background:#eee;color:#555}
  #intro{background:#fff6e6;border:1px solid var(--unsure);border-radius:8px;padding:10px 14px;
         margin:0 0 12px;font-size:14px;line-height:1.45}
  #intro b{color:#a35a00}
  #legend{display:flex;gap:16px;flex-wrap:wrap;align-items:center;background:#fff;border:1px solid #e2e2e2;
          border-radius:8px;padding:7px 12px;margin:0 0 12px;font-size:13px;position:sticky;top:0;z-index:5}
  #legend .k{display:inline-flex;align-items:center;gap:6px}
  #legend .sw{width:16px;height:16px;border-radius:50%;border:4px solid #000;box-sizing:border-box}
  /* Swatch modifiers are namespaced (k-*) so they never collide with the functional
     overlay/crop classes (e.g. a bare `.missed` would drag the swatch out of flow), and
     scoped under #legend so their colour out-specifies the `#legend .sw` base. */
  #legend .sw.k-todo{border-color:var(--todo)}
  #legend .sw.k-ok{border-color:var(--ok)}
  #legend .sw.k-bad{border-color:var(--bad)}
  #legend .sw.k-dup{border-color:var(--dup)}
  #legend .sw.k-unsure{border-color:var(--unsure)}
  #legend .sw.k-missed{border-color:var(--missed);border-style:dashed}
  #rev{font-weight:bold;padding:3px 10px;border-radius:12px}
  #rev.done{background:var(--ok);color:#fff}
  #rev.todo{background:#fde2e2;color:var(--bad);border:1px solid var(--bad)}
  #panoview{position:relative;width:100%;aspect-ratio:2/1;overflow:hidden;background:#111;
            border-radius:6px;cursor:crosshair;touch-action:none}
  #zoompill{position:absolute;top:8px;right:8px;background:rgba(0,0,0,.72);color:#fff;
            font:600 12px/1 sans-serif;padding:4px 9px;border-radius:12px;pointer-events:none;
            z-index:6;display:none}
  /* Transient label that names the verdict right after a click, so the state change
     is legible without hunting for the crop's caption. */
  #vflash{position:fixed;transform:translate(-50%,-100%);background:#000;color:#fff;
          font:bold 13px/1 sans-serif;padding:4px 10px;border-radius:12px;white-space:nowrap;
          pointer-events:none;opacity:0;z-index:50;box-shadow:0 1px 6px rgba(0,0,0,.5)}
  #vflash.show{animation:vflash 1.1s ease forwards}
  @keyframes vflash{0%{opacity:0}12%{opacity:1}70%{opacity:1}100%{opacity:0}}
  #panolayer{position:absolute;inset:0;transform-origin:0 0;will-change:transform}
  #panolayer img{width:100%;height:100%;display:block;user-select:none;-webkit-user-drag:none}
  /* A burned-in nadir overlay (nadir_band.json): hatched so it reads as "not imagery",
     never opaque, so the reviewer still sees exactly what the model saw. */
  .band{position:absolute;left:0;right:0;bottom:0;pointer-events:none;
        border-top:2px dashed #0af;
        background:repeating-linear-gradient(135deg,rgba(0,140,255,.16) 0 10px,transparent 10px 20px)}
  .band span{position:absolute;top:4px;left:50%;transform:translateX(-50%) scale(var(--iz,1));
        transform-origin:top center;background:rgba(0,90,170,.85);color:#fff;
        font:600 12px/1.3 sans-serif;padding:2px 8px;border-radius:10px;white-space:nowrap}
  #bandnote{background:#e8f4ff;border:1px solid #0af;border-radius:8px;padding:8px 14px;
        margin:0 0 12px;font-size:14px;line-height:1.45;display:none}
  .det{position:absolute;width:34px;height:34px;transform:translate(-50%,-50%) scale(var(--iz,1));
       border-radius:50%;border:4px solid var(--todo);
       box-shadow:0 0 0 3px rgba(255,255,255,.85),0 0 6px #000;cursor:pointer}
  .det.ok{border-color:var(--ok)}
  .det.bad{border-color:var(--bad)}
  .det.dup{border-color:var(--dup)}
  .det.unsure{border-color:var(--unsure)}
  .det .num{position:absolute;top:-21px;left:50%;transform:translateX(-50%);
            font:bold 13px/1 sans-serif;color:#fff;text-shadow:0 0 3px #000,0 0 3px #000}
  .missed{position:absolute;width:36px;height:36px;transform:translate(-50%,-50%) scale(var(--iz,1));
          border:4px dashed var(--missed);border-radius:50%;box-shadow:0 0 4px #000;
          cursor:pointer;background:rgba(229,52,235,.12)}
  .missed.unsure{border-color:var(--unsure);background:rgba(255,159,28,.14)}
  #zoombar{display:flex;gap:6px;align-items:center;margin:6px 0 0}
  #zoombar button{font-size:14px;padding:3px 10px;cursor:pointer}
  #fnbar{margin:10px 0 0;padding:10px 14px;border-radius:8px;display:flex;gap:12px;
         align-items:center;flex-wrap:wrap;border:2px solid}
  #fnbar.pending{background:#fde8e8;border-color:var(--bad)}
  #fnbar.done{background:#e9f7ee;border-color:var(--ok)}
  #fnbar button{font-size:15px;padding:6px 14px;cursor:pointer}
  #nomiss.active{background:var(--ok);border:1px solid var(--ok);color:#fff}
  h3.section{margin:16px 0 6px;font-size:15px}
  .crops{display:flex;flex-wrap:wrap;gap:10px;line-height:0}
  .crops figure{margin:0;text-align:center;font-size:13px;line-height:1.3;cursor:pointer}
  .cropwrap{position:relative;display:inline-block;line-height:0;border:5px solid #bbb;border-radius:4px}
  .crops img{width:256px;height:256px;border-radius:2px;display:block}
  .crops .ok .cropwrap{border-color:var(--ok)}
  .crops .bad .cropwrap{border-color:var(--bad)}
  .crops .dup .cropwrap{border-color:var(--dup)}
  .crops .unsure .cropwrap{border-color:var(--unsure)}
  .cropring{position:absolute;width:15.6%;height:15.6%;transform:translate(-50%,-50%);
            border:3px solid var(--todo);border-radius:50%;
            box-shadow:0 0 0 2px rgba(255,255,255,.85);pointer-events:none}
  .ok .cropring{border-color:var(--ok)}.bad .cropring{border-color:var(--bad)}
  .dup .cropring{border-color:var(--dup)}.unsure .cropring{border-color:var(--unsure)}
  .crops .verdict{font-weight:bold}
  .ok .verdict{color:var(--ok)}.bad .verdict{color:var(--bad)}
  .dup .verdict{color:var(--dup)}.unsure .verdict{color:var(--unsure)}
  #missedpanel figure{border:4px solid var(--missed);border-radius:4px;padding:0;background:#fff}
  #missedpanel figure.unsure{border-color:var(--unsure)}
  #missedpanel canvas{width:180px;height:180px;display:block;border-radius:2px}
  #missedpanel figcaption{font-size:12px;padding:3px}
  #missedpanel .mbtn{font-size:12px;padding:2px 6px;margin:0 2px 3px;cursor:pointer}
  #missedempty{color:#888;font-size:13px}
  #help{font-size:13px;color:#666;margin-top:16px;line-height:1.5}
  kbd{background:#eee;border:1px solid #ccc;border-radius:3px;padding:0 4px;font-size:12px}
  /* Reviewer notes: caveats about the review itself (split-level) and about one pano.
     Never scored — they travel in verdicts.json so a future reader gets the context. */
  #notes{background:#eef4ff;border:1px solid #9db8e8;border-radius:8px;padding:9px 14px;
         margin:0 0 12px;font-size:13px}
  #notes summary{cursor:pointer;font-weight:bold;color:#24457f}
  #notes .hint{color:#5a6b85;font-size:12px;margin:6px 0 2px;line-height:1.45}
  #notes > label{display:block;margin-top:10px;font-weight:600;color:#334c72}
  #notes .row{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin:8px 0 0}
  #notes .row label{display:inline;font-weight:normal;color:#456}
  #notes input,#notes textarea,#notes select{font:13px/1.45 sans-serif;padding:5px 7px;
         border:1px solid #b8c6de;border-radius:5px;background:#fff;color:#222}
  #notes textarea,#notes input.wide{width:100%;box-sizing:border-box;display:block;
         margin-top:3px;font-weight:normal}
  #notes textarea{resize:vertical}
  #noterow{display:flex;gap:8px;align-items:center;margin:8px 0 0;font-size:13px}
  #noterow input{flex:1;font:13px/1.45 sans-serif;padding:5px 8px;border:1px solid #ccc;
         border-radius:5px}
  #noterow label{color:#555;white-space:nowrap}
  #notedot{color:var(--ok);font-size:12px;visibility:hidden}
</style>

<div id="intro">
  <b>This is a two-sided check.</b> For every pano you must do <b>both</b>:
  (1) judge each model detection — correct, false positive, duplicate (a 2nd hit on one
  ramp), or unsure; and (2) <b>scan the whole panorama</b> for curb ramps the model
  <b>missed</b>, then mark them or confirm there are none. Reviewers consistently
  under-count misses, so a pano is not <b>done</b> until every detection is judged
  <b>and</b> the missed-ramp pass is confirmed. Use pan/zoom to inspect at the model's
  full resolution.
</div>

<div id="bandnote"><b>Nadir logo band.</b> <span id="bandcount"></span> panos in this split
  carry an opaque logo band burned into the bottom of the image (hatched and outlined in blue on
  the pano). Nothing under it is visible, so <b>do not mark ramps inside it</b>; judge only the
  imagery above the dashed line. The viewer asks before accepting a missed-ramp mark inside
  the band.</div>

<details id="notes">
  <summary>Review notes for this split &mdash; <span id="notesbadge"></span></summary>
  <p class="hint">Caveats about <b>the review itself</b>: a city whose infrastructure doesn't fit
    the rubric, imagery you couldn't resolve, calls you made that another reviewer would make
    differently. These export as <code>review_notes</code> in <code>verdicts.json</code>, and
    <code>score_validation.py</code> prints them <b>above the numbers</b> &mdash; so whoever quotes
    this split's precision reads your warning first. Scoring itself ignores them entirely.</p>
  <div class="row">
    <label>Reviewer <input type="text" id="n_reviewer" size="10" placeholder="e.g. jonf"></label>
    <label>Date <input type="text" id="n_date" size="10" placeholder="YYYY-MM-DD"></label>
    <label>Your confidence in this pass
      <select id="n_conf">
        <option value="">&mdash;</option>
        <option value="high">high</option>
        <option value="medium">medium</option>
        <option value="low">low</option>
        <option value="unrecorded">unrecorded</option>
      </select></label>
  </div>
  <label>Summary &mdash; what a future reader must know before quoting these numbers
    <textarea id="n_summary" rows="4"></textarea></label>
  <label>Caveats &mdash; one per line
    <textarea id="n_caveats" rows="5"></textarea></label>
  <label>Pointer to the full write-up (optional)
    <input type="text" class="wide" id="n_see" placeholder="benchmark/README.md#..."></label>
</details>

<div id="legend">
  <span class="meta">Legend:</span>
  <span class="k"><span class="sw k-todo"></span>unjudged</span>
  <span class="k"><span class="sw k-ok"></span>correct</span>
  <span class="k"><span class="sw k-bad"></span>false positive</span>
  <span class="k"><span class="sw k-dup"></span>duplicate</span>
  <span class="k"><span class="sw k-unsure"></span>unsure</span>
  <span class="k"><span class="sw k-missed"></span>reviewer-marked missed</span>
</div>

<div class="bar">
  <button id="prev">&#8592; Prev</button>
  <button id="next">Next &#8594;</button>
  <button id="nexttodo">Next unreviewed &#8608;</button>
  <select id="filter">
    <option value="all">All panos</option>
    <option value="det">With detections</option>
    <option value="empty">Zero detections</option>
    <option value="todo">Unreviewed</option>
    <option value="unsure">Has unsure marks</option>
  </select>
  <span id="pos" class="meta"></span>
  <span id="progress" class="meta"></span>
  <span style="flex:1"></span>
  <button id="export">Export verdicts</button>
</div>

<h2 id="title" style="margin:6px 0;font-size:17px"></h2>
<div id="panoview"><div id="panolayer"><img id="panoimg" alt=""></div><div id="zoompill"></div></div>
<div id="zoombar">
  <button id="zoomout">&#8722;</button><button id="zoomin">+</button>
  <button id="zoomreset">Reset</button>
  <span class="meta">scroll to zoom, drag to pan, click empty pano to mark a missed ramp
    &mdash; this pano <b>is</b> the model's input (4096&times;2048); the pill shows how much of that
    resolution you're seeing. Zoom reaches model 1:1 but never beyond &mdash; magnifying shows the
    same pixels bigger, never more than the model saw.</span>
</div>

<div id="fnbar">
  <button id="nomiss">No missed ramps (m)</button>
  <span id="fnstate" class="meta"></span>
</div>
<div id="noterow">
  <label for="panonote">Note on this pano (optional):</label>
  <input type="text" id="panonote"
         placeholder="a judgment call worth explaining, e.g. one sweeping corner ramp counted as two (one per direction of travel)">
  <span id="notedot">saved</span>
</div>

<h3 class="section">Detection crops <span class="meta">&mdash; click or press 1&ndash;9 to cycle a verdict</span></h3>
<div class="crops" id="crops"></div>

<h3 class="section">Reviewer-marked missed ramps</h3>
<div class="crops" id="missedpanel"></div>
<div id="missedempty">None marked yet. Scan the pano above and click any curb ramp the model missed.</div>

<p id="help">
  <kbd>&#8592;</kbd>/<kbd>&#8594;</kbd> pano &nbsp;&middot;&nbsp;
  <kbd>1</kbd>&#8211;<kbd>9</kbd> cycle a crop's verdict
  (unjudged &#8594; <span style="color:var(--ok)">correct</span> &#8594;
  <span style="color:var(--bad)">false positive</span> &#8594;
  <span style="color:var(--dup)">duplicate</span> &#8594;
  <span style="color:var(--unsure)">unsure</span>) &nbsp;&middot;&nbsp;
  click the pano to mark a <span style="color:var(--missed)">missed</span> ramp (click the marker to
  make it <span style="color:var(--unsure)">unsure</span>, again to remove), or press <kbd>m</kbd> if
  there are none &nbsp;&middot;&nbsp; <b>duplicate</b> = a redundant hit on a ramp already counted
  (scored as a false positive by default) &nbsp;&middot;&nbsp; <b>unsure</b> abstains (dropped from
  precision &amp; recall) &nbsp;&middot;&nbsp; write down anything that fought the rubric &mdash;
  per pano in the note box, per split in <b>Review notes</b> at the top &nbsp;&middot;&nbsp;
  verdicts autosave locally; Export downloads
  <span id="vname"></span> &mdash; save it back over <code>benchmark/&lt;city&gt;/verdicts.json</code>, then
  <code>python scripts/score_validation.py benchmark/&lt;city&gt;</code>
</p>

<script>
const ENTRIES = __ENTRIES__;
const MODEL_W = __MODEL_W__;   // the served pano is exactly this wide (the model's input res)
const RUN_KEY = __RUN_KEY__;
const RUN_NAME = __RUN_NAME__;
const SOURCE = __SOURCE__;
const INITIAL = __INITIAL__;   // prefill from the bundle's verdicts.json (schema below)
const INITIAL_NOTES = __INITIAL_NOTES__;   // its review_notes block, for revision
const STORE = 'verdicts:' + RUN_KEY;
const NSTORE = 'reviewnotes:' + RUN_KEY;

let verdicts = JSON.parse(localStorage.getItem(STORE) || '{}');
// verdicts[pid] = {dets: [null|true|false|'unsure'|'duplicate', ...],
//                  missed: [{x, y, unsure?: bool}, ...],
//                  noMissed: bool (reviewer confirmed no missed ramps), seen: bool,
//                  note: string (free text about this pano, never scored)}
// 'unsure' (crop) and unsure:true (missed) mean "can't tell" — the scorer abstains on
// them. 'duplicate' is a redundant hit on a ramp already counted (scored as an FP by
// default). Kept in sync with rampnet.validation.collect().
// Prefill from the bundle without clobbering any local progress already in this browser.
for (const pid in INITIAL) if (!(pid in verdicts)) verdicts[pid] = INITIAL[pid];

function save() { localStorage.setItem(STORE, JSON.stringify(verdicts)); }
function v(pid, n) {
  if (!verdicts[pid]) verdicts[pid] = {dets: Array(n).fill(null), missed: [], noMissed: false,
                                       seen: false, note: ''};
  const s = verdicts[pid];
  // A re-render with a different detection count (new model/threshold) invalidates the
  // stored crop verdicts; reset them (missed marks + no-missed are pano-level, kept).
  if (s.dets.length !== n) s.dets = Array(n).fill(null);
  return s;
}

// --- Split-level review notes ---------------------------------------------------------
// Free-text caveats about the review itself, exported as verdicts.json's `review_notes`
// and printed above the numbers by score_validation.py. Scoring never reads them; they
// exist so a split whose rubric didn't quite fit (a non-US city, unresolvable imagery)
// carries its own warning label instead of relying on someone's memory.
let reviewNotes = Object.assign({}, INITIAL_NOTES, JSON.parse(localStorage.getItem(NSTORE) || '{}'));
const NFIELDS = {reviewer: 'n_reviewer', reviewed_at: 'n_date', confidence: 'n_conf',
                 summary: 'n_summary', see: 'n_see'};

function notesBadge() {
  const n = (reviewNotes.caveats || []).length;
  const bits = [];
  if (reviewNotes.summary) bits.push('summary written');
  if (n) bits.push(n + ' caveat' + (n > 1 ? 's' : ''));
  if (reviewNotes.confidence) bits.push('confidence: ' + reviewNotes.confidence);
  document.getElementById('notesbadge').textContent =
    bits.length ? bits.join(' · ') : 'none yet — open this if anything about this city fought the rubric';
}
function saveNotes() {
  for (const k in NFIELDS) reviewNotes[k] = document.getElementById(NFIELDS[k]).value.trim();
  reviewNotes.caveats = document.getElementById('n_caveats').value
    .split('\n').map(s => s.trim()).filter(Boolean);
  localStorage.setItem(NSTORE, JSON.stringify(reviewNotes));
  notesBadge();
}
// A <select> silently drops a value it has no <option> for (.value reads back ''), and the
// export then deletes the key. So a confidence written outside this vocabulary gets its own
// option rather than vanishing on the next export (#127 review).
(function keepUnknownConfidence() {
  const sel = document.getElementById('n_conf'), v = reviewNotes.confidence;
  if (v && ![...sel.options].some(o => o.value === v)) sel.add(new Option(v, v));
})();
for (const k in NFIELDS) document.getElementById(NFIELDS[k]).value = reviewNotes[k] || '';
document.getElementById('n_caveats').value = (reviewNotes.caveats || []).join('\n');
document.querySelectorAll('#notes input, #notes textarea, #notes select')
  .forEach(el => el.addEventListener('input', saveNotes));
notesBadge();

let filterMode = 'all', view = ENTRIES.slice(), idx = 0;
(function bandNote() {
  const n = ENTRIES.filter(e => e.band != null).length;
  if (!n) return;
  document.getElementById('bandcount').textContent = n + ' of ' + ENTRIES.length;
  document.getElementById('bandnote').style.display = 'block';
  // Bundles whose nadir_band.json names its overlays (not a logo band) say what they are.
  const kinds = {};
  ENTRIES.forEach(e => { if (e.band != null && e.band_label)
    kinds[e.band_label] = (kinds[e.band_label] || 0) + 1; });
  if (Object.keys(kinds).length) {
    document.getElementById('bandnote').innerHTML = '<b>Nadir overlay.</b> ' + n + ' of ' +
      ENTRIES.length + ' panos in this bundle have an opaque region at the bottom of the ' +
      'image (hatched and outlined in blue on the pano): ' +
      Object.entries(kinds).map(([k, c]) => esc(k) + ' (' + c + ')').join(', ') +
      '. Nothing under it is visible, so <b>do not mark ramps inside it</b>; judge only ' +
      'the imagery above the dashed line. The viewer asks before accepting a missed-ramp ' +
      'mark inside it.';
  }
})();

// vcls/fnChecked/reviewed define what "reviewed" means; rampnet.validation.collect()
// applies the same gate to the exported verdicts — keep the two in sync.
function vcls(d) { return d === true ? 'ok' : d === false ? 'bad'
                       : d === 'duplicate' ? 'dup' : d === 'unsure' ? 'unsure' : ''; }
function vlabel(d) { return d === true ? 'correct' : d === false ? 'FALSE POSITIVE'
                       : d === 'duplicate' ? 'duplicate' : d === 'unsure' ? 'unsure' : 'unjudged'; }
function fnChecked(s) { return s.missed.length > 0 || !!s.noMissed; }
function reviewed(e) {
  const s = verdicts[e.pid];
  if (!s || !s.seen || !fnChecked(s)) return false;
  if (s.dets.length !== e.crops.length) return false; // stale entry, see v()
  return s.dets.every(d => d !== null);
}

// Panos holding any 'unsure' crop verdict or unsure missed mark: the re-rate list after a
// class ruling (e.g. rolled curbs, RUBRICS.md section 1).
function hasUnsure(e) {
  const s = verdicts[e.pid];
  return !!s && (s.dets.includes('unsure') || s.missed.some(m => m.unsure));
}

function applyFilter() {
  const cur = view[idx] && view[idx].pid;
  view = ENTRIES.filter(e =>
    filterMode === 'det' ? e.crops.length > 0 :
    filterMode === 'empty' ? e.crops.length === 0 :
    filterMode === 'todo' ? !reviewed(e) :
    filterMode === 'unsure' ? hasUnsure(e) : true);
  if (!view.length) { idx = 0; render(); return; }
  const keep = view.findIndex(e => e.pid === cur);
  idx = keep >= 0 ? keep : 0;
  render();
}

// --- Pan/zoom (capped at model resolution: the served image is already 4096-wide, so
// zooming never reveals more than the model saw; issue #26 #1). -----------------------
const view_el = document.getElementById('panoview');
const layer = document.getElementById('panolayer');
const panoImg = document.getElementById('panoimg');
let zoom = 1, panX = 0, panY = 0;
const MAXZOOM = 8;

function vp() { const r = view_el.getBoundingClientRect(); return {w: r.width, h: r.height}; }
function clampPan() {
  const {w, h} = vp();
  panX = Math.min(0, Math.max(w - w * zoom, panX));
  panY = Math.min(0, Math.max(h - h * zoom, panY));
}
function applyTransform() {
  clampPan();
  layer.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + zoom + ')';
  // Counter-scale overlays so markers stay a constant, clickable size at any zoom.
  document.querySelectorAll('.det, .missed, .band span').forEach(m => m.style.setProperty('--iz', 1 / zoom));
  updatePill();
}

// The pill answers "am I seeing what the model saw?" — NOT a zoom factor. The served
// pano is exactly the model's input width (MODEL_W), so `frac` is the share of the
// model's horizontal resolution actually resolved on screen right now (device pixels
// included). It tops out at 1:1: you can reach model parity but never exceed it — past
// that you're only magnifying the same model pixels, seeing them bigger, not seeing more.
function updatePill() {
  const zp = document.getElementById('zoompill');
  const dpr = window.devicePixelRatio || 1;
  const frac = vp().w * zoom * dpr / MODEL_W;
  zp.style.display = 'block';
  zp.textContent = frac < 0.995 ? Math.round(frac * 100) + '% of model res'
    : 'model res 1:1' + (frac > 1.05 ? ' · ' + frac.toFixed(1) + '× magnified' : '');
}
window.addEventListener('resize', () => { if (view.length) applyTransform(); });
function resetZoom() { zoom = 1; panX = 0; panY = 0; applyTransform(); }
function zoomAt(cx, cy, factor) {
  const oldZoom = zoom;
  zoom = Math.min(MAXZOOM, Math.max(1, zoom * factor));
  panX = cx - (cx - panX) * (zoom / oldZoom);
  panY = cy - (cy - panY) * (zoom / oldZoom);
  applyTransform();
}
view_el.addEventListener('wheel', ev => {
  ev.preventDefault();
  const r = view_el.getBoundingClientRect();
  zoomAt(ev.clientX - r.left, ev.clientY - r.top, ev.deltaY < 0 ? 1.2 : 1 / 1.2);
}, {passive: false});
document.getElementById('zoomin').onclick = () => { const {w, h} = vp(); zoomAt(w / 2, h / 2, 1.4); };
document.getElementById('zoomout').onclick = () => { const {w, h} = vp(); zoomAt(w / 2, h / 2, 1 / 1.4); };
document.getElementById('zoomreset').onclick = resetZoom;

// Drag to pan; a press that barely moves is a click-to-mark instead.
let down = null;
view_el.addEventListener('pointerdown', ev => {
  if (ev.target.closest('.det, .missed')) return;   // let marker handlers run
  down = {x: ev.clientX, y: ev.clientY, panX, panY, moved: false};
  view_el.setPointerCapture(ev.pointerId);
});
view_el.addEventListener('pointermove', ev => {
  if (!down) return;
  const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
  if (Math.abs(dx) > 4 || Math.abs(dy) > 4) down.moved = true;
  if (down.moved) { panX = down.panX + dx; panY = down.panY + dy; applyTransform(); }
});
view_el.addEventListener('pointerup', ev => {
  if (!down) return;
  const wasDrag = down.moved;
  down = null;
  if (wasDrag || !view.length) return;
  // Click on empty pano -> mark a missed ramp. Map screen px back through the transform.
  const r = view_el.getBoundingClientRect();
  const nx = ((ev.clientX - r.left) - panX) / (r.width * zoom);
  const ny = ((ev.clientY - r.top) - panY) / (r.height * zoom);
  if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
  const e = view[idx], s = v(e.pid, e.crops.length);
  if (e.band != null && ny >= e.band &&
      !confirm('This point is ' + (e.band_label ? 'inside the ' + e.band_label
                                                 : 'inside the nadir logo band') +
               ', where nothing is visible. ' +
               'Mark a missed ramp here anyway?')) return;
  s.missed.push({x: nx, y: ny});
  s.noMissed = false;
  save(); render();
});

// --- Rendering -----------------------------------------------------------------------
function esc(v) {
  return String(v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;',
                                              '"': '&quot;', "'": '&#39;'})[c]);
}
function render() {
  const done = ENTRIES.filter(reviewed).length;
  document.getElementById('progress').textContent = done + '/' + ENTRIES.length + ' fully reviewed';
  document.querySelectorAll('.missed, .det, .band').forEach(m => m.remove());
  if (!view.length) {
    document.getElementById('title').textContent = 'No panos match this filter';
    panoImg.removeAttribute('src');
    document.getElementById('crops').innerHTML = '';
    document.getElementById('fnbar').style.display = 'none';
    document.getElementById('noterow').style.display = 'none';
    document.getElementById('pos').textContent = '';
    renderMissed();
    return;
  }
  document.getElementById('fnbar').style.display = '';
  document.getElementById('noterow').style.display = '';
  const e = view[idx];
  const s = v(e.pid, e.crops.length);
  s.seen = true; save();
  resetZoom();

  // Don't clobber the note field mid-keystroke (render() also fires on verdict clicks).
  const noteEl = document.getElementById('panonote');
  if (document.activeElement !== noteEl) noteEl.value = s.note || '';

  document.getElementById('pos').textContent = (idx + 1) + ' / ' + view.length;
  // Galleries rendered before `url` existed fall back to the old two-source rule.
  const viewerUrl = e.url !== undefined ? e.url : (e.source === 'mapillary'
    ? 'https://www.mapillary.com/app/?pKey=' + e.pid + '&focus=photo'
    : 'https://www.google.com/maps/@?api=1&map_action=pano&pano=' + e.pid);
  const isDone = reviewed(e);
  // Ids, dates and credits come from third-party records (producer names, usernames):
  // escape them before they reach innerHTML (PR #234 review, M5).
  document.getElementById('title').innerHTML =
    (viewerUrl ? '<a href="' + esc(viewerUrl) + '" target="_blank" rel="noopener">' +
                 esc(e.pid) + '</a> '
               : esc(e.pid) + ' ') +
    '<span class="meta">captured ' + esc(e.date) + ' &mdash; ' + e.crops.length + ' detection(s)' +
    (e.credit ? ' &mdash; imagery ' + esc(e.credit) : '') + '</span> ' +
    '<span class="badge">' + esc(e.group) + '</span> ' +
    '<span id="rev" class="' + (isDone ? 'done' : 'todo') + '">' +
      (isDone ? '✓ REVIEWED' : '● NEEDS REVIEW') + '</span>';
  panoImg.src = 'images/' + e.full;

  if (e.band != null) {
    const b = document.createElement('div');
    b.className = 'band';
    b.style.top = (e.band * 100) + '%';
    b.innerHTML = '<span>' + esc(e.band_label || 'nadir logo band') +
                  ': nothing visible below this line</span>';
    layer.appendChild(b);
  }

  // Detection circles overlaid on the clean pano image.
  e.crops.forEach((c, i) => {
    const d = document.createElement('div');
    d.className = ('det ' + vcls(s.dets[i])).trim();
    d.style.left = (c.x * 100) + '%';
    d.style.top = (c.y * 100) + '%';
    d.innerHTML = '<span class="num">' + (i + 1) + '</span>';
    d.title = 'detection ' + (i + 1) + ' — click to cycle verdict';
    d.onclick = ev => { ev.stopPropagation(); cycle(i, 'pano'); };
    layer.appendChild(d);
  });
  s.missed.forEach((m, i) => {
    const d = document.createElement('div');
    d.className = 'missed' + (m.unsure ? ' unsure' : '');
    d.style.left = (m.x * 100) + '%';
    d.style.top = (m.y * 100) + '%';
    d.title = m.unsure ? 'unsure missed ramp — click to remove'
                       : 'missed ramp — click to mark unsure, again to remove';
    d.onclick = ev => { ev.stopPropagation();
      if (!m.unsure) m.unsure = true; else s.missed.splice(i, 1);
      save(); render();
    };
    layer.appendChild(d);
  });
  applyTransform();

  // Missed-ramp confirmation bar — structural: it stays "pending" (red) until the
  // reviewer marks a miss or affirms none, so the FN pass can't be silently skipped.
  const affirmed = !!s.noMissed && !s.missed.length;
  const nSure = s.missed.filter(m => !m.unsure).length;
  const nUnsure = s.missed.filter(m => m.unsure).length;
  const fnbar = document.getElementById('fnbar');
  const nm = document.getElementById('nomiss');
  const fnDone = fnChecked(s);
  fnbar.className = fnDone ? 'done' : 'pending';
  nm.disabled = s.missed.length > 0;
  nm.classList.toggle('active', affirmed);
  nm.textContent = affirmed ? '✓ No missed ramps' : 'No missed ramps (m)';
  document.getElementById('fnstate').textContent =
    s.missed.length ? (nSure + ' missed ramp(s) marked' + (nUnsure ? ', ' + nUnsure + ' unsure' : '')) :
    affirmed ? 'missed-ramp check confirmed' :
    'REQUIRED: scan the whole panorama for ramps the model missed, then mark them or confirm none';

  // Detection crops with verdict state.
  const crops = document.getElementById('crops');
  crops.innerHTML = '';
  e.crops.forEach((c, i) => {
    const fig = document.createElement('figure');
    fig.className = vcls(s.dets[i]);
    fig.innerHTML = '<span class="cropwrap"><img src="images/' + c.img + '" loading="lazy">' +
      '<span class="cropring" style="left:' + (c.cx * 100) + '%;top:' + (c.cy * 100) + '%"></span></span>' +
      '<figcaption>[' + (i + 1) + '] conf ' + c.conf.toFixed(2) +
      ' &mdash; <span class="verdict">' + vlabel(s.dets[i]) + '</span></figcaption>';
    fig.onclick = () => cycle(i, 'crop');
    crops.appendChild(fig);
  });
  renderMissed();
}

// Missed-ramp panel: crop each marked location client-side from the full (model-res)
// pano so added false-negatives are reviewable/removable at a glance (issue #26 #2).
function renderMissed() {
  const panel = document.getElementById('missedpanel');
  const empty = document.getElementById('missedempty');
  panel.innerHTML = '';
  const e = view[idx];
  const s = e && verdicts[e.pid];
  const marks = (s && s.missed) || [];
  empty.style.display = (view.length && !marks.length) ? '' : 'none';
  if (!marks.length) return;
  const NW = panoImg.naturalWidth, NH = panoImg.naturalHeight;
  marks.forEach((m, i) => {
    const fig = document.createElement('figure');
    if (m.unsure) fig.className = 'unsure';
    const cv = document.createElement('canvas');
    cv.width = 180; cv.height = 180;
    if (NW && panoImg.complete) {
      const C = Math.min(512, NW, NH);
      let sx = Math.round(m.x * NW - C / 2), sy = Math.round(m.y * NH - C / 2);
      sx = Math.max(0, Math.min(sx, NW - C)); sy = Math.max(0, Math.min(sy, NH - C));
      try { cv.getContext('2d').drawImage(panoImg, sx, sy, C, C, 0, 0, 180, 180); } catch (err) {}
    }
    fig.appendChild(cv);
    const cap = document.createElement('figcaption');
    cap.innerHTML = 'missed' + (m.unsure ? ' <b style="color:var(--unsure)">(unsure)</b>' : '') + '<br>';
    const bU = document.createElement('button');
    bU.className = 'mbtn'; bU.textContent = m.unsure ? 'mark sure' : 'mark unsure';
    bU.onclick = () => { m.unsure = !m.unsure; save(); render(); };
    const bX = document.createElement('button');
    bX.className = 'mbtn'; bX.textContent = 'remove';
    bX.onclick = () => { s.missed.splice(i, 1); save(); render(); };
    cap.appendChild(bU); cap.appendChild(bX);
    fig.appendChild(cap);
    panel.appendChild(fig);
  });
}
// The full image may still be decoding when render() runs; fill the crops once it loads.
panoImg.addEventListener('load', renderMissed);

// Transient "correct / false positive / ..." label next to whatever the reviewer just
// clicked, so the new state registers immediately (issue #26 feedback).
const VCOLOR = {ok: 'var(--ok)', bad: 'var(--bad)', dup: 'var(--dup)', unsure: 'var(--unsure)'};
let flashEl = null;
function flashVerdict(anchor, d) {
  if (!anchor) return;
  if (!flashEl) { flashEl = document.createElement('div'); flashEl.id = 'vflash'; document.body.appendChild(flashEl); }
  const r = anchor.getBoundingClientRect();
  flashEl.textContent = vlabel(d);
  flashEl.style.color = VCOLOR[vcls(d)] || '#fff';
  flashEl.style.left = (r.left + r.width / 2) + 'px';
  flashEl.style.top = (r.top - 6) + 'px';
  flashEl.classList.remove('show'); void flashEl.offsetWidth; flashEl.classList.add('show');  // restart anim
}

function cycle(i, origin) {
  const e = view[idx];
  if (!e || i >= e.crops.length) return;
  const s = v(e.pid, e.crops.length);
  s.dets[i] = s.dets[i] === null ? true
            : s.dets[i] === true ? false
            : s.dets[i] === false ? 'duplicate'
            : s.dets[i] === 'duplicate' ? 'unsure'
            : null;
  save(); render();
  // Anchor the flash to whatever was clicked (the crop, or the pano circle / keyboard).
  const anchor = origin === 'crop'
    ? document.getElementById('crops').children[i]
    : layer.querySelectorAll('.det')[i];
  flashVerdict(anchor, s.dets[i]);
}

// --- Controls ------------------------------------------------------------------------
document.getElementById('prev').onclick = () => { if (view.length) { idx = (idx - 1 + view.length) % view.length; render(); } };
document.getElementById('next').onclick = () => { if (view.length) { idx = (idx + 1) % view.length; render(); } };
document.getElementById('nexttodo').onclick = () => {
  if (!view.length) return;
  for (let k = 1; k <= view.length; k++) {
    const j = (idx + k) % view.length;
    if (!reviewed(view[j])) { idx = j; render(); return; }
  }
  alert('Every pano in this view is fully reviewed. Switch the filter to "All panos" to double-check, then Export.');
};
document.getElementById('filter').onchange = ev => { filterMode = ev.target.value; applyFilter(); };
document.getElementById('nomiss').onclick = () => {
  if (!view.length) return;
  const e = view[idx], s = v(e.pid, e.crops.length);
  if (s.missed.length) return;
  s.noMissed = !s.noMissed;
  save(); render();
};
document.getElementById('panonote').addEventListener('input', ev => {
  if (!view.length) return;
  const e = view[idx];
  v(e.pid, e.crops.length).note = ev.target.value;
  save();
  const dot = document.getElementById('notedot');   // brief "saved" tick, no re-render
  dot.style.visibility = 'visible';
  clearTimeout(dot._t);
  dot._t = setTimeout(() => { dot.style.visibility = 'hidden'; }, 900);
});
document.addEventListener('keydown', ev => {
  // Never hijack browser chords (Ctrl+M mutes, Cmd+M minimizes, Ctrl+1..9 switch tabs).
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  // ...nor the reviewer's own typing: 'm' and 1-9 are verdict keys everywhere EXCEPT
  // inside a note field, where they are just letters.
  const tag = ev.target.tagName;
  if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA' || ev.target.isContentEditable) return;
  if (ev.key === 'ArrowLeft') document.getElementById('prev').click();
  else if (ev.key === 'ArrowRight') document.getElementById('next').click();
  else if (ev.key === 'm' || ev.key === 'M') document.getElementById('nomiss').click();
  else if (ev.key >= '1' && ev.key <= '9') cycle(Number(ev.key) - 1);
});

document.getElementById('export').onclick = () => {
  // Structural FN check (issue #26 #6): surface incomplete panos instead of exporting
  // silently, so a skipped missed-ramp pass is visible rather than quietly biasing recall.
  let partial = 0, unconfirmed = 0;
  for (const e of ENTRIES) {
    const s = verdicts[e.pid];
    if (!s || !s.seen) continue;
    if (s.dets.length !== e.crops.length || s.dets.some(d => d === null)) partial++;
    else if (!fnChecked(s)) unconfirmed++;
  }
  if (partial || unconfirmed) {
    const msg = 'Some engaged panos are not fully reviewed:\n' +
      (partial ? '  • ' + partial + ' with detections still unjudged\n' : '') +
      (unconfirmed ? '  • ' + unconfirmed + ' judged but the missed-ramp check was never confirmed\n' : '') +
      '\nThose are excluded from recall by the scorer. Export anyway?\n' +
      '("Next unreviewed" jumps straight to them.)';
    if (!confirm(msg)) return;
  }
  const out = {run_key: RUN_KEY, run_name: RUN_NAME, source: SOURCE,
               exported_at: new Date().toISOString()};
  // review_notes goes before panos so it's the first thing visible in the file too.
  saveNotes();
  const notes = {};
  for (const k of ['reviewer', 'reviewed_at', 'confidence', 'summary', 'see'])
    if (reviewNotes[k]) notes[k] = reviewNotes[k];
  if ((reviewNotes.caveats || []).length) notes.caveats = reviewNotes.caveats;
  if (Object.keys(notes).length) out.review_notes = notes;
  out.panos = {};
  for (const e of ENTRIES) {
    const s = verdicts[e.pid];
    if (!s || !s.seen) continue;
    const entry = {group: e.group, dets: s.dets, missed: s.missed, no_missed: !!s.noMissed};
    if (s.note && s.note.trim()) entry.note = s.note.trim();
    out.panos[e.pid] = entry;
  }
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = RUN_NAME + '_verdicts.json';
  a.click();
};

document.getElementById('vname').textContent = RUN_NAME + '_verdicts.json';
save();  // persist any bundle prefill merged in above
render();
</script>
"""


def build_html(entries, initial, run_key, run_name, source, review_notes=None):
    return (HTML_TEMPLATE
            .replace('__ENTRIES__', json.dumps(entries))
            .replace('__MODEL_W__', str(MODEL_WIDTH))
            .replace('__INITIAL__', json.dumps(initial))
            .replace('__INITIAL_NOTES__', json.dumps(review_notes or {}))
            .replace('__RUN_KEY__', json.dumps(run_key))
            .replace('__RUN_NAME__', json.dumps(run_name))
            .replace('__SOURCE__', json.dumps(str(source))))


#: ``--detections-only`` (#278): (old, new) snippet pairs applied to the finished page by
#: :func:`apply_detections_only`. Each ``old`` must occur exactly once in a page that
#: ``build_html`` produced, so a template edit that moves a snippet fails loudly instead of
#: leaving a half-converted page. ``HTML_TEMPLATE`` itself is untouched, so every default
#: gallery stays byte-identical.
DETECTIONS_ONLY_EDITS = (
    # the two-sided intro -> the detections-only instruction
    (HTML_TEMPLATE[HTML_TEMPLATE.index('<div id="intro">'):
                   HTML_TEMPLATE.index('</div>', HTML_TEMPLATE.index('<div id="intro">'))],
     '<div id="intro">\n  <b>Detections-only review (#278).</b> Judge each detection only '
     '&mdash; correct, false positive, duplicate (a 2nd hit on one ramp), or unsure. '
     '<b>Do not scan for missed ramps in this review.</b> Rate in order. Export after pano 25, '
     'after pano 45 and after pano 70, and run <code>score --write</code> each time; stop when '
     'it says SETTLED, or after pano 70.\n'),
    # a pano is done once its detections are judged: no missed-ramp confirmation
    ('function fnChecked(s) { return s.missed.length > 0 || !!s.noMissed; }',
     'function fnChecked(s) { return true; }  // detections-only (#278)'),
    # hide the missed-ramp bar (render() resets its inline display, so !important)
    ('  #fnbar{margin:10px 0 0;', '  #fnbar{display:none !important;margin:10px 0 0;'),
    # ...and the missed-ramp panel (kept in the DOM: renderMissed() looks them up by id)
    ('<h3 class="section">Reviewer-marked missed ramps</h3>\n'
     '<div class="crops" id="missedpanel"></div>\n'
     '<div id="missedempty">None marked yet. Scan the pano above and click any curb ramp the '
     'model missed.</div>',
     '<div style="display:none"><div class="crops" id="missedpanel"></div>'
     '<div id="missedempty"></div></div>'),
    # the 'm' key does nothing
    ("  else if (ev.key === 'm' || ev.key === 'M') document.getElementById('nomiss').click();\n",
     "  // detections-only (#278): 'm' (no missed ramps) does nothing\n"),
    # a click on the pano never marks a missed ramp
    ('  if (wasDrag || !view.length) return;\n  // Click on empty pano -> mark a missed ramp.',
     '  if (wasDrag || !view.length || true) return;  // detections-only (#278): no marks\n'
     '  // Click on empty pano -> mark a missed ramp.'),
    # the instructions that describe marking
    ('scroll to zoom, drag to pan, click empty pano to mark a missed ramp',
     'scroll to zoom, drag to pan (detections-only: clicks mark nothing)'),
    ('  click the pano to mark a <span style="color:var(--missed)">missed</span> ramp (click the '
     'marker to\n  make it <span style="color:var(--unsure)">unsure</span>, again to remove), or '
     'press <kbd>m</kbd> if\n  there are none &nbsp;&middot;&nbsp;',
     '  no missed-ramp pass in this review &nbsp;&middot;&nbsp;'),
    ('save it back over <code>benchmark/&lt;city&gt;/verdicts.json</code>, then\n'
     '  <code>python scripts/score_validation.py benchmark/&lt;city&gt;</code>',
     'save it as <code>verdicts_backups/look&lt;k&gt;.json</code> in the bundle (look1 after pano '
     '25, look2 after 45, look3 after 70), then run\n'
     '  <code>python scripts/analysis/lyon_topup_278.py score --write</code>'),
)


def apply_detections_only(html):
    """The detections-only variant of a built page (#278, ``benchmark/RUBRICS.md`` §1).

    The verdict vocabulary is unchanged; what goes is the missed-ramp pass: the intro asks
    for detections only, a pano counts as reviewed once every detection is judged
    (``fnChecked`` is always true, so Export no longer warns about unconfirmed panos), the
    missed-ramp bar and panel are hidden, and neither the ``m`` key nor a click on the pano
    marks anything. Export still writes ``missed: []`` and ``no_missed: false``, so recall
    can never be read from such a review. The page shows no running count of correct
    verdicts. Raises ValueError when a snippet does not occur exactly once.

    Example:
        >>> page = apply_detections_only(build_html([], {}, 'k', 'k', 'records.jsonl'))
        >>> 'function fnChecked(s) { return true; }' in page
        True
    """
    for old, new in DETECTIONS_ONLY_EDITS:
        n = html.count(old)
        if n != 1:
            raise ValueError(f"detections-only snippet found {n} times, expected once: "
                             f"{old[:60]!r}")
        html = html.replace(old, new)
    return html


def main():
    parser = argparse.ArgumentParser(
        description="Build the RampNet ground-truth labeler over a benchmark bundle.")
    parser.add_argument("bundle", help="Benchmark bundle dir (e.g. benchmark/bend).")
    parser.add_argument("--out", type=Path,
                        help="Output gallery dir (default: <bundle>/gallery).")
    parser.add_argument("--resample", action="store_true",
                        help="Re-run the spatial sampler over records.jsonl instead of "
                             "rendering every record in the bundle (use on a raw, "
                             "un-sampled bundle).")
    parser.add_argument("--html-only", action="store_true",
                        help="Rebuild index.html from existing images (skip re-rendering "
                             "panos). For iterating on the viewer.")
    parser.add_argument("--hide-credit", action="store_true",
                        help="Blind the reviewer to the imagery producer: no credit line "
                             "and no link to the pano's page. For audits read per producer "
                             "(benchmark/lyon, #159); the credit stays in records.jsonl.")
    parser.add_argument("--detections-only", action="store_true",
                        help="Detections-only variant (#278, benchmark/RUBRICS.md section 1): "
                             "judge each detection, no missed-ramp pass; exports no_missed: "
                             "false, so recall is never read from it.")
    parser.add_argument("--sample", type=int, default=100,
                        help="With --resample: detection panos to include (default: %(default)s).")
    parser.add_argument("--empty-sample", type=int, default=10,
                        help="With --resample: zero-detection panos to include (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0,
                        help="With --resample: sampling seed (default: %(default)s).")
    parser.add_argument("--min-spacing", type=float, default=DEFAULT_MIN_SPACING_M,
                        help="With --resample: min metres between sampled panos "
                             "(default: %(default)s; 0 disables).")
    args = parser.parse_args()

    bundle = Path(args.bundle)
    records, panos_dir, verdicts_panos, run_key, run_name, review_notes = load_bundle(bundle)
    bands = load_nadir_band(bundle)
    band_labels = load_nadir_band_labels(bundle)
    if bands:
        print(f"nadir_band.json: {len(bands)} panos carry a nadir overlay; the viewer shades "
              f"it and asks before a missed-ramp mark lands inside it.")

    if args.resample:
        chosen = choose_panos(records, args.sample, args.empty_sample, args.seed, args.min_spacing)
    else:
        # The bundle's records.jsonl already *is* the validated sample; render all of it.
        # Each pano's stratum comes from the record itself (`benchmark_group`, written by
        # the auto-labeler's export_benchmark.py), falling back to an existing verdicts.json
        # for the hand-built bend/richmond bundles that predate that field. Getting this
        # right matters for scoring: 'top' panos are excluded from unbiased estimates, so a
        # stratum lost here silently biases them back in.
        chosen = [(r, r.get('benchmark_group')
                   or verdicts_panos.get(r['pano']['panorama_id'], {}).get('group', 'random'))
                  for r in records]
    print(f"{len(records)} records; rendering {len(chosen)} panos "
          f"({sum(1 for r, _ in chosen if r['detections'])} with detections).")

    out_dir = args.out or bundle / "gallery"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    if args.html_only:
        # Geometry is independent of the pixels, so entries rebuild without any I/O;
        # only panos whose full image is already on disk are included.
        entries = [entry_meta(r, g, bands.get(r['pano']['panorama_id']),
                              band_labels.get(r['pano']['panorama_id']), args.hide_credit)
                   for r, g in chosen
                   if (images_dir / f"{r['pano']['panorama_id']}_full.jpg").exists()]
        print(f"  --html-only: {len(entries)} panos with existing images.")
    else:
        entries, done = [], 0
        with ThreadPoolExecutor(max_workers=RENDER_WORKERS) as pool:
            futures = {pool.submit(render_pano, r, g, images_dir, panos_dir,
                                   bands.get(r['pano']['panorama_id']),
                                   band_labels.get(r['pano']['panorama_id']),
                                   args.hide_credit): r
                       for r, g in chosen}
            for future in as_completed(futures):
                pid = futures[future]['pano']['panorama_id']
                done += 1
                try:
                    entries.append(future.result())
                except Exception as e:
                    print(f"  skipped {pid}: {e}")
                if done % 25 == 0 or done == len(futures):
                    print(f"  rendered {done}/{len(futures)}")

    # Deterministic *interleave*, not a density sort: ordering panos by detection count
    # would pool every zero-detection pano at the tail, so a reviewer arrives at the
    # missed-ramp pass already primed to rubber-stamp "no missed ramps" — biasing recall.
    # Hashing the pid decorrelates screen position from detection count while staying
    # stable across re-renders (localStorage verdicts keep matching). Empties, sparse, and
    # dense panos are mixed throughout so the reviewer can't predict a pano from its slot.
    entries.sort(key=lambda e: hashlib.sha1(e['pid'].encode()).hexdigest())
    initial = initial_verdicts(verdicts_panos)
    index_path = out_dir / "index.html"
    page = build_html(entries, initial, run_key, run_name, bundle / "records.jsonl",
                      review_notes)
    if args.detections_only:
        page = apply_detections_only(page)
    with open(index_path, 'w', encoding='utf-8') as f:
        f.write(page)

    print(f"Gallery: {index_path}")
    if args.hide_credit:
        print("  --hide-credit: producer credit and pano links are not shown.")
    if verdicts_panos:
        print(f"Prefilled {len(verdicts_panos)} panos from {bundle / 'verdicts.json'} for revision.")
    if review_notes:
        print(f"Prefilled the split's review_notes ({len(review_notes.get('caveats') or [])} caveats) "
              f"— revise them in the gallery's 'Review notes' panel; Export writes them back.")
    if args.detections_only:
        print("  --detections-only: no missed-ramp pass; save each export as "
              f"{bundle / 'verdicts_backups' / 'look<k>.json'} and run the bundle's score "
              "command (see its audit_plan.json).")
        return
    print(f"Open it, review, Export, then save the download over {bundle / 'verdicts.json'}")
    print(f"and re-score with: python scripts/score_validation.py {bundle}")


if __name__ == "__main__":
    main()
