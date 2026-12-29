"""How Stage 1 turns heatmaps and crop marks into labels, in two versions (#113, #130).

**Version 1 is the default and is what made every published artifact** (the 1.0 dataset, both crop
training sets, both crop models). It is kept bit for bit. **Version 2** repairs three faults and is
for data generated from now on. Choose it with an environment variable, for every Stage 1 script::

    RAMPNET_STAGE1_LABELS=2 python download_dataset.py

| | version 1 | version 2 |
|---|---|---|
| a ramp on the panorama's left/right edge | one label per edge | one label, if they are under 15 px apart |
| a mark on a training crop | x and y halved, though a 683-px crop is resized to 352 (x .515) | scaled with the crop |
| a map tile that cannot be fetched (``download_data.py``) | a black square, or a stretched photo | no photo |

The published 1.0 data holds 8,361 such pairs within 22.5 px. Version 2 merges the 6,312 under 15 px and
leaves the rest on purpose: the judged pairs more than 17 px apart were two real ramps.

The merge distance is docs/seam.md section 3's: 15 px on the 1024 x 512 matching grid (60 px here),
the middle of the gap between the pairs judged one ramp (up to 12.81) and two (from 17.28).
Fourteen pairs and one rater set it, so it is provisional.

A crop model trained under version 1 has learned version 1's marks: version 2's labels are only fully
repaired when the crop model was trained under version 2 as well. So version 2 leaves a one-line version
file with the crops (``dataset_1/label_version``) and beside each crop model
(``best_model.pth.label_version``), and the generator refuses a crop model without one.
"""
import os

from rampnet.geometry import merge_seam_duplicates
from rampnet.tag_review import sha256_file

LABELS_ENV = "RAMPNET_STAGE1_LABELS"

PEAK_MIN_DISTANCE = 40          # px on the 4096 x 2048 composite
PEAK_THRESHOLD = 0.4 * 255
SEAM_MERGE_PX = 15.0            # matching-grid px, exclusive
MATCH_GRID = (1024, 512)        # (width, height) of that grid


def label_version(value=None):
    """1 or 2: ``value``, else the environment variable, else 1. Anything else raises.

        >>> label_version("2"), label_version(1)
        (2, 1)
    """
    if value is None:
        value = os.environ.get(LABELS_ENV) or 1
    if str(value) not in ("1", "2"):
        raise ValueError(f"{LABELS_ENV} must be 1 or 2, not {value!r}")
    return int(value)


def heatmap_points(combined_heatmap, version):
    """Normalized ``[(x, y), ...]`` of the ramps in one panorama's combined uint8 heatmap, strongest
    first. ``version`` is resolved by ``label_version``. Version 2 drops the weaker of two peaks that face
    each other across the edge; peaks that are close together anywhere else are left alone, because
    they are mostly real neighbours."""
    from skimage.feature import peak_local_max
    version = label_version(version)
    peaks = peak_local_max(combined_heatmap, min_distance=PEAK_MIN_DISTANCE,
                           threshold_abs=PEAK_THRESHOLD, exclude_border=False)
    height, width = combined_heatmap.shape[:2]
    points = [(c / width, r / height) for r, c in peaks]
    if version == 2:
        points = merge_seam_duplicates(points, SEAM_MERGE_PX ** 2, *MATCH_GRID)
    return points


def rescale_point(point, from_size, to_size):
    """Where a pixel index lands when an image is resized; sizes are ``(width, height)``.

    Pixel ``i`` covers ``[i, i + 1)``, which is how PIL, torchvision and ``cv2.resize`` all count.

        >>> rescale_point((682, 0), (683, 2048), (352, 1024))[0] < 351.5     # inside the last pixel
        True
    """
    return tuple((p + 0.5) * t / f - 0.5 for p, f, t in zip(point, from_size, to_size))


def _mark_text(mark):
    """What the version file ``mark`` must hold: ``2``, and for ``<model>.label_version`` also the
    sha256 of that model, so that the file cannot vouch for another model put in its place."""
    model, suffix = os.path.splitext(mark)
    return f"2 {sha256_file(model)}\n" if suffix == ".label_version" else "2\n"


def mark_version(mark, version):
    """Write the one-line version file ``mark``, after the model it describes. Version 1 writes none,
    and removes the one an earlier version 2 run left there. It records this run only, not what the
    run's own inputs were made with."""
    if label_version(version) == 2:
        text = _mark_text(mark)
        with open(mark, "w", newline="\n") as f:
            f.write(text)
    elif os.path.exists(mark):
        os.remove(mark)


def _unproven(mark, version):
    """Whether ``version`` is 2 and ``mark`` does not show it. A file that cannot be read shows nothing."""
    if label_version(version) != 2:
        return False
    try:
        with open(mark, encoding="utf-8") as f:
            return f.read().strip() != _mark_text(mark).strip()
    except (OSError, UnicodeDecodeError):
        return True


def warn_unless_marked(mark, version):
    """Under version 2, say so when ``mark`` does not show that the input was made under it too."""
    if _unproven(mark, version):
        print(f"WARNING: label version 2, but {mark} is missing, does not say 2 or belongs to another "
              "file: this input may have been made under version 1.")


def require_marked(mark):
    """Stop unless ``mark`` shows version 2."""
    if _unproven(mark, 2):
        raise SystemExit(f"{LABELS_ENV}=2 needs a crop model trained under it, but {mark} is missing, does "
                         "not say 2 or belongs to another model. Retrain the crop model under version 2, or "
                         "copy its version file here together with it.")
