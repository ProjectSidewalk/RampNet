import argparse
import contextlib
import itertools
import os
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io
import math
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, DistributedSampler, Sampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import torchvision.transforms.functional as F
from tqdm import tqdm
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from rampnet import augment as A
from rampnet.model import KeypointModel
from rampnet.loading import load_checkpoint
from rampnet.seeding import HISTORICAL_SEED, sampler_seed_for

# Learning-rate defaults per preset: training from ImageNet initialization
# uses the paper's 1e-5; fine-tuning released/earlier RampNet weights wants a
# much smaller step so it refines rather than forgets.
PRESET_LR = {'scratch': 1e-5, 'finetune': 3e-6}

#: Learning-rate schedules. 'constant' is the paper recipe and the default, so every
#: existing invocation is byte-for-byte unaffected; 'cosine' is the #135 rung.
LR_SCHEDULES = ('constant', 'cosine')


def lr_at_step(step, total_steps, peak_lr, schedule='constant', final_frac=0.0):
    """The learning rate for training step ``step``, from the step index alone.

    **Deliberately stateless, and that is the whole point.** Stage 2 runs on klone's
    preemptible ``ckpt-all`` partition -- Run A was requeued five times -- and resumes from
    ``latest_checkpoint.pth``. A stateful scheduler (``CosineAnnealingLR`` and friends
    keep ``last_epoch`` internally) would restart its decay from the peak on every
    requeue unless its state were also saved and restored, turning a smooth cosine
    into a sawtooth. That failure is silent: the run completes, the loss curve looks
    plausible, and the schedule under test was never actually applied.

    Computing the rate from ``global_step`` -- which is already checkpointed, already
    broadcast to every rank, and already correct across resume -- makes that
    impossible by construction rather than by remembering to serialize one more field.

    ``final_frac`` is the fraction of ``peak_lr`` the cosine lands on at the end
    (0.0 = decay to zero). There is **no warmup**: adding one would be a second
    change, and the rung exists to isolate the decay.
    """
    if schedule == 'constant':
        return peak_lr
    if schedule != 'cosine':
        raise ValueError(f"unknown lr schedule {schedule!r}")
    progress = min(max(step / max(1, total_steps), 0.0), 1.0)
    floor = peak_lr * final_frac
    return floor + (peak_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


class ResumeSkipSampler(Sampler):
    """Wraps a sampler so a resumed epoch can drop the batches it already did.

    **Why this exists.** Resuming used to fast-forward with ``if i < batch_idx_in_epoch:
    continue`` inside the training loop, which pulls each skipped batch all the way
    through the DataLoader -- reading and decoding a 2048x4096 panorama per skipped
    step -- only to throw it away. Measured on the #135 cosine rung: **4.6 min from job
    start to the first training step on a fresh start, against 23-30 min when resuming**,
    growing with position in the epoch.

    On a preemptible partition that is not a slow resume, it is a livelock. Once the
    resume cost exceeds the interval between preemptions, every incarnation spends its
    whole slice re-reading panoramas, reaches no checkpoint, and the run advances by
    nothing -- which is exactly what happened for 8h54m on 2026-08-19/20 at step 9,000.

    Dropping the *indices* instead means the workers never fetch them, so the cost falls
    to essentially zero. **The batches that remain, and their order, are identical**:
    ``DistributedSampler``'s permutation is a pure function of (seed, epoch), so taking
    an islice off the front leaves the rest of the sequence untouched. This is a speed
    fix, not a change to what the model sees.

    ``skip`` is set per epoch by the training loop; ``epoch_length`` is the full,
    unskipped per-rank count, because the LR horizon must not move when a run resumes.

    **One window this does not cover: the epoch boundary.** ``latest_checkpoint.pth``
    is refreshed every ``--checkpoint-interval-steps`` mid-epoch, but at the end of an
    epoch it is written only *after* the validation pass, the 1 GB epoch checkpoint and
    the peek image. The #135 cosine rung's committed events show what that costs:
    incarnations 5 and 6 both logged through step 9378 (the end of epoch 1) and the next
    incarnation resumed at 9001 both times -- the whole validation pass plus 378 steps,
    lost twice. Shortening the mid-epoch interval does not narrow that window; one
    ``latest_checkpoint.pth`` write *before* validation would. Left as a known gap
    rather than fixed here, because the change is to a training script no test on this
    branch exercises end to end and the run it would have helped is finished.

    ``multiple`` (``--trim-epoch-to-accum``, #274) trims each epoch to the largest multiple
    of it, dropping the last ``len(base) % multiple`` indices of the epoch's permutation, so
    that a multi-epoch ``--grad-accum`` run never has a group straddle an epoch boundary.
    The default (1) changes nothing.
    """

    def __init__(self, base, multiple=1):
        self.base = base
        self.skip = 0
        self.epoch_length = len(base) - len(base) % multiple
        self._trimmed = self.epoch_length < len(base)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __iter__(self):
        indices = iter(self.base)
        if self._trimmed:
            return itertools.islice(indices, self.skip, self.epoch_length)
        return itertools.islice(indices, self.skip, None) if self.skip else indices

    def __len__(self):
        return max(0, self.epoch_length - self.skip)


def periodic_save_due(step, interval, max_micro_steps=None):
    """Whether the periodic ``latest_checkpoint.pth`` save runs after micro-batch ``step``.

    The last micro-batch of a ``--max-steps`` run is excluded, even when ``interval``
    divides it: ``save_final`` writes ``final_step_N.pth`` and then the resume file, in that
    order. If the periodic save also ran at that step, a preemption after it and before
    ``save_final`` would requeue into "nothing to do" with no final weights (#82 review, S3).
    With ``max_micro_steps=None`` (the recipe) this is ``step % interval == 0``, unchanged.

    >>> periodic_save_due(8000, 400, 8000), periodic_save_due(7600, 400, 8000)
    (False, True)
    """
    if max_micro_steps is not None and step >= max_micro_steps:
        return False
    return step % interval == 0


def parse_args():
    parser = argparse.ArgumentParser(description="Train the stage-2 panorama curb ramp detector.")
    parser.add_argument('--data-root', default='../dataset',
                        help="Dataset root containing train/ and val/ splits (default: ../dataset)")
    parser.add_argument('--epochs', type=int, default=1,
                        help="Number of training epochs (default: 1, as in the paper)")
    parser.add_argument('--lr', type=float, default=None,
                        help="Learning rate; overrides the --preset default")
    parser.add_argument('--preset', choices=sorted(PRESET_LR), default='scratch',
                        help="'scratch' trains from ImageNet weights (lr 1e-5); "
                             "'finetune' warm-starts from --init-weights (lr 3e-6)")
    parser.add_argument('--init-weights', default=None,
                        help="Checkpoint to warm-start from (e.g. the released RampNet weights). "
                             "Ignored when latest_checkpoint.pth exists: resuming an interrupted "
                             "run always takes precedence, and warm-starting applies at step 0 only.")
    parser.add_argument('--checkpoint-dir', default='checkpoints',
                        help="Directory for per-epoch checkpoints (default: checkpoints)")
    parser.add_argument('--seed', type=int, default=HISTORICAL_SEED,
                        help=f"Seed for torch/numpy/random AND the DistributedSampler shuffle "
                             f"(default: {HISTORICAL_SEED}, the value every published run used). "
                             f"Change it only to measure run-to-run variance -- see "
                             f"docs/seed_variance_51_135.md")
    parser.add_argument('--lr-schedule', choices=LR_SCHEDULES, default='constant',
                        help="'constant' is the paper recipe and the default -- every "
                             "existing invocation is unaffected. 'cosine' decays --lr to "
                             "--lr-final-frac of itself over the whole run, with no "
                             "warmup (#135 rung).")
    parser.add_argument('--lr-final-frac', type=float, default=0.0,
                        help="Fraction of --lr the cosine ends at (default 0.0).")
    parser.add_argument('--checkpoint-interval-steps', type=int, default=1000,
                        help="Steps between writes of latest_checkpoint.pth (default 1000, "
                             "the paper recipe). This is the granularity a preemption "
                             "rewinds to, so on a preemptible partition it must be well "
                             "under the interval between preemptions or nothing is banked.")
    # --- #82 additions. Every default reproduces the published recipe exactly. ---
    parser.add_argument('--aug', action='append', default=[], metavar='OP=P:LO:HI',
                        help="Pixel-statistics augmentation (#82), repeatable: apply OP with "
                             "probability P at a level drawn uniformly from [LO, HI]. OPs: "
                             + ", ".join(A.TRAIN_ORDER) + ". Applied after the flip, "
                             "before Resize/ToTensor, in that fixed order. Default: none, "
                             "and with none the dataset output is bit-identical to the "
                             "published recipe (tests/test_train_augment_82.py). Draws come "
                             "from their own generator keyed on (--seed, epoch, sample "
                             "index), so arms with the same --seed share data order and, "
                             "until either run resumes from a checkpoint, flips (the "
                             "DataLoader re-seeds its workers on every start, so flips "
                             "after a resume are re-drawn; augmentation draws are not).")
    parser.add_argument('--max-steps', type=int, default=None,
                        help="Stop after this many OPTIMIZER steps, write "
                             "final_step_<N>.pth (model state_dict) and latest_checkpoint.pth, "
                             "and skip validation. Default: none (run --epochs in full, as "
                             "the recipe does). For the #82 fine-tune screen.")
    parser.add_argument('--trim-epoch-to-accum', action='store_true',
                        help="Trim each per-rank epoch to a multiple of --grad-accum (drops at "
                             "most grad-accum - 1 micro-batches per rank per epoch, from the end "
                             "of that epoch's shuffle). Lets a multi-epoch --max-steps run use "
                             "--grad-accum when the per-rank epoch length is not a multiple of "
                             "it, which is otherwise refused (#274 crosswalk_s4: 4,294 train "
                             "panos, 1,073 per rank at world size 4). Default off.")
    parser.add_argument('--grad-accum', type=int, default=1,
                        help="Micro-batches per optimizer step (default 1, the recipe). "
                             "Global batch = world size x this, so a job that gets fewer "
                             "GPUs can keep the recipe's global batch of 16. Step counters, "
                             "--checkpoint-interval-steps and the LR horizon stay in "
                             "micro-batches; --max-steps is in optimizer steps.")
    # --- #263 addition. Off by default; off is the published recipe exactly. ---
    parser.add_argument('--loss-mask', action='store_true',
                        help="Masked heatmap loss for sparse supervision (#263; schema in "
                             "docs/sparse_supervision.md). Each pano's JSON may carry a "
                             "'supervision' block: mode 'sparse' trains only inside 3-sigma "
                             "discs around its listed positives (minus the discs of its "
                             "unverified 'ignore_points'), 'verified_empty' trains everywhere "
                             "on an empty target, and a pano with no block is dense (trained "
                             "everywhere, as now). Used for train and val. Default off: "
                             "nn.MSELoss as published, and a JSON that carries a "
                             "'supervision' block is an error rather than silently dense.")
    # choices spelled out, not MASK_NORMS: parse_args runs before that constant is defined
    # (tests/test_train_mask.py asserts the two agree).
    parser.add_argument('--mask-norm', choices=('pixels', 'weight'), default=None,
                        help="With --loss-mask, what sum(w*(out-target)^2) is divided by, "
                             "per micro-batch per rank (= per pano): 'pixels' (default; a "
                             "sparse positive trains exactly like a dense one) or 'weight' "
                             "(sum(w); up-weights each sparse positive ~186/k for k positives "
                             "on the pano). A hyperparameter, not settled (#263). Recorded in "
                             "latest_checkpoint.pth; a resume with a different value is refused.")
    # --- yaw-shift addition (crosswalk arm A). Off by default; off is the recipe exactly. ---
    parser.add_argument('--yaw-shift', action='store_true',
                        help="Random circular yaw shift of each training pano: the image, target "
                             "heatmap and loss weight are rolled together along x by the same "
                             "amount, so labels wrap the 0/360 seam exactly. The shift is a pure "
                             "function of (seed, epoch, sample index) and never touches the global "
                             "random stream, so flips stay paired with a same-seed control. "
                             "Training split only. Default off.")
    args = parser.parse_args()
    if not 0.0 <= args.lr_final_frac < 1.0:
        parser.error("--lr-final-frac must be in [0, 1)")
    if args.checkpoint_interval_steps < 1:
        parser.error("--checkpoint-interval-steps must be >= 1")
    if args.preset == 'finetune' and args.init_weights is None:
        parser.error("--preset finetune requires --init-weights")
    if args.lr is None:
        args.lr = PRESET_LR[args.preset]
    try:
        args.aug_specs = A.parse_specs(args.aug)
    except ValueError as e:
        parser.error(str(e))
    if args.grad_accum < 1:
        parser.error("--grad-accum must be >= 1")
    if args.checkpoint_interval_steps % args.grad_accum:
        parser.error("--checkpoint-interval-steps must be a multiple of --grad-accum, so a "
                     "resume never lands inside an accumulation group")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.mask_norm is not None and not args.loss_mask:
        parser.error("--mask-norm only applies with --loss-mask")
    if args.loss_mask and args.mask_norm is None:
        args.mask_norm = 'pixels'
    return args


args = parse_args()


def setup_distributed():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend='nccl', init_method='env://')
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()

rank, local_rank, world_size = setup_distributed()

# These were hardcoded to 42, so every published run shares one seed and the recipe's
# run-to-run spread is unmeasured (n=1). --seed defaults to 42, so nothing about an
# existing run changes; it exists so a seed sweep is possible at all. See
# docs/seed_variance_51_135.md for why that spread is now the binding number.
#
# The sampler seed has to move WITH this one. DistributedSampler takes its own `seed`
# (default 0) and derives the shuffle from seed + epoch via set_epoch(), so leaving it
# alone would give every "different" seed the identical data order -- a sweep that
# varies initialization only, silently understating the true spread.
torch.manual_seed(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)

new_root_dir = args.data_root

def generate_heatmap_from_points(points_normalized, heatmap_shape=(512, 1024), sigma=10.0):
    heatmap_h, heatmap_w = heatmap_shape
    heatmap = np.zeros(heatmap_shape, dtype=np.float32)
    
    if not points_normalized:
        return torch.from_numpy(heatmap).unsqueeze(0)

    sigma_sq = 2 * sigma * sigma
    radius = int(math.ceil(3 * sigma))

    for p_norm in points_normalized:
        if not (isinstance(p_norm, (list, tuple)) and len(p_norm) == 2):
            if rank == 0: print(f"Warning: Skipping invalid point format in generate_heatmap: {p_norm}")
            continue
        
        center_x_float = p_norm[0] * heatmap_w
        center_y_float = p_norm[1] * heatmap_h

        cx = int(round(center_x_float))
        cy = int(round(center_y_float))

        cx = max(0, min(cx, heatmap_w - 1))
        cy = max(0, min(cy, heatmap_h - 1))

        x_min = max(0, cx - radius)
        x_max = min(heatmap_w, cx + radius + 1)
        y_min = max(0, cy - radius)
        y_max = min(heatmap_h, cy + radius + 1)

        for y_coord in range(y_min, y_max):
            for x_coord in range(x_min, x_max):
                dist_sq = float((x_coord - cx)**2 + (y_coord - cy)**2)
                gaussian_val = math.exp(-dist_sq / sigma_sq)
                heatmap[y_coord, x_coord] = max(heatmap[y_coord, x_coord], gaussian_val)
    
    return torch.from_numpy(heatmap).unsqueeze(0)


#: The values a pano JSON's ``supervision.mode`` may take (#263, docs/sparse_supervision.md).
#: A JSON with no ``supervision`` block is dense, which is every published Stage 1 pano.
#: 'dense_ignore' (#274, crosswalks): trained everywhere like a dense pano except inside its
#: ignore discs and ignore boxes -- a label-complete pano whose unverifiable regions are known.
SUPERVISION_MODES = ('sparse', 'verified_empty', 'dense_ignore')

#: ``--mask-norm`` choices (#263). 'pixels' divides the masked sum by the pixel count, so a
#: sparse positive is trained exactly as a dense one is; 'weight' divides by the weighted
#: pixel count, which up-weights each sparse positive by about 186/k (k positives on the
#: pano). Which trains better is a hyperparameter for the label-budget curve, not settled.
MASK_NORMS = ('pixels', 'weight')


def _point_list(raw, what):
    if not isinstance(raw, list) or not all(
            isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(v, (int, float)) for v in p) for p in raw):
        raise ValueError(f"{what} must be a list of [x, y] pairs, got {raw!r}")
    return [(float(p[0]), float(p[1])) for p in raw]


def supervision_mode(data, points_normalized):
    """('dense'|'sparse'|'verified_empty', ignore_points) for one pano's parsed JSON (#263).

    ``ignore_points`` are the pano's own detections that the label builder could not verify
    (``supervision.ignore_points``); ``generate_weight_from_points`` zeroes the loss around
    them. Raises ValueError on an unknown mode, on a 'sparse' pano with no positives, and on
    a 'verified_empty' pano that lists positives or ignore points -- each means the label
    builder and this script disagree about the schema, and training through that would
    quietly teach the wrong thing.

    >>> supervision_mode({'curb_ramp_points_normalized': []}, [])
    ('dense', [])
    >>> supervision_mode({'supervision': {'mode': 'sparse', 'ignore_points': [[0.1, 0.6]]}},
    ...                  [(0.5, 0.6)])
    ('sparse', [(0.1, 0.6)])
    """
    sup = data.get('supervision') if isinstance(data, dict) else None
    if sup is None:
        return 'dense', []
    mode = sup.get('mode') if isinstance(sup, dict) else None
    if mode not in SUPERVISION_MODES:
        raise ValueError(f"supervision.mode must be one of {SUPERVISION_MODES}, got {mode!r}")
    ignore = _point_list(sup.get('ignore_points', []), 'supervision.ignore_points')
    if mode == 'sparse' and not points_normalized and not sup.get('negative_points'):
        raise ValueError("supervision.mode 'sparse' with no positives and no negative_points: "
                         "the pano would teach nothing")
    if mode == 'verified_empty' and (points_normalized or ignore):
        raise ValueError(f"supervision.mode 'verified_empty' with {len(points_normalized)} "
                         f"positives and {len(ignore)} ignore points listed")
    return mode, ignore


def supervision_ignore_boxes(data):
    """``supervision.ignore_boxes`` of a 'dense_ignore' pano (#274): a list of
    [x_left, x_right, y_top, y_bottom] in pano fractions. ``x_left > x_right`` means the box
    wraps the 0/360 seam. Raises ValueError on anything else, so a malformed box never
    silently trains as background.

    >>> supervision_ignore_boxes({'supervision': {'mode': 'dense_ignore',
    ...                                           'ignore_boxes': [[0.9, 0.1, 0.5, 0.7]]}})
    [(0.9, 0.1, 0.5, 0.7)]
    """
    raw = (data.get('supervision') or {}).get('ignore_boxes', [])
    if not isinstance(raw, list):
        raise ValueError(f"supervision.ignore_boxes must be a list, got {raw!r}")
    out = []
    for b in raw:
        if not (isinstance(b, (list, tuple)) and len(b) == 4
                and all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in b)
                and b[2] <= b[3]):
            raise ValueError(f"supervision.ignore_boxes entry must be [x_left, x_right, y_top, "
                             f"y_bottom] in [0, 1] with y_top <= y_bottom, got {b!r}")
        out.append(tuple(float(v) for v in b))
    return out


#: A verified negative must sit at least this far from every positive (#274 hard negatives), in the
#: scorer's matcher units: x in pano widths (seam-wrapped), y in pano heights counted half. It is
#: the crosswalk scorer's match radius, so a negative never sits where a detection would match a label.
NEGATIVE_MIN_DIST = 0.05


def supervision_negative_points(data, points_normalized):
    """``supervision.negative_points`` of a pano (#274 hard negatives): [x, y] spots a human
    verified are NOT the label type, as a list of (x, y). Valid in every supervision mode; each
    trains as background in its own disc (``add_negative_weight``). Raises ValueError on a
    malformed list or on a negative within NEGATIVE_MIN_DIST of a positive -- a negative on a
    labelled crosswalk means the label builder and the verdicts disagree.

    >>> supervision_negative_points({'supervision': {'mode': 'sparse',
    ...                              'negative_points': [[0.2, 0.6]]}}, [(0.5, 0.6)])
    [(0.2, 0.6)]
    """
    sup = data.get('supervision') or {}
    neg = _point_list(sup.get('negative_points', []), 'supervision.negative_points')
    for nx, ny in neg:
        for px, py in points_normalized:
            dx = abs(nx - px)
            if math.hypot(min(dx, 1.0 - dx), (ny - py) / 2) < NEGATIVE_MIN_DIST:
                raise ValueError(f"supervision.negative_points ({nx}, {ny}) is within "
                                 f"{NEGATIVE_MIN_DIST} of positive ({px}, {py})")
    return neg


def add_negative_weight(weight, points_normalized, negative_points, heatmap_shape=(512, 1024),
                        sigma=10.0):
    """Turn on the loss inside each verified negative's disc (radius ceil(3*sigma) heatmap px):
    the target there is 0, so the pano teaches "not this" at that spot even where its mode would
    not (a sparse pano's background, an ignore point or box). A pixel nearer a positive than every
    negative keeps its weight -- positives win ties, as for ignore points. Discs do not wrap the
    seam, as in the target. Returns a new (1, H, W) float32 tensor.

    >>> import torch
    >>> w = add_negative_weight(torch.zeros(1, 512, 1024), [], [(0.5, 0.5)])
    >>> int(w[0, 256, 512]), int(w[0, 256, 560]), int(w.sum())
    (1, 0, 2821)
    """
    radius = int(math.ceil(3 * sigma))
    d_neg = _nearest_dist_sq(negative_points, heatmap_shape, radius)
    d_pos = _nearest_dist_sq(points_normalized, heatmap_shape, radius)
    on = (d_neg <= radius * radius) & (d_neg < d_pos)
    return torch.maximum(weight, torch.from_numpy(on.astype(np.float32)).unsqueeze(0))


def generate_dense_ignore_weight(points_normalized, heatmap_shape=(512, 1024), sigma=10.0,
                                 ignore_points=(), ignore_boxes=()):
    """Loss-weight map for a 'dense_ignore' pano (#274), shape (1, H, W), float32.

    1 everywhere (the pano teaches background, as a dense pano does) except:
      * inside an ignore point's disc (radius ceil(3*sigma) heatmap px), a pixel strictly
        nearer that ignore point than every positive gets 0 -- ``generate_weight_from_points``'
        tie rule, so an ignore point beside a positive never erases the positive's peak;
      * inside an ignore box, every pixel outside all positives' discs gets 0. Boxes may wrap
        the seam (x_left > x_right); the positives' discs do not wrap, as in the target.
    With no ignore points or boxes this is all ones, i.e. exactly a dense pano.
    """
    heatmap_h, heatmap_w = heatmap_shape
    radius = int(math.ceil(3 * sigma))
    weight = np.ones(heatmap_shape, dtype=bool)
    d_pos = _nearest_dist_sq(points_normalized, heatmap_shape, radius)
    if ignore_points:
        d_ign = _nearest_dist_sq(ignore_points, heatmap_shape, radius)
        weight &= ~((d_ign <= radius * radius) & (d_ign < d_pos))
    if ignore_boxes:
        boxed = np.zeros(heatmap_shape, dtype=bool)
        for xl, xr, yt, yb in ignore_boxes:
            r0 = max(0, int(math.floor(yt * heatmap_h)))
            r1 = min(heatmap_h, int(math.ceil(yb * heatmap_h)) + 1)
            c0 = max(0, int(math.floor(xl * heatmap_w)))
            c1 = min(heatmap_w, int(math.ceil(xr * heatmap_w)) + 1)
            if xl <= xr:
                boxed[r0:r1, c0:c1] = True
            else:
                boxed[r0:r1, c0:] = True
                boxed[r0:r1, :c1] = True
        weight &= ~(boxed & (d_pos > radius * radius))
    return torch.from_numpy(weight.astype(np.float32)).unsqueeze(0)


def _nearest_dist_sq(points_normalized, heatmap_shape, radius):
    """Per pixel, the squared distance to the nearest point within ``radius`` (else a
    sentinel above radius^2), with the target's rounding, clamping and no seam wrap."""
    heatmap_h, heatmap_w = heatmap_shape
    far = (radius + 1) ** 2
    d = np.full(heatmap_shape, far, dtype=np.int64)
    for p_norm in points_normalized:
        cx = max(0, min(int(round(p_norm[0] * heatmap_w)), heatmap_w - 1))
        cy = max(0, min(int(round(p_norm[1] * heatmap_h)), heatmap_h - 1))
        y_min, y_max = max(0, cy - radius), min(heatmap_h, cy + radius + 1)
        x_min, x_max = max(0, cx - radius), min(heatmap_w, cx + radius + 1)
        yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
        window = d[y_min:y_max, x_min:x_max]               # a view: writes land in d
        np.minimum(window, (yy - cy) ** 2 + (xx - cx) ** 2, out=window)
    return d


def generate_weight_from_points(points_normalized, heatmap_shape=(512, 1024), sigma=10.0,
                                ignore_points=()):
    """Loss-weight map for a sparse pano (#263), shape (1, H, W), float32.

    1 inside a disc of radius ceil(3*sigma) heatmap pixels around each positive, 0
    elsewhere. The centre is rounded and clamped exactly as ``generate_heatmap_from_points``
    does, and the disc is clipped at the image edge with **no wrap across the 0/360 seam**
    -- the same as the target. So the weight covers the target's support (bar the square
    window's corners, where the Gaussian is below exp(-4.5) = 0.011), and a point mirrored
    by the horizontal flip gets a mirrored disc, because both maps are built from one point
    list.

    ``ignore_points`` (the pano's unverified detections) carve their own discs out of the
    positives' discs: inside a positive's disc, a pixel strictly nearer an ignore point than
    every positive gets weight 0. Positives win ties, and a pixel nearer its positive keeps
    weight 1, so an ignore point next to a positive never erases that positive's peak. With
    no ignore points this is exactly the union of the positives' discs.
    """
    radius = int(math.ceil(3 * sigma))
    d_pos = _nearest_dist_sq(points_normalized, heatmap_shape, radius)
    weight = d_pos <= radius * radius
    if ignore_points:
        d_ign = _nearest_dist_sq(ignore_points, heatmap_shape, radius)
        weight &= ~((d_ign <= radius * radius) & (d_ign < d_pos))
    return torch.from_numpy(weight.astype(np.float32)).unsqueeze(0)


def masked_mse(outputs, target, weight, norm='pixels'):
    """The ``--loss-mask`` loss (#263): sum(w * (out - target)^2), divided by the pixel
    count (``norm='pixels'``, the default) or by sum(w) (``norm='weight'``).

    train.py runs one pano per rank per micro-batch, so either way the normalization is
    per pano. 'pixels' gives a sparse positive exactly the gradient a dense pano's positive
    gets; 'weight' multiplies it by about 186/k (see MASK_NORMS). With ``w`` all ones both
    equal ``nn.MSELoss()`` (the mean), up to float summation order.

    ``outputs.float()`` because under autocast the model emits fp16; ``nn.MSELoss`` is on
    autocast's fp32 list, so this matches what the unmasked path computes in. A batch with
    every pixel masked is loss 0 under both norms, never NaN.
    """
    total = ((outputs.float() - target) ** 2 * weight).sum()
    if norm == 'pixels':
        return total / weight.numel()
    if norm == 'weight':
        return total / weight.sum().clamp(min=1)
    raise ValueError(f"mask norm must be one of {MASK_NORMS}, got {norm!r}")


def mask_checkpoint_fields(loss_mask, mask_norm):
    """What latest_checkpoint.pth records about the objective (#263). Empty with the mask
    off, so a published-recipe checkpoint carries exactly the keys it always has."""
    return {'loss_mask': True, 'mask_norm': mask_norm} if loss_mask else {}


def check_resume_objective(checkpoint, loss_mask, mask_norm, path='latest_checkpoint.pth'):
    """Refuse to resume a run under a different objective (#263). A requeue that toggled
    --loss-mask or --mask-norm would mix two losses in one run, and best_val_loss would then
    compare different quantities. A checkpoint without the keys was written with the mask off."""
    saved = (checkpoint.get('loss_mask', False), checkpoint.get('mask_norm'))
    now = (bool(loss_mask), mask_norm if loss_mask else None)
    if saved != now:
        raise SystemExit(f"{path} was written with loss_mask={saved[0]}, mask_norm={saved[1]}; "
                         f"this run has loss_mask={now[0]}, mask_norm={now[1]}. Resume with "
                         f"the original flags, or start a fresh run directory.")


def yaw_shift_cells(seed, epoch, idx, heatmap_width):
    """Shift, in heatmap columns, for one sample: uniform on [0, heatmap_width), a pure
    function of (seed, epoch, idx), drawn from its own generator (never the global ``random``).

    >>> yaw_shift_cells(1, 0, 7, 1024) == yaw_shift_cells(1, 0, 7, 1024)
    True
    >>> 0 <= yaw_shift_cells(1, 3, 99, 1024) < 1024
    True
    """
    return random.Random(f"yaw:{seed}:{epoch}:{idx}").randrange(heatmap_width)


def roll_yaw(tensors, cells):
    """Roll each (C, H, W) tensor right along x by ``cells`` heatmap columns, scaled to its
    own width (the image is 4x the heatmap), so every map moves by the same yaw angle.

    >>> import torch
    >>> img, hm = torch.arange(8.).view(1, 1, 8), torch.arange(2.).view(1, 1, 2)
    >>> [t.flatten().tolist() for t in roll_yaw((img, hm), 1)]
    [[4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 2.0, 3.0], [1.0, 0.0]]
    """
    ref = tensors[1].shape[-1]
    out = []
    for t in tensors:
        w = t.shape[-1]
        if w % ref:
            raise ValueError(f"width {w} is not a multiple of the heatmap width {ref}")
        out.append(torch.roll(t, shifts=cells * (w // ref), dims=-1))
    return tuple(out)


class EquiHeatmapDataset(Dataset):
    def __init__(self, root_dir, split, target_heatmap_shape=(512, 1024),
                 transform_input=None, points_to_heatmap_transform_fn=None,
                 apply_horizontal_flip=True, augment=None, loss_mask=False,
                 yaw_shift_seed=None):
        self.root_dir = root_dir
        self.split = split
        self.split_dir = os.path.join(self.root_dir, self.split)
        self.target_heatmap_shape = target_heatmap_shape
        
        self.transform_input = transform_input
        self.points_to_heatmap_transform_fn = points_to_heatmap_transform_fn
        self.apply_horizontal_flip = apply_horizontal_flip
        # #82: an rampnet.augment.Augmenter, or None. None (the default) leaves
        # __getitem__ exactly as published. aug_epoch is set by the training loop before
        # each epoch's DataLoader iterator is created, so workers see the right epoch.
        self.augment = augment
        self.aug_epoch = 0
        # #263: when True, __getitem__ returns (image, heatmap, weight) -- see
        # generate_weight_from_points. False (the default) returns the published 2-tuple.
        self.loss_mask = loss_mask
        # Yaw shift: None (the default) leaves __getitem__ as before; an int seeds the
        # per-sample shift draw (see yaw_shift_cells).
        self.yaw_shift_seed = yaw_shift_seed

        self.image_paths = []
        self.json_paths = []

        if not os.path.isdir(self.split_dir):
            if rank == 0: print(f"Error: Split directory not found: {self.split_dir}")
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        all_files_in_split = sorted(os.listdir(self.split_dir))
        
        for filename in all_files_in_split:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                base_name, _ = os.path.splitext(filename)
                
                json_filename = base_name + '.json'
                json_full_path = os.path.join(self.split_dir, json_filename)

                if os.path.exists(json_full_path):
                    self.image_paths.append(os.path.join(self.split_dir, filename))
                    self.json_paths.append(json_full_path)
        
        if rank == 0:
            print(f"Initialized EquiHeatmapDataset for split '{self.split}' with {len(self.image_paths)} samples. Horizontal flip: {self.apply_horizontal_flip}")
            if len(self.image_paths) == 0:
                print(f"Warning: No image/JSON pairs found in {self.split_dir}. Check dataset structure and paths.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if idx >= len(self.image_paths):
            if rank == 0: print(f"Warning: Index {idx} out of bounds for dataset size {len(self.image_paths)}.")
            dummy_img_size = (2048, 4096) 
            dummy_img = torch.zeros((3, dummy_img_size[0], dummy_img_size[1])) 
            dummy_heatmap = torch.zeros((1, self.target_heatmap_shape[0], self.target_heatmap_shape[1]))
            if self.loss_mask:
                # #263: a dummy sample must teach nothing, so its weight is all zero.
                return dummy_img, dummy_heatmap, torch.zeros_like(dummy_heatmap)
            return dummy_img, dummy_heatmap

        input_path = self.image_paths[idx]
        json_path = self.json_paths[idx]

        try:
            image = Image.open(input_path).convert('RGB')
        except Exception as e:
            if rank == 0: print(f"Error loading image {input_path}: {e}. Returning dummy.")
            dummy_img_size = (2048, 4096) 
            dummy_img = torch.zeros((3, dummy_img_size[0], dummy_img_size[1])) 
            if self.transform_input:
                try:
                    
                    pil_dummy = Image.new('RGB', (dummy_img_size[1], dummy_img_size[0])) 
                    dummy_img = self.transform_input(pil_dummy)
                except: pass
            dummy_heatmap = torch.zeros((1, self.target_heatmap_shape[0], self.target_heatmap_shape[1]))
            if self.loss_mask:
                return dummy_img, dummy_heatmap, torch.zeros_like(dummy_heatmap)
            return dummy_img, dummy_heatmap

        points_normalized = []
        data = None
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            points_normalized_raw = data.get("curb_ramp_points_normalized", [])
            
            
            points_normalized = [p for p in points_normalized_raw 
                                 if isinstance(p, (list, tuple)) and len(p) == 2 and
                                 isinstance(p[0], (int, float)) and isinstance(p[1], (int, float))]
            
            if len(points_normalized) != len(points_normalized_raw) and rank == 0:
                 print(f"Warning: Malformed or incomplete points found in {json_path}. Raw: {points_normalized_raw}, Filtered: {points_normalized}")

        except Exception as e:
            if rank == 0: print(f"Error loading or parsing JSON {json_path}: {e}. Using empty points list.")
            points_normalized = []

        # #263. Decided before the flip, which moves points but never changes the mode.
        if self.loss_mask:
            # An unreadable JSON is 'unknown' (weight all zero), not dense-and-empty: with
            # sparse panos in the pool, dense-empty would teach "no ramp" over the whole pano.
            if isinstance(data, dict):
                mode, ignore_points = supervision_mode(data, points_normalized)
            else:
                mode, ignore_points = 'unknown', []
            # #274: boxes are read only for 'dense_ignore' panos, so no other path calls this.
            ignore_boxes = supervision_ignore_boxes(data) if mode == 'dense_ignore' else []
            # #274 hard negatives: read only when the JSON lists them, so no other path calls this.
            has_neg = isinstance(data, dict) and bool((data.get('supervision') or {}).get('negative_points'))
            negative_points = supervision_negative_points(data, points_normalized) if has_neg else []
        elif isinstance(data, dict) and 'supervision' in data:
            raise ValueError(f"{json_path} carries a 'supervision' block (#263) but "
                             f"--loss-mask is off, so it would train as a dense pano. Pass "
                             f"--loss-mask, or remove sparse panos from {self.split_dir}.")

        if self.apply_horizontal_flip and random.random() < 0.5:
            image = F.hflip(image)
            flipped_points = []
            for x_norm, y_norm in points_normalized:
                flipped_points.append((1.0 - x_norm, y_norm))
            points_normalized = flipped_points
            if self.loss_mask:
                # #263: the unverified detections mirror with the positives.
                ignore_points = [(1.0 - x_norm, y_norm) for x_norm, y_norm in ignore_points]
                # #274: a box mirrors with its edges swapped (a seam-wrapping box stays wrapping).
                ignore_boxes = [(1.0 - xr, 1.0 - xl, yt, yb) for xl, xr, yt, yb in ignore_boxes]
                negative_points = [(1.0 - x_norm, y_norm) for x_norm, y_norm in negative_points]

        if self.augment is not None:
            # Pixel-wise only, so the points are untouched. Draws come from the
            # augmenter's own (seed, epoch, idx) generator, never from `random`, so the
            # flip above sees the same stream whether or not augmentation is on.
            image = self.augment(image, idx, self.aug_epoch)

        if self.transform_input:
            image = self.transform_input(image)

        if self.points_to_heatmap_transform_fn:
            heatmap = self.points_to_heatmap_transform_fn(points_normalized, 
                                                          heatmap_shape=self.target_heatmap_shape)
        else:
            heatmap = torch.zeros((1, self.target_heatmap_shape[0], self.target_heatmap_shape[1]))
            if rank == 0 and len(points_normalized) > 0 :
                 print(f"Warning: points_to_heatmap_transform_fn not provided, but points found for {json_path}. Generating zero heatmap.")

        if self.loss_mask:
            # Built from the same (possibly flipped) point list as the heatmap above.
            if mode == 'sparse':
                weight = generate_weight_from_points(points_normalized,
                                                     heatmap_shape=self.target_heatmap_shape,
                                                     ignore_points=ignore_points)
            elif mode == 'dense_ignore':
                weight = generate_dense_ignore_weight(points_normalized,
                                                      heatmap_shape=self.target_heatmap_shape,
                                                      ignore_points=ignore_points,
                                                      ignore_boxes=ignore_boxes)
            elif mode == 'unknown':
                weight = torch.zeros_like(heatmap)
            else:                                           # dense, verified_empty
                weight = torch.ones_like(heatmap)
            if negative_points and mode != 'unknown':
                weight = add_negative_weight(weight, points_normalized, negative_points,
                                             heatmap_shape=self.target_heatmap_shape)
            if self.yaw_shift_seed is not None:
                image, heatmap, weight = roll_yaw(
                    (image, heatmap, weight),
                    yaw_shift_cells(self.yaw_shift_seed, self.aug_epoch, idx, heatmap.shape[-1]))
            return image, heatmap, weight

        if self.yaw_shift_seed is not None:
            image, heatmap = roll_yaw(
                (image, heatmap),
                yaw_shift_cells(self.yaw_shift_seed, self.aug_epoch, idx, heatmap.shape[-1]))
        return image, heatmap

heatmap_output_shape = (512, 1024) 

input_transform = transforms.Compose([
    transforms.Resize((2048, 4096)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

points_to_heatmap_fn = generate_heatmap_from_points 

train_dataset = EquiHeatmapDataset(
    root_dir=new_root_dir,
    split='train',
    target_heatmap_shape=heatmap_output_shape,
    transform_input=input_transform,
    points_to_heatmap_transform_fn=points_to_heatmap_fn,
    apply_horizontal_flip=True,
    augment=A.Augmenter(args.aug_specs, args.seed) if args.aug_specs else None,
    loss_mask=args.loss_mask,
    yaw_shift_seed=args.seed if args.yaw_shift else None
)

val_dataset = EquiHeatmapDataset(
    root_dir=new_root_dir,
    split='val',
    target_heatmap_shape=heatmap_output_shape,
    transform_input=input_transform,
    points_to_heatmap_transform_fn=points_to_heatmap_fn,
    apply_horizontal_flip=False,
    loss_mask=args.loss_mask
)

if len(train_dataset) == 0:
    if rank == 0: print("Error: Training dataset is empty. Exiting.")
    cleanup_distributed()
    exit()
if len(val_dataset) == 0 and rank == 0:
    print("Warning: Validation dataset is empty.")

# DistributedSampler has its OWN seed (default 0) and derives the shuffle from
# seed + epoch in set_epoch(), so it is independent of torch.manual_seed above. Every
# published run therefore paired manual_seed(42) with sampler seed 0, and
# sampler_seed_for() preserves that pairing exactly at the default: passing --seed 42
# gives those runs' initialization AND their data order, while any other --seed moves
# the data order too. Not bit-identical, and no claim to be: cuDNN autotuning, AMP loss
# scaling and DDP allreduce ordering are not seeded and torch.use_deterministic_algorithms
# is not set. What is preserved is every source of randomness this script controls.
#
# Both halves have to move together. A sweep that varied initialization but reused one
# data order would understate the true run-to-run spread -- and would do it silently,
# since nothing in the logs distinguishes the two.
train_sampler = ResumeSkipSampler(
    DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True,
                       seed=sampler_seed_for(args.seed)),
    multiple=args.grad_accum if args.trim_epoch_to_accum else 1)
val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False) if len(val_dataset) > 0 else None

train_loader = DataLoader(train_dataset, batch_size=1, sampler=train_sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=1, sampler=val_sampler, num_workers=4, pin_memory=True) if val_sampler else None

model = KeypointModel(heatmap_size=heatmap_output_shape, pretrained_backbone=True).cuda(local_rank)
if world_size > 1:
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=args.lr)
scaler = torch.cuda.amp.GradScaler()

num_epochs = args.epochs
# The cosine's horizon. epoch_length is per-rank and drop_last=True, so this is the
# same 9,378 steps per epoch the paper run and Run A took at world size 16 -- the decay
# is defined over the whole run, not per epoch. Read off the sampler's FULL length
# rather than len(train_loader), which shrinks on the epoch a resume lands in: the
# horizon a resumed run decays over has to be the one it started with.
total_train_steps = num_epochs * train_sampler.epoch_length
# #82 screen: --max-steps counts OPTIMIZER steps; everything else here counts micro-batches
# (one micro-batch per rank per loader iteration), which is what global_step has always
# counted. With --grad-accum 1 the two are the same thing, as in the recipe.
max_micro_steps = args.max_steps * args.grad_accum if args.max_steps else None
if max_micro_steps is not None:
    total_train_steps = min(total_train_steps, max_micro_steps)
# Accumulation groups are aligned on global_step, and an epoch's per-rank length need not
# be a multiple of --grad-accum, so a group could straddle an epoch boundary. The #82
# screen stays inside epoch 1. A multi-epoch run (#274: 1,000 steps over a 3,601-pano
# train split, ~4.4 epochs) is safe exactly when the per-rank epoch length is a multiple
# of --grad-accum: every epoch then starts on a group boundary, since global_step only
# ever advances by whole epochs between them (and checkpoints land on group boundaries,
# checked above). Anything else is refused rather than handled.
if args.grad_accum > 1 and (max_micro_steps is None
                            or (max_micro_steps > train_sampler.epoch_length
                                and train_sampler.epoch_length % args.grad_accum)):
    if rank == 0:
        print(f"Error: --grad-accum {args.grad_accum} is only supported for a --max-steps run "
              f"that ends inside the first epoch, or whose per-rank epoch length is a "
              f"multiple of it ({train_sampler.epoch_length} micro-batches per rank at "
              f"world size {world_size}).")
    cleanup_distributed()
    raise SystemExit(2)

if rank == 0:
    os.makedirs("peek_training", exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(log_dir='runs/experiment_1')
    print(f"Preset: {args.preset}, lr: {args.lr}, epochs: {args.epochs}, data root: {new_root_dir}")
    # Both seeds in the log, always. A seed sweep whose arms cannot be told apart from
    # their own logs is not reproducible, and the sampler half is the one that is easy
    # to leave unset without noticing.
    print(f"Seed: {args.seed} (sampler seed: {sampler_seed_for(args.seed)}), "
          f"checkpoint dir: {args.checkpoint_dir}")
    print(f"Augmentation (#82): {A.Augmenter(args.aug_specs, args.seed).describe()}; "
          f"grad accum: {args.grad_accum} (global batch {world_size * args.grad_accum}); "
          f"max optimizer steps: {args.max_steps if args.max_steps else 'none (full epochs)'}")
    print(f"LR schedule: {args.lr_schedule}"
          + (f" -> {args.lr * args.lr_final_frac:.3g} over {total_train_steps} steps"
             if args.lr_schedule != 'constant' else " (no decay, as in the paper)"))
    print(f"Loss mask (#263): "
          + (f"ON, mask norm '{args.mask_norm}' -- masked MSE, sum(w*(out-target)^2) / "
             + ("pixel count" if args.mask_norm == 'pixels' else "sum(w)")
             + "; sparse panos train only inside 3-sigma discs of their positives"
             if args.loss_mask else "off (nn.MSELoss, the published recipe)"))
    print(f"Yaw shift: {'ON (random circular roll of image, target and weight)' if args.yaw_shift else 'off'}")

else:
    writer = None

checkpoint_interval_steps = args.checkpoint_interval_steps
start_epoch = 0
global_step = 0
batch_idx_in_epoch = 0
best_val_loss = float('inf')
checkpoint_file = "latest_checkpoint.pth"
# #263: {} with the mask off, so the published checkpoints keep exactly their keys.
MASK_STATE = mask_checkpoint_fields(args.loss_mask, args.mask_norm)
if args.yaw_shift:
    # Only when on, so checkpoints without it keep exactly their keys.
    MASK_STATE['yaw_shift'] = True

if args.init_weights:
    if os.path.exists(checkpoint_file):
        # A resume file means this run was interrupted mid-training; restoring
        # it (weights + optimizer + step) must win, otherwise a stale
        # latest_checkpoint.pth would silently defeat the warm start.
        if rank == 0:
            print(f"Ignoring --init-weights {args.init_weights}: resume checkpoint "
                  f"{checkpoint_file} exists and takes precedence.")
    else:
        model_to_init = model.module if isinstance(model, DDP) else model
        load_checkpoint(model_to_init, args.init_weights, map_location='cpu')
        if rank == 0:
            print(f"Warm-started model weights from {args.init_weights}")

if os.path.exists(checkpoint_file):
    checkpoint = torch.load(checkpoint_file, map_location='cpu')
    check_resume_objective(checkpoint, args.loss_mask, args.mask_norm, checkpoint_file)
    if bool(checkpoint.get('yaw_shift', False)) != args.yaw_shift:
        raise SystemExit(f"{checkpoint_file} was written with yaw_shift="
                         f"{bool(checkpoint.get('yaw_shift', False))}; this run has "
                         f"yaw_shift={args.yaw_shift}. Resume with the same flag.")
    model_to_load = model.module if isinstance(model, DDP) else model
    model_to_load.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if 'scaler_state_dict' in checkpoint and scaler is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    start_epoch = checkpoint['epoch']
    global_step = checkpoint['global_step']
    batch_idx_in_epoch = checkpoint.get('batch_idx_in_epoch', 0)
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    
    if rank == 0:
        print(f"Resumed training from epoch {start_epoch}, global_step {global_step}, batch_idx {batch_idx_in_epoch}")

if world_size > 1:
    states = torch.tensor([start_epoch, global_step, batch_idx_in_epoch, best_val_loss], dtype=torch.float64).cuda(local_rank)
    dist.broadcast(states, src=0)
    start_epoch = int(states[0].item())
    global_step = int(states[1].item())
    batch_idx_in_epoch = int(states[2].item())
    best_val_loss = states[3].item()
    dist.barrier()

# Already past --max-steps (a requeue after the final save): nothing left to train.
stop_training = max_micro_steps is not None and global_step >= max_micro_steps
if stop_training and rank == 0:
    print(f"global_step {global_step} >= --max-steps x --grad-accum = {max_micro_steps}: "
          f"nothing to do")


def save_final(step):
    """#82 --max-steps exit: the model alone (the format best_model.pth has, so every
    scorer loads it), then latest_checkpoint.pth, in that order -- a preemption between
    the two leaves a resume file that still points before the end, never a finished
    resume file without its final weights."""
    state = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    final_path = os.path.join(args.checkpoint_dir, f"final_step_{step // args.grad_accum}.pth")
    torch.save(state, final_path)
    print(f"Saved final model ({step // args.grad_accum} optimizer steps, {step} "
          f"micro-batches) to {final_path}")
    torch.save({**MASK_STATE,
        'epoch': epoch,
        'global_step': step,
        'batch_idx_in_epoch': resume_offset + i + 1,
        'model_state_dict': state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'best_val_loss': best_val_loss
    }, checkpoint_file)
    print(f"Saved latest checkpoint at step {step} (final)")


def unnormalize(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)
    return img_tensor.mul(std).add(mean)


for epoch in range(start_epoch, num_epochs):
    if stop_training:
        break
    if world_size > 1:
        train_sampler.set_epoch(epoch)
    # #82: the augmentation generator is keyed on (seed, epoch, sample index). Set before
    # enumerate(train_loader) creates the workers, which copy the dataset at that point.
    train_dataset.aug_epoch = epoch
    
    model.train()
    
    
    
    # Batches this epoch already did before the interruption. The sampler drops their
    # INDICES, so the DataLoader never reads them back off disk -- see ResumeSkipSampler.
    # Every rank has the same value (it is broadcast above), so DDP stays in lockstep.
    resume_offset = batch_idx_in_epoch if epoch == start_epoch else 0
    train_sampler.skip = resume_offset

    if rank == 0:
        progress_bar = tqdm(desc=f"Epoch {epoch+1}/{num_epochs}",
                            total=train_sampler.epoch_length,
                            initial=resume_offset)


    # #263: masked-pixel tally for this epoch, on this rank's shard. Kept as tensors and
    # read once at the end, so it adds no per-step device sync.
    mask_px_zero, mask_px_total = 0, 0

    for i, (images, target_heatmaps, *weights) in enumerate(train_loader):
        # `i` counts batches actually processed this epoch; the skipped ones are gone
        # from the sampler, so the position within the epoch is resume_offset + i.
        #
        # Absolute, 0-based index of the step about to be taken. Reconstructed from
        # the checkpointed global_step, so it is correct on the first launch and after
        # any number of requeues -- see lr_at_step for why the schedule reads this
        # rather than keeping state of its own.
        iter_in_epoch = i
        step_index = global_step + iter_in_epoch
        current_lr = lr_at_step(step_index, total_train_steps, args.lr,
                                args.lr_schedule, args.lr_final_frac)
        if args.lr_schedule != 'constant':
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

        images = images.cuda(local_rank, non_blocking=True)
        target_heatmaps = target_heatmaps.cuda(local_rank, non_blocking=True)
        if args.loss_mask:
            weights = weights[0].cuda(local_rank, non_blocking=True)
            mask_px_zero = mask_px_zero + (weights == 0).sum()
            mask_px_total += weights.numel()

        # Gradient accumulation (#82). With --grad-accum 1 (the recipe) micro_pos is
        # always 0 and is_step always True: zero_grad, forward, backward on the unscaled
        # loss, step, update -- exactly the published sequence.
        accum = args.grad_accum
        micro_pos = step_index % accum
        is_step = micro_pos == accum - 1
        if micro_pos == 0:
            optimizer.zero_grad(set_to_none=True)

        # Skip DDP's gradient all-reduce on micro-batches that do not end a group.
        sync_ctx = (model.no_sync() if (accum > 1 and not is_step and isinstance(model, DDP))
                    else contextlib.nullcontext())
        with sync_ctx:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                if args.loss_mask:
                    loss = masked_mse(outputs, target_heatmaps, weights, args.mask_norm)
                else:
                    loss = criterion(outputs, target_heatmaps)
            scaler.scale(loss / accum if accum > 1 else loss).backward()
        if is_step:
            scaler.step(optimizer)
            scaler.update()

        
        
        
        
        
        current_total_step = step_index + 1

        if rank == 0:
            writer.add_scalar('Loss/train_step', loss.item(), current_total_step)
            # Logged every step so the schedule that was ACTUALLY applied is
            # recoverable from the committed events afterwards. A sawtooth from a
            # mis-resumed scheduler is invisible in the loss curve and obvious here.
            writer.add_scalar('LR', current_lr, current_total_step)
            progress_bar.set_postfix(loss=loss.item(), step=current_total_step)
            progress_bar.update(1) 

            if periodic_save_due(current_total_step, checkpoint_interval_steps, max_micro_steps):
                model_state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                torch.save({**MASK_STATE,
                    'epoch': epoch, 
                    'global_step': current_total_step,
                    'batch_idx_in_epoch': resume_offset + i + 1,
                    'model_state_dict': model_state_to_save,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'best_val_loss': best_val_loss
                }, checkpoint_file)
                if rank == 0: print(f"Saved latest checkpoint at step {current_total_step}")

        if max_micro_steps is not None and current_total_step >= max_micro_steps:
            stop_training = True
            break

    if rank == 0 and isinstance(progress_bar, tqdm): 
        progress_bar.close()

    if args.loss_mask and rank == 0 and mask_px_total:
        # #263: the visible check on a misconfigured run. A sparse-only pool reads ~0.99;
        # a run whose sparse panos never arrived reads 0.0.
        masked_share = float(mask_px_zero) / mask_px_total
        print(f"Epoch {epoch+1}: masked pixel share {masked_share:.4f} over "
              f"{mask_px_total // (heatmap_output_shape[0] * heatmap_output_shape[1])} "
              f"rank-0 samples (#263 --loss-mask)")
        writer.add_scalar('Mask/masked_pixel_share', masked_share, step_index + 1)

    if stop_training:
        # --max-steps reached mid-epoch: save and leave without the validation pass
        # (42,875 val panos -- longer than the whole screen). Every rank reaches this at
        # the same step, since every rank counts the same steps.
        if rank == 0:
            save_final(current_total_step)
        break

    
    
    # len(train_loader) already excludes the skipped batches (ResumeSkipSampler.__len__),
    # so it IS the count processed this epoch -- no second subtraction.
    num_batches_processed_this_epoch = len(train_loader)
    global_step += num_batches_processed_this_epoch
    batch_idx_in_epoch = 0
    train_sampler.skip = 0

    
    if val_loader is not None:
        model.eval()
        val_loss_sum = 0.0
        num_val_samples = 0
        val_pbar_desc = f"Epoch {epoch+1} Validating"
        val_pbar = tqdm(val_loader, desc=val_pbar_desc, disable=(rank != 0)) if rank == 0 else val_loader

        with torch.no_grad():
            for images_val, target_heatmaps_val, *weights_val in val_pbar:
                images_val = images_val.cuda(local_rank, non_blocking=True)
                target_heatmaps_val = target_heatmaps_val.cuda(local_rank, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs_val = model(images_val)
                    if args.loss_mask:
                        w_val = weights_val[0].cuda(local_rank, non_blocking=True)
                        loss_val = masked_mse(outputs_val, target_heatmaps_val, w_val,
                                              args.mask_norm)
                    else:
                        loss_val = criterion(outputs_val, target_heatmaps_val)
                
                if args.loss_mask:
                    # #263: a sample with nothing to learn from (unreadable JSON or image)
                    # has loss 0 and must not count toward the mean. Batch size is 1.
                    n_val = int((w_val.flatten(1).sum(1) > 0).sum().item())
                    val_loss_sum += loss_val.item() * n_val
                    num_val_samples += n_val
                else:
                    val_loss_sum += loss_val.item() * images_val.size(0)
                    num_val_samples += images_val.size(0)

        if world_size > 1:
            val_loss_tensor = torch.tensor([val_loss_sum, num_val_samples], dtype=torch.float64).cuda(local_rank)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            total_val_loss_sum = val_loss_tensor[0].item()
            total_num_val_samples = val_loss_tensor[1].item()
        else:
            total_val_loss_sum = val_loss_sum
            total_num_val_samples = num_val_samples
            
        avg_val_loss = total_val_loss_sum / total_num_val_samples if total_num_val_samples > 0 else 0

        if rank == 0:
            print(f"Epoch {epoch+1} Validation Loss: {avg_val_loss:.4f}")
            writer.add_scalar('Loss/val_epoch', avg_val_loss, global_step)

            epoch_checkpoint_path = os.path.join(args.checkpoint_dir, f"epoch_{epoch+1}_step_{global_step}.pth")
            model_state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            torch.save({**MASK_STATE,
                'epoch': epoch + 1,
                'global_step': global_step,
                'batch_idx_in_epoch': 0,
                'model_state_dict': model_state_to_save,
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_val_loss': best_val_loss,
                'current_val_loss': avg_val_loss
            }, epoch_checkpoint_path)
            print(f"Saved epoch checkpoint to {epoch_checkpoint_path}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                print(f"New best validation loss: {best_val_loss:.4f}. Saving best_model.pth")
                torch.save(model_state_to_save, "best_model.pth")

            if len(val_dataset) > 0 and len(val_dataset.image_paths) > 0 :
                rand_idx = random.randint(0, len(val_dataset) - 1)
                image_vis, gt_heatmap_vis, *_ = val_dataset[rand_idx] 
                
                model.eval()
                with torch.no_grad(), torch.cuda.amp.autocast():
                    
                    
                    pred_heatmap_tensor = model(image_vis.unsqueeze(0).cuda(local_rank))
                pred_heatmap_np = pred_heatmap_tensor.cpu().numpy()[0, 0]

                img_unnorm = unnormalize(image_vis).clamp(0, 1).cpu()
                img_pil = transforms.ToPILImage()(img_unnorm)

                heatmap_normalized = (pred_heatmap_np - pred_heatmap_np.min()) / (pred_heatmap_np.max() - pred_heatmap_np.min() + 1e-8)
                
                fig_w, fig_h = img_pil.width / 100, img_pil.height / 100 
                fig, ax = plt.subplots(figsize=(fig_w if fig_w > 0 else 1, fig_h if fig_h > 0 else 1) , dpi=100)
                ax.imshow(heatmap_normalized, cmap='jet', interpolation='nearest', aspect='auto')
                ax.axis('off')
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                plt.close(fig)
                buf.seek(0)
                pil_heatmap_overlay = Image.open(buf).convert("RGBA")
                
                pil_heatmap_overlay = pil_heatmap_overlay.resize((img_pil.width, img_pil.height), Image.Resampling.NEAREST)
                
                alpha_data = np.array(pil_heatmap_overlay.convert("L")) 
                alpha_data = (alpha_data > 20) * 90 
                new_alpha = Image.fromarray(alpha_data.astype(np.uint8), mode='L')
                pil_heatmap_overlay.putalpha(new_alpha)
                
                img_pil.paste(pil_heatmap_overlay, (0, 0), pil_heatmap_overlay)

                visualization_path = f"peek_training/epoch_{epoch+1}_step_{global_step}.jpg"
                img_pil.save(visualization_path)
                print(f"Saved visualization to {visualization_path}")
            
            model_state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            torch.save({**MASK_STATE,
                'epoch': epoch + 1, 
                'global_step': global_step,
                'batch_idx_in_epoch': 0,
                'model_state_dict': model_state_to_save,
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_val_loss': best_val_loss
            }, checkpoint_file)
            if rank == 0: print(f"Saved latest checkpoint at end of epoch {epoch+1}")


if rank == 0 and writer is not None:
    writer.close()

cleanup_distributed()
print(f"Rank {rank} finished.")