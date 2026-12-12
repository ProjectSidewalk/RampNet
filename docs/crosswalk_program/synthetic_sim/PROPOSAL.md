# Synthetic data and simulation for the auto-labeler: a proposal

Draft 1, 2026-12-10. Written by Opus 5.5 (`claude-opus-5-5`) at Jon's request, for review by Gemini
Carbon (agy) before Jon decides. Nothing here has been run.

## 1. The question and the short answer

Jon asked whether we should synthesize a larger dataset, or use an AV-grade simulation system, for
training or fine-tuning the auto-labeler's detectors.

Short answer:

- **Not for detector training, yet.** We do not have evidence that labels or training data limit us,
  and the sim-to-real gap is widest on exactly the features we detect.
- **Yes for evaluation, in a cheap form:** a geometric, known-truth simulator of the
  detect → send → server-cluster chain, with no image rendering, built from real camera tracks and
  real OSM crossings. It answers the question that costs us most today (does a clustering or
  placement change help?) without a 25-intersection human count page per city.
- **First step for both:** an error breakdown of what already exists, to find out which part of the
  chain actually loses labels.

## 2. What we know (with sources)

Detector training data:

- RampNet (CurbRamp) was trained on about 214k auto-labeled GSV panoramas, the RampNet "Stage 1"
  dataset. It was bootstrapped from open-government curb-ramp points for NYC, Portland and Bend,
  plus a crop model pretrained on Project Sidewalk labels from 12 cities (`docs/design-review-2026-07.md`;
  arXiv:2508.09415). So a large synthesized-label dataset already exists, in the "auto-label real
  images" sense.
- Crosswalk is RampNet#274's `crosswalk_s4` checkpoint (`docs/architecture.md`). Its training set
  is not described in this repo.
- Project Sidewalk holds about 1.2M human labels across 49 city schemas (measured 2026-08-07).

Where step 4 (SidewalkWebpage#6117, crosswalk clustering) loses quality. All of this is measured on
real cities:

- The failures we measured are **split** crosswalks (labels in ≥2 server clusters), **lost**
  crosswalks (seen by detections, but no sent label matches) and **no clean group**. They come from
  the client grouping config (FROZEN) and the server's complete-linkage clustering, not from
  missed detections.
- Each fresh-city test needs a paint re-check and a 25-intersection count page done by Jon.
  That is the binding cost.

Measured noise terms a simulator can be fitted to:

- Pano position against OSM street centrelines. The metric floors near 1.75 m. Laurens: GSV 1.75 m,
  Mapillary SfM 3.73 m, raw 2.59 m (`docs/architecture.md`). Petersburg: cross-track median 1.62 m,
  p95 4.72 m, over 12,003 panos (`tracker_osm/partA_poscheck`).
- PS places far labels short. Crosswalk detections shallower than 5.625° below the horizon are
  dropped at send time (#192).
- The fusion raycast uses a camera height of 2.6 m by default. GSV depth heights read 6–16% below
  what the imagery implies. Rays beyond 25 m are dropped.
- The nadir rig mask (49° of dip) removes the vehicle, found on GoPro Max roof racks.
- The density of the tests so far is known: Richmond 0.43, Petersburg 0.67, Rio Linda 0.49,
  Juneau 0.55. That is the share of 20 m cells with ≥4 panos after 5 m thinning.

What we do **not** know:

- The split between detector misses, detector false positives, placement error and clustering error
  on the real test cities. No one has tabulated it.

## 3. Options

### A. Known-truth geometric simulator for clustering and placement (recommended)

**What it is.** A simulator in world coordinates, with no pixels.

- **Truth objects:** the OSM crossings of a real area, as crossing ways with their extent, plus
  crossing nodes. OSM is known to differ from painted reality, which is why the paint re-check
  exists. In the simulator that doesn't matter, because the OSM objects *are* the truth by
  construction.
- **Cameras:** real pano positions, headings and sequences from a real Mapillary or GSV scan. This
  keeps the real track geometry, density and per-sequence structure, and avoids inventing camera
  layouts.
- **Detections:** from each pano, each truth object within the visible range yields a detection with
  a probability that depends on range and angle. Its pixel position gets these errors:
  - heading error;
  - pixel noise;
  - camera-height error;
  - a per-sequence position offset drawn from the measured cross-track distribution;
  - the range-dependent short-placement bias.
  The gate and mask rules (5.625° range gate, 49° rig mask) are then applied as in production.
- **The chain:** the real code, not a re-implementation. That means the FROZEN grouping and
  `send_anchored`, then the server's complete linkage (`c.run_partition`).
- **Scoring:** split, lost, pair share and no clean group, computed against exact truth.

**Calibration gate. It must pass before any use.**

- Fit the detection probability and noise terms on Richmond and Teaneck only.
- Then predict Petersburg and St. Louis, which were not used for fitting: FROZEN's split, lost and
  pair share, plus each part A diagnostic we have real numbers for.
- The simulator passes if every predicted metric falls within a pre-registered tolerance of the
  real value. The tolerance, and the list of metrics, are for Jon to set. A suggestion: ±0.03 on
  pair share and ±0.02 on lost.
- A simulator that fails the gate is not used to rank anything.

**What it would be used for:**

1. Screening part B arms before spending a count page. An arm that loses in simulation at the real
   cities' densities is dropped. An arm that wins still goes to the fresh-city test unchanged. The
   simulator **never replaces** the real test; it only decides which arms are worth it.
2. Density sweeps: thin or duplicate the real tracks to map how each config degrades from 0.4 to
   0.8. Real cities give us only four points on that curve.
3. Sensitivity: which noise term, if halved, would remove most splits. That tells us whether
   placement work (e.g. reposition, camera height) or clustering work pays more.

**Cost.** A few days of Python, using the scripts in `tracker_osm/` and the repo's `geo.py`. No GPU,
no new data, no human time until the real test.

**Risks:**

- **Correlated real-world errors the model omits:** occlusion by parked cars and trees, the detector
  failing on particular paint styles, and SfM drift that is not a constant per sequence. These are
  the reason for the calibration gate, and for keeping the real test.
- **Fitting too closely to the four development cities.** The fit/predict split above guards
  against this. Fable's part B probes were already on development data, so they need the same
  labelling.
- **Overselling.** A simulator that matches the averages can still miss the tails. Report the
  error per crosswalk alongside the averages.

### B. Targeted generative augmentation for detector training (conditional)

Only if the error breakdown (section 4) shows that **detector misses or false positives on a
specific domain** dominate. Examples: a rig such as GoPro Max or Trimble MX7, a paint style, or a
season.

- **Method:** insert target objects into *real* panoramas of the target domain, by copy-paste with
  blending or by diffusion inpainting. This avoids rendering whole scenes. Alternatively,
  pseudo-label the target domain with multi-view agreement (`mined_precision.py`'s approach) and
  fine-tune.
- **Evaluation:** a held-out set of real panoramas from the target domain, chosen and frozen before
  training. The pass rule is set in advance (e.g. recall up by ≥X at equal precision at the
  operational tier), and the existing benchmark must not regress.
- **Cost:** GPU time on klone and a judged held-out set, which is human time.

### C. AV-grade simulation platforms (not recommended now)

Platforms such as CARLA, NVIDIA's Omniverse/Cosmos stack, Applied Intuition and Parallel Domain
(state as of my knowledge, mid-2026; check before deciding).

- **Against:**
  - Their asset libraries center on vehicles, pedestrians, lanes and signals. Curb ramps, tactile
    domes, worn paint and sidewalk surface faults are thin or missing, and those fine textures are
    exactly what our detectors learn.
  - We'd need equirectangular 360° rendering at 4096×2048. That's feasible (cube maps), but more
    engineering.
  - Licensing and compute costs.
- **What might change this:** world-model "transfer" tools that re-render a *real* panorama into
  another rig's look, or another season or weather, while keeping the labels. That is an
  augmentation path (option B), not a simulation one, and it would deserve a small pilot only if
  option B is triggered.

### D. Real-data alternatives that come first

- Validator-confirmed labels across the 49 cities.
- Multi-view mined positives (RampNet#158, `docs/mined-precision.md`).
- Active learning through the Project Sidewalk validation queue (`review_order.py`).

These cost less than synthesis and have no sim-to-real gap.

## 4. First step: an error breakdown (no new runs)

Using the existing count pages, the paint re-checks and the cluster-review GT (Vancouver), sort each
failure into exactly one category, decided before looking:

1. detector miss (no detection at or above the tier on any pano that sees the object);
2. detector false positive;
3. placement error (detections exist, but the projected point lands > X m from the object);
4. client grouping error (placed well, but FROZEN split or merged it);
5. server clustering error (FROZEN sent one group, but the server split it);
6. ground-truth error (OSM or the paint differs).

Report the counts per city and per rig. This decides between options A and B:

- if 3–5 dominate, build A;
- if 1–2 dominate on one domain, pilot B on that domain;
- if neither, neither.

## 5. Decisions for Jon

1. Approve the error breakdown (section 4) as the first step, and its six categories.
2. Approve building the option A simulator, and set its calibration tolerances.
3. Agree that option C is out of scope until option B is triggered.
