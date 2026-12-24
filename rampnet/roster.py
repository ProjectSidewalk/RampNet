"""The challenger roster: who is in the model comparison, since when, and how dense.

One table, ``ROSTER``, replaces three tuples that used to be kept in step by hand —
``CHALLENGERS``, ``SPARSE`` and ``DENSE`` — plus the per-provider default model ids
that were copied into four argument parsers. Adding a model to the benchmark is now
one entry here.

**Why this lives in the package rather than in an analysis script.** Both
``scripts/analysis/*`` and ``scripts/model_comparison/*`` need it, it must import
without torch so a fresh clone can score published detections on a laptop, and the
CPU-only test suite has to cover it. It follows the splits registry in
``scripts/analysis/miss_decomposition.py``, which eight scripts already import.

**The one thing in here that must not move: ``WITNESS_POOL_46``.** It is written out
literally rather than derived from ``ROSTER`` precisely so that adding a challenger
cannot touch it. See the comment on it.

These properties of an entry are worth stating because they are easy to get wrong:

* ``density`` is **evidence, not configuration** — it comes from the measured
  boxes-per-panorama in ``docs/model_comparison.md`` (sparse models emit 1-4, the
  open-vocabulary detectors 55-88). A new arm's density is unknown until it has been
  run, so it is ``None``, and ``density_of`` raises rather than guessing. The old code
  silently treated an unclassified model as dense.
* ``standing`` separates *scored in the roster tables* from *published but not scored*.
  A leg can be run, verified and committed long before its write-up lands
  (``gemini-3.7-flash``, #120); that is an omission of a write-up, not of a run, and
  the distinction is data here rather than prose in a doc.
* ``label`` is the resolved model id: the result-table row, and the key the detection
  cache is already written under. For nearly every provider it is derivable from the
  spec; ``LABEL_OVERRIDES`` covers the ones where it is not.
* ``pins`` is what makes a registered thing a **leg** rather than a model. A knob that
  enters the detection signature splits one model id into several sets of detections:
  ``claude-sonnet-5`` at effort ``low`` and at effort ``high`` are different runs with
  different cache keys and different results. Each is its own entry, and ``pins``
  names the knob it holds, as ``(("claude_effort", "high"),)``.

  **A pin is what the leg needs to REPRODUCE, which is a superset of what enters the
  signature.** ``claude_serving_path`` (#156) is the first pin that is not a
  signature key: a Fable leg must run against ``anthropic`` because Vertex gates that
  family, but the path does not change the detections and deliberately stays out of the
  cache key (see ``ClaudeDetector.signature``). Pinning it anyway is what keeps a
  bare ``claude:claude-fable-5-1`` from resolving to a Vertex run that 403s. Note the
  consequence for naming: ``published_as`` must spell out every pin's value, so such a
  leg is ``claude-fable-5-1-effort-low-anthropic``.
* ``published_as`` is the filename stem under ``benchmark/model_detections/``, and it
  defaults to ``label``. It exists because ``label`` cannot carry a pin: the label is
  baked into cache keys that were already paid for, so renaming it orphans the
  detections. The two came apart the first time a provider had a pin, and both legs
  wanted ``claude-sonnet-5__annapolis.json``, the second silently overwriting the
  first. **Once any leg of a model needs disambiguating, give every leg of that model
  the same treatment** — a directory where one file is bare and its sibling is
  qualified reads as though the bare one is the whole model. The one exception is a
  sibling pinned only on an **opt-in** knob, one whose default is ``None`` and which
  is absent from the signature unless set (``vistas_input_size``, #163): there the
  bare file genuinely is the model at its defaults and says so in its own signature,
  so it keeps its name. ``needs_qualified_name`` is the rule; ``pin_token`` spells a
  non-scalar pin (``1024x1024``) inside the qualified name.
* A **replicate** is not a leg. It is the same leg run again — same signature, same
  cache key — on another host or in another environment, kept so the published
  numbers can be shown to reproduce (or not). ``REPLICATES`` registers them, and
  they publish under ``benchmark/model_detections/replicates/<tag>/``.
* ``seed_of`` marks a **seed leg**: the same recipe as another leg, retrained from a
  different random seed. Unlike a replicate it is a different checkpoint, so it has its
  own detections and its own scores. It is published and registered like any leg, but it
  stays off the scoreboard (``scripts/analysis/scoreboard.py``), whose question is "which
  model is best" rather than "how much does one model vary between training runs". That
  second question has its own write-up, ``docs/seed_variance_51_135.md``. The value is
  the published name of the leg it replicates.
* ``study`` marks a **study leg**: an arm of a prompt or protocol study, published and
  registered so its numbers re-score on any clone, but scored in that study's own doc at
  that study's own operating point (a threshold selected on a dev split, say), not on
  the scoreboard, whose tables score every row at the class's raw operating point. The
  #276 Step 5 legs are the first: seven confidence-elicited arms of two models already on
  the board. Showing them as rows would give one model four rows and the board's "best
  challenger" would become the same model at an operating point its write-up does not
  use. Like a seed leg it is listed in the scoreboard JSON (``study_legs``) and named
  on the page, so nothing drops out silently. The value is the study doc's stem under
  ``docs/``.
"""
from collections import namedtuple
import os
import re


def slug(label):
    """Filesystem-safe model id.

    ``IDEA-Research/grounding-dino-base`` -> ``IDEA-Research__grounding-dino-base``.
    Defined here rather than in the exporter because the roster is what knows the set
    of published names, and the test that checks the directory against the registry
    must not import the exporter's dependencies to spell one filename.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "__", label)

#: One registered leg. ``spec`` is the ``compare.py --models`` token; ``pins`` are the
#: extra signature-entering settings it was run with, if any.
Challenger = namedtuple(
    "Challenger",
    "spec label provider density standing added note pins published_as seed_of study",
    defaults=((), None, None, None))

# --------------------------------------------------------------------------- #
# The registry
# --------------------------------------------------------------------------- #
#: Every model the benchmark knows about, scored or not, in results-table order.
#:
#: ``rampnet`` is a member: it is the row every other row is read against, and having
#: it here is what makes "8 models" and "7 challengers" the same statement rather than
#: the contradiction that sat in docs/model_comparison.md and docs/replication.md.
ROSTER = (
    Challenger(
        spec="rampnet", label="rampnet", provider="rampnet",
        density="sparse", standing=True, added="2026-07-22",
        note="The subject, not a challenger. Read from the bundle's records.jsonl at "
             "the deployed threshold, not from .model_cache — it carries no detector "
             "signature. 4.2 boxes/pano."),
    Challenger(
        spec="gemini:gemini-3.6-flash", label="gemini-3.6-flash", provider="gemini",
        density="sparse", standing=True, added="2026-07-22",
        note="Hosted chat VLM, boxes without scores, so one operating point."),
    Challenger(
        spec="gemini:gemini-3.1-pro-preview", label="gemini-3.1-pro-preview",
        provider="gemini", density="sparse", standing=True, added="2026-07-22",
        note="Strongest general model on most splits until claude-opus-5 (#122)."),
    Challenger(
        spec="qwen:Qwen/Qwen3-VL-8B-Instruct", label="Qwen/Qwen3-VL-8B-Instruct",
        provider="qwen", density="sparse", standing=True, added="2026-07-22",
        note="Open-weight chat VLM. Outranks its own 32B on four splits — the "
             "benchmark's only ranking inversion; see the 32B-caution mechanism."),
    Challenger(
        spec="qwen:Qwen/Qwen3-VL-32B-Instruct", label="Qwen/Qwen3-VL-32B-Instruct",
        provider="qwen", density="sparse", standing=True, added="2026-07-22",
        note="Scaling flipped the failure mode instead of fixing it: it stops firing."),
    Challenger(
        spec="molmo:allenai/Molmo2-8B", label="allenai/Molmo2-8B", provider="molmo",
        density="sparse", standing=True, added="2026-07-23",
        note="Points rather than boxes — RampNet's native output format, so no "
             "box-to-point reduction. Needs its own env at transformers==4.57.1."),
    Challenger(
        spec="owlv2", label="google/owlv2-large-patch14-ensemble", provider="owlv2",
        density="dense", standing=True, added="2026-07-22",
        note="Open-vocabulary detector with calibrated scores, so a real PR curve. "
             "55-88 boxes/pano: most of its recall is what the match radius hands out "
             "for free, hence the chance corrections everywhere."),
    Challenger(
        spec="gdino", label="IDEA-Research/grounding-dino-base", provider="gdino",
        density="dense", standing=True, added="2026-07-22",
        note="Open-vocabulary detector, scored boxes. Dense for the same reason."),

    # --- published, but not scored in the roster tables ---------------------- #
    Challenger(
        spec="vistas:curb-cut", label="mask2former-vistas-curb-cut", provider="vistas",
        density="sparse", standing=False, added="2026-08-18",
        note="Supervised-transfer baseline (#126): the one class of challenger the "
             "roster lacked, since every other member is zero-shot. Mapillary Vistas "
             "v1.2 'Curb Cut' read off facebook/mask2former-swin-large-mapillary-"
             "vistas-semantic, no training. A BASELINE, never a supervision source — "
             "the paper (arXiv 2508.09415) already rejected these labels as too "
             "broad, driveways included. Density measured 2026-08-18 on richmond: "
             "4.48 boxes/pano, the same class as RampNet's 4.2 and an order of "
             "magnitude under the open detectors. Scored on richmond only so far."),
    Challenger(
        spec="vistas:curb-cut+curb", label="mask2former-vistas-curb-cut+curb",
        provider="vistas", density=None, standing=False, added="2026-08-18",
        note="Second #126 arm: 'Curb Cut' unioned with 'Curb'. Vistas draws that "
             "boundary somewhere we do not, so this measured whether recall hides on "
             "the other side of it. It does not: on richmond the union LOSES recall "
             "(0.697 -> 0.648) while precision collapses (0.419 -> 0.127), because "
             "'Curb' fuses adjacent ramps into one component and fires along every "
             "kerb line. Density is left unclassified on purpose: 13.31 boxes/pano "
             "sits between the sparse group (1-4) and the open detectors (55-88), so "
             "the binary does not apply and density_of should refuse rather than "
             "round. Kept as a recorded negative result, not a live arm."),
    # The #126 resolution-parity arm (#137), re-run and published under #163. Same
    # checkpoint and class set as the leg above; the one difference is that the
    # processor's 384x384 resize is overridden to the view's own 1024x1024, which
    # VistasDetector records in the signature only when set -- so this is a distinct
    # cache key, a distinct leg, and the bare leg above keeps its name (see
    # ``needs_qualified_name``). min_area_px=16 is shared and does NOT mean the same
    # thing here: inert at 384, exactly the smallest achievable blob at 1024.
    Challenger(
        spec="vistas:curb-cut", label="mask2former-vistas-curb-cut", provider="vistas",
        density="sparse", standing=False, added="2026-09-20",
        pins=(("vistas_input_size", (1024, 1024)),),
        published_as="mask2former-vistas-curb-cut-1024x1024",
        note="Resolution parity for the arm above (#126, #137): the checkpoint's own "
             "384x384 preprocessor is overridden so the model sees the full "
             "1024x1024 view every other tiled leg sees. First run 2026-08-18 on "
             "makelab2 into a private cache that was later lost (#163); re-run and "
             "published 2026-09-20 from the same host and env. The handicap was "
             "real and it was recall: 0.694 -> 0.884, AP 0.510 -> 0.649, precision "
             "slightly worse, F1 +0.018, so 'transfers but does not compete' "
             "stands. richmond, plus bend/paterson/gainesville/annapolis for the #35 "
             "cascade transfer read (klone job 40774146, 2026-09-27, L40S; "
             "docs/cascade_cost_35.md, Transfer), plus the other nine splits on "
             "makelab2 on 2026-10-20, so all fourteen (docs/vistas_transfer_126.md, All "
             "fourteen splits): pooled F1 0.519, 0.274 behind RampNet, recall 0.836. "
             "Density 6.2 boxes/pano on richmond (5.0-7.0 on the four transfer splits, "
             "3.8-6.1 on the nine of 2026-10-20), read off the published "
             "detections with null_recall.py (docs/vistas_transfer_126.md, Resolution "
             "parity): above the 1-4 band the module docstring quotes for sparse, "
             "but 1.4x its 384 sibling's 4.48 and an order of magnitude under the "
             "open detectors' 55-88, so it is classed with the sibling -- unlike the "
             "+curb arm's 13.31, which is 3x and was left unclassified. The value is "
             "inert in any case: a pinned leg is not in BY_SPEC, so density_of never "
             "reads it, and it is here so the roster table says what was measured."),
    Challenger(
        spec="gemini:gemini-3.7-flash", label="gemini-3.7-flash", provider="gemini",
        density="sparse", standing=False, added="2026-08-14",
        note="Run on all ten splits and published (#120); held out of the scored "
             "tables until its write-up lands, so every table is one consistent set. "
             "Promoting it is this entry's `standing` field plus a re-run of "
             "fp_taxonomy/null_recall — the #46 human pass is no longer affected. "
             "Density measured 2026-08-18 off the published detections: 1.90 "
             "boxes/pano over 2,109 panos, against gemini-3.6-flash's 2.34 and "
             "OWLv2's 72.77."),

    # #276 round 1: the two current Gemini legs, run zero-shot at the as-run settings
    # on all fourteen splits (2026-11-08/09) as the baseline every prompt arm is
    # measured against. Both were registered standing=False until both were published,
    # then promoted together so every table moved in one commit (2026-11-09).
    Challenger(
        spec="gemini:gemini-3.8-flash", label="gemini-3.8-flash", provider="gemini",
        density="sparse", standing=True, added="2026-11-09",
        note="Zero-shot, 14 splits, published 2026-11-09 (#276 Step 2). Density "
             "measured off the published detections: 1.39 boxes/pano over 2,539 "
             "panos. Recall is the low side of the roster (0.10-0.55 by split) at "
             "precision 0.50-0.97; every call ended STOP, so that is the model, not "
             "a parse or truncation artefact (#276 Step 1 diagnostics)."),
    Challenger(
        spec="gemini:gemini-4-argon", label="gemini-4-argon", provider="gemini",
        density="sparse", standing=True, added="2026-11-09",
        note="Zero-shot, 14 splits, published 2026-11-09 (#276 Step 2; about $58 of "
             "Google.org credit, 22-32 s/pano at six views in flight). Density "
             "measured off the published detections: 2.66 boxes/pano over 2,539 "
             "panos. Recall 0.35 (budapest_district5) to 0.78 (bend) at precision "
             "0.51-0.86; manual_gold F1 0.740. 3 of 15,234 views ended MAX_TOKENS "
             "(clovis 2, laurens_gsv 1) and read as empty; every other call ended "
             "STOP."),

    # #276 Step 5: the frozen held-out run (2026-11-09 to 2026-11-11), every arm with
    # elicited per-box confidence (--gemini-confidence: an integer 0-100 score per box,
    # in the signature and the published files' points). Registered as STUDY legs
    # (standing=False, study set): the study's replicable arms, scored in
    # docs/vlm_prompt_276.md at thresholds selected on sao_paulo dev_select, and off the
    # scoreboard, which would score them raw (see the ``study`` bullet above). The definition arms were run on the twelve held-out splits
    # (sao_paulo only on dev_select, manual_gold only on its 250-pano subset), so their
    # published coverage is twelve splits; the zs+conf legs cover all fourteen.
    Challenger(
        spec="gemini:gemini-3.8-flash", label="gemini-3.8-flash", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("gemini_confidence", True),),
        published_as="gemini-3.8-flash-confidence-on",
        note="Zero-shot + confidence, 14 splits (#276 Step 5 baseline). Same prompt and "
             "views as the standing gemini-3.8-flash leg plus the score field; dev_select "
             "selected threshold 0.00, i.e. the cut buys nothing on a model whose errors "
             "are misses. Nine-city macro F1 0.516 at that threshold against the standing "
             "leg's 0.527 (count-pooled micro 0.544): asking for a score costs Flash a "
             "little. All 7,606 calls ended STOP."),
    Challenger(
        spec="gemini:gemini-3.8-flash", label="gemini-3.8-flash", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("definition", "def276-flash38-alt"), ("gemini_confidence", True),),
        published_as="gemini-3.8-flash-definition-def276-flash38-alt-confidence-on",
        note="The #276 Step 4 alternative rewording (the one optimizer candidate to pass the "
             "dev_select gate) + confidence, 12 held-out splits. The pre-registered "
             "primary endpoint: -0.011 F1 [-0.027, +0.006] vs zs+conf on the 7-city "
             "reference pool, p 0.22 -- the gate gain did not transfer."),
    Challenger(
        spec="gemini:gemini-3.8-flash", label="gemini-3.8-flash", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("definition", "para3"), ("gemini_confidence", True),),
        published_as="gemini-3.8-flash-definition-para3-confidence-on",
        note="Paraphrase 3 of the seed definition + confidence, 12 held-out splits (#276 Step 5 "
             "amendment arm). -0.015 F1 vs zs+conf on the reference pool: the best-of-K "
             "wording on dev_select was selection, not signal."),
    Challenger(
        spec="gemini:gemini-3.8-flash", label="gemini-3.8-flash", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("definition", "expert"), ("gemini_confidence", True),),
        published_as="gemini-3.8-flash-definition-expert-confidence-on",
        note="Jon's blind expert definition + confidence, 12 held-out splits (#276 Step 5 "
             "amendment arm, exploratory). +0.025 F1 [+0.009, +0.041] vs zs+conf on the "
             "reference pool and +0.068 on the open pool, through recall at unchanged "
             "precision; leads zs on six of seven reference cities."),
    Challenger(
        spec="gemini:gemini-4-argon", label="gemini-4-argon", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("gemini_confidence", True),),
        published_as="gemini-4-argon-confidence-on",
        note="Zero-shot + confidence, 14 splits (#276 Step 5 baseline). Same prompt and views "
             "as the standing gemini-4-argon leg plus the score field; 50-94 distinct "
             "scores per split, so AP is a usable curve (0.635 on manual_gold). dev_select "
             "selected threshold 0.35; nine-city macro F1 0.733 at it against the standing "
             "leg's 0.734 (count-pooled micro 0.736): the cut moves the operating point, "
             "not the model. 3 views "
             "ended MAX_TOKENS. The full manual_gold run was killed by a 12 h chain "
             "timeout 8 panos short and finished on relaunch (ledger: one kind=recovered "
             "row, one row with panos_called 8)."),
    Challenger(
        spec="gemini:gemini-4-argon", label="gemini-4-argon", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("definition", "para3"), ("gemini_confidence", True),),
        published_as="gemini-4-argon-definition-para3-confidence-on",
        note="Paraphrase 3 + confidence, 12 held-out splits (#276 Step 5 amendment arm). -0.010 "
             "F1 vs zs+conf on the reference pool; null."),
    Challenger(
        spec="gemini:gemini-4-argon", label="gemini-4-argon", provider="gemini",
        density="sparse", standing=False, added="2026-11-11", study="vlm_prompt_276",
        pins=(("definition", "expert"), ("gemini_confidence", True),),
        published_as="gemini-4-argon-definition-expert-confidence-on",
        note="Jon's blind expert definition + confidence, 12 held-out splits (#276 Step 5 "
             "amendment arm, exploratory). -0.036 F1 [-0.050, -0.022] vs zs+conf on the "
             "reference pool: recall rises, precision falls further, and no dev_select "
             "threshold recovers it (selected 0.00). A recall clause written for a "
             "low-recall model is a precision tax on a high-recall one."),

    # The supervised YOLO baseline (#51). Ten splits each, scored under the
    # pre-registered #71 protocol and written up in their own table in
    # docs/model_comparison.md -- so they are published and scored, but not in the
    # roster tables, which are the zero-shot comparison. Keeping them out of
    # SCORED_SPECS is not bookkeeping: that tuple is the default --models of
    # fp_taxonomy and null_recall, and a yolo spec carries a local .pt path, so
    # promoting them would make both fail on any clone without the checkpoints.
    # (silent_witness defaults to WITNESS_POOL_46, not to SCORED_SPECS, so the
    # frozen human pass is unaffected either way -- that is the point of the
    # freeze.)
    Challenger(
        spec="yolo:yolo_ckpts/y11l_pano.pt", label="y11l_pano", provider="yolo",
        density="sparse", standing=False, added="2026-08-14",
        note="YOLO11-L, pano geometry, 60 epochs. Best pano arm on seven of ten "
             "splits. 2.11 boxes/pano at the headline conf 0.25, 4.79 at the 0.05 "
             "floor the detections are published down to. The spec's path is the "
             "convention its committed driver uses "
             "(yolo_baseline/benchmark_eval/run_yolo_pano_eval.sh): fetch the "
             "sha256-verified snapshot into yolo_ckpts/. Identity is the file stem "
             "plus a weights content hash, not the path, so the cache key survives "
             "being run from a different directory."),
    Challenger(
        spec="yolo:yolo_ckpts/y11x_pano_h200.pt", label="y11x_pano_h200",
        provider="yolo", density="sparse", standing=False, added="2026-08-14",
        note="YOLO11-X, the Tillicum-trained arm. 2.02 boxes/pano at 0.25, 4.42 at "
             "0.05. Best arm in-distribution (manual_gold 0.851) and the highest AP "
             "of the trio, at the lowest recall."),
    Challenger(
        spec="yolo:yolo_ckpts/y26_pano.pt", label="y26_pano", provider="yolo",
        density="sparse", standing=False, added="2026-08-14",
        note="YOLO26-L. The loosest of the trio -- 2.60 boxes/pano at 0.25 and 9.39 "
             "at 0.05, roughly double the YOLO11 arms -- which is why it leads only "
             "on budapest, where firing at all is the binding constraint."),

    # The perspective-tiles YOLO arms (#51 geometry read, #135 seed variance),
    # published 2026-10-19 (#258) from the makelab2 .model_cache that scored them --
    # until then they lived only there. Run with --tiling perspective --yolo-imgsz
    # 1024, the exporter's defaults. Same SCORED_SPECS exclusion as the pano trio.
    Challenger(
        spec="yolo:yolo_ckpts/y11x_tiles.pt", label="y11x_tiles", provider="yolo",
        density="sparse", standing=False, added="2026-10-19",
        note="YOLO11-X, perspective tiles, best.pt at ep44 (sha256 63bbe5d6...). The "
             "strongest YOLO arm: docs/yolo_geometry_51.md. Ten splits, scored "
             "2026-08-30 on makelab2 (ultralytics 8.4.120, A40)."),
    *[Challenger(
        spec=f"yolo:seedvar_ckpts/y11x_tiles_{leg}.pt", label=f"y11x_tiles_{leg}",
        provider="yolo", density="sparse", standing=False, added="2026-10-19",
        seed_of="y11x_tiles",
        note="Seed-variance replicate of y11x_tiles (Campaign A, Tillicum; "
             "docs/seed_variance_51_135.md). Nine splits, no budapest_district5. "
             "The _ep legs are the epoch pick_epoch chose (Ultralytics' 0-based "
             "epochN.pt is results.csv row N+1); checkpoint sha256s are in "
             "docs/data/seed_variance_51_135/env.txt.")
      for leg in ("s1_ep44", "s2_ep44", "s3_ep42", "s1_best", "s2_best", "s3_best")],

    # The Claude legs (#122). Two model ids x two efforts, all four on annapolis.
    # The opus/low leg now covers eleven splits -- the nine of #139 plus both
    # Laurens arms (#151, 2026-09-04) -- so it is a complete leg on the scoreboard;
    # the other three are annapolis only and stay off every pooled table, with the
    # write-up scoping each number to the split it was measured on. None is
    # `standing`: a pinned leg cannot be, because both efforts of one model id share
    # a spec (see the check below). The first provider whose knob splits one id
    # into several legs, hence `pins` and `published_as`.
    Challenger(
        spec="claude:claude-opus-5", label="claude-opus-5", provider="claude",
        density="sparse", standing=False, added="2026-08-15",
        pins=(("claude_effort", "low"),),
        published_as="claude-opus-5-effort-low",
        note="Eleven splits: nine in #139, both Laurens arms in #151. Pooled F1 0.568 "
             "over the eight city splits, within 0.01 of gemini-3.1-pro's 0.575 -- its "
             "+0.021 annapolis lead, then the only time anything had displaced the "
             "top challenger, did not survive pooling, but neither did a deficit: the two "
             "split 4 wins each on the pooled eight (Opus 6 of 11 overall), and the "
             "pooled per-split gaps range from -0.069 (gainesville) to +0.086 "
             "(laurens_mapillary; the held-out laurens_gsv is wider, +0.158), so the "
             "annapolis lead was split noise, not a difference. Pooled recall 0.586, "
             "trading -0.077 precision for +0.052 recall against gemini-3.1-pro; the "
             "highest of any fully-pooled chat VLM until claude-opus-5-5 (0.737, "
             "superseded 2026-10-19). Best zero-shot model on both Laurens arms "
             "(0.430 mapillary, 0.437 gsv) when #151 ran, until claude-opus-5-5 "
             "(0.679, 0.701; superseded 2026-10-19), and flat across them (+0.007) "
             "where RampNet gains +0.115, which is what makes #151's rig-not-town "
             "reading sharp. 2.54 boxes/pano over eleven splits (2.56 on "
             "annapolis alone). No manual_gold row, deliberately: #144. Effort low is "
             "the provider default, so this is what a bare `claude:claude-opus-5` "
             "reproduces."),
    Challenger(
        spec="claude:claude-opus-5", label="claude-opus-5", provider="claude",
        density="sparse", standing=False, added="2026-08-15",
        pins=(("claude_effort", "high"),),
        published_as="claude-opus-5-effort-high",
        note="Same model, more thinking, worse F1 (127k thinking tokens to lose "
             "0.068). 3.73 boxes/pano against low's 2.56: effort moves the "
             "operating point, it does not raise the ceiling."),
    Challenger(
        spec="claude:claude-sonnet-5", label="claude-sonnet-5", provider="claude",
        density="sparse", standing=False, added="2026-08-15",
        pins=(("claude_effort", "low"),),
        published_as="claude-sonnet-5-effort-low",
        note="1.56 boxes/pano, the sparsest leg in the registry. Re-run after the "
             "max_tokens truncation fix, so it covers all 125 panos."),
    Challenger(
        spec="claude:claude-sonnet-5", label="claude-sonnet-5", provider="claude",
        density="sparse", standing=False, added="2026-08-15",
        pins=(("claude_effort", "high"),),
        published_as="claude-sonnet-5-effort-high",
        note="1.98 boxes/pano. Loses F1 to effort in the same direction as Opus, "
             "which is what makes that a pattern rather than one model's quirk."),
    # #156. The first legs served OFF Vertex -- that family is gated there behind a
    # publisher data-sharing setting, so these ran on Anthropic's first-party API.
    # The serving path is NOT in the detection signature (it does not change the
    # answer; see ClaudeDetector.signature), but it IS pinned, because reproducing
    # these legs requires it -- which is why `published_as` spells it out.
    Challenger(
        spec="claude:claude-fable-5-1", label="claude-fable-5-1", provider="claude",
        density="sparse", standing=False, added="2026-09-05",
        pins=(("claude_effort", "low"), ("claude_serving_path", "anthropic")),
        published_as="claude-fable-5-1-effort-low-anthropic",
        note="F1 0.610 on annapolis (P 0.637 / R 0.585), 2.28 boxes/pano (#156): "
             "cleared the 0.567 gate, tied with claude-fable-5 (0.611) at a more "
             "precise operating point. Run on the other 13 splits on 2026-10-19/20, "
             "juneau included: pooled F1 0.607 over the nine US cities, manual_gold "
             "0.638, behind claude-opus-5-5 on all 14 splits. Scores above RampNet on bayonne only (0.540 vs 0.517), and the "
             "paired interval includes zero (RampNet minus it -0.023 [-0.096, +0.050], "
             "scripts/analysis/claude_newest_ids_261.py), so that is a point estimate, "
             "not an established win. Single runs, no seed variance, effort low only, "
             "first-party API. See docs/claude_newest_ids.md."),
    Challenger(
        spec="claude:claude-fable-5", label="claude-fable-5", provider="claude",
        density="sparse", standing=False, added="2026-09-05",
        pins=(("claude_effort", "low"), ("claude_serving_path", "anthropic")),
        published_as="claude-fable-5-effort-low-anthropic",
        note="F1 0.611 on annapolis (P 0.579 / R 0.646), 2.72 boxes/pano. "
             "Indistinguishable from claude-fable-5-1 on F1 while trading 0.058 "
             "precision for 0.061 recall: within this family the model version is "
             "an operating-point dial, the same shape as effort in #123. Also "
             "spends ~33 thinking tokens/call against 5.1's ~0.35, for no F1."),
    # The newest-ids campaign (2026-10-19/20): Opus 5.5 and Fable 5.1 on all 14 splits,
    # paid from the three subscriptions' monthly API credits, first-party only.
    Challenger(
        spec="claude:claude-opus-5-5", label="claude-opus-5-5", provider="claude",
        density="sparse", standing=False, added="2026-10-19",
        pins=(("claude_effort", "low"), ("claude_serving_path", "anthropic")),
        published_as="claude-opus-5-5-effort-low-anthropic",
        note="All 14 splits, manual_gold, bayonne and juneau included "
             "(2026-10-19/20). Pooled F1 0.712 over the nine US cities (P 0.696 / "
             "R 0.735), the best challenger with full pooled coverage, 0.081 behind "
             "RampNet; manual_gold 0.722; juneau 0.727 (RampNet 0.803, RampNet minus "
             "it +0.076 [+0.028, +0.126]). Beats RampNet "
             "on laurens_mapillary (0.679; RampNet minus it -0.136 [-0.216, -0.053]) "
             "and bayonne (0.619; -0.102 [-0.165, -0.040]); also above it on "
             "laurens_gsv (0.701) but that interval includes zero (-0.042 [-0.101, "
             "+0.020]). Paired pano bootstrap, scripts/analysis/claude_newest_ids_261.py. "
             "RampNet tops 11 of 14. Ahead of claude-fable-5-1 on all 14 splits at the same input "
             "and similar output per call (~18 thinking tokens/call against ~3) and "
             "~2.5x lower cost per pano. Single runs, no seed variance, effort low "
             "only, first-party API. See docs/claude_newest_ids.md."),
    # The effort=high replication (2026-11-17, claude20's expiring credit): Opus 5.5 at
    # effort high on all 13 city splits (no manual_gold). A study leg, so it is scored in
    # its own doc against the effort=low leg above, not on the scoreboard, where it would
    # be the same model twice. max_tokens 20000 is a pin because it enters the signature
    # (as-run is 4096) and a high-effort call can exceed 4096.
    Challenger(
        spec="claude:claude-opus-5-5", label="claude-opus-5-5", provider="claude",
        density="sparse", standing=False, added="2026-11-17", study="claude_effort_high",
        pins=(("claude_effort", "high"), ("claude_serving_path", "anthropic"),
              ("claude_max_tokens", 20000)),
        published_as="claude-opus-5-5-effort-high-anthropic-maxtokens-20000",
        note="Opus 5.5 at effort high, same rig as the effort=low leg, 13 city splits. "
             "No gain on the nine US cities, and lower in this run: macro F1 0.695 against "
             "low's 0.712 (micro high minus low -0.017 [-0.026, -0.007], paired pano "
             "bootstrap). Over the four other cities micro +0.019 [+0.001, +0.037] but "
             "macro +0.018 [-0.001, +0.035], mostly budapest_district5. One run per arm: "
             "the intervals resample panos only, not runs. More boxes per pano on every "
             "split: effort moves the operating point, as #122 found for Opus 5 and "
             "Sonnet 5. ~150 thinking tokens/call, ~18% more cost per pano. See "
             "docs/claude_effort_high.md."),
)

#: Specs whose label cannot be derived from the spec, because the ``model_id`` slot
#: carries something other than a model id.
#:
#: The Vistas arms (#126) vary by which Vistas classes are read out, not by which
#: checkpoint reads them, so their spec is ``vistas:<class-set>`` and the checkpoint
#: comes from ``--vistas-model``. Without an override, ``label_for`` would resolve
#: them to ``curb-cut``, which is not a model name and would collide across
#: checkpoints in ``benchmark/model_detections/``.
LABEL_OVERRIDES = {
}

# --------------------------------------------------------------------------- #
# The frozen pool — read the comment before touching it
# --------------------------------------------------------------------------- #
#: The witness pool the #46 human tagging pass was made under, as it stood on
#: 2026-07-31. This is ``silent_witness.py``'s default.
#:
#: **Frozen deliberately, and written out literally rather than derived from
#: ``ROSTER``.** ``silent_witness`` computes the RampNet misses that no other model
#: witnessed; a further witness can only shrink that set. The set is the item list for
#: the #46 tagging pass, which is finished, with committed per-rater verdicts at
#: ``benchmark/miss_taxonomy_46/silent__jonf.json`` (50 items, manifest digest
#: ``360b5ddf8751dcd0``). Verdicts are meaningless against a list other than the one
#: they were made on, and the breakage would be silent — the numbers would simply
#: change. So a new challenger moves the comparison tables and leaves the human pass
#: alone, by construction rather than by anyone remembering.
#:
#: To run a different pool, pass ``--models``. Do not edit this to add a model.
WITNESS_POOL_46 = (
    "gemini:gemini-3.6-flash",
    "gemini:gemini-3.1-pro-preview",
    "qwen:Qwen/Qwen3-VL-8B-Instruct",
    "qwen:Qwen/Qwen3-VL-32B-Instruct",
    "molmo:allenai/Molmo2-8B",
    "owlv2",
    "gdino",
)

# --------------------------------------------------------------------------- #
# Per-provider defaults — one definition, consumed by every parser
# --------------------------------------------------------------------------- #
#: Defaults for every ``compare.py`` argument that feeds ``build_detector`` and so
#: the detection signature and cache key. ``compare.py``'s parser, ``fp_taxonomy``'s
#: ``_compare_args`` shim, ``null_recall.py`` and ``dump_detections.py`` all read
#: these, so they cannot drift apart: a wrong default here does not crash, it changes
#: the cache key and every lookup silently misses.
PROVIDER_DEFAULTS = {
    "gemini_model": "gemini-3.6-flash",
    # The #276 prompt-experiment knobs. ``None`` is as-run and keeps each OUT of the
    # detection signature (GeminiDetector.signature records a knob only when set), so
    # every paid Gemini detection keeps its cache key. A leg that sets one is a
    # different leg and is registered with that knob in ``pins``. ``definition`` and
    # ``exemplars`` are SHORT NAMES resolving under benchmark/prompt_opt_276/, never
    # paths. (--gemini-concurrency and --gemini-debug-dump are run-time only, not
    # signature fields, and so not here.)
    "gemini_temperature": None,
    # --definition applies to every prompted detector (Gemini, Claude, Qwen, Molmo):
    # the same committed file, each provider's own frame around it.
    "definition": None,
    # --prompt-body (#276 whole-prompt arm): a committed prompts/NAME.txt that replaces
    # the whole detection instruction; exclusive with ``definition``. Gemini, Claude and
    # Qwen accept it; Molmo refuses it (its pointing frame has no whole-body form).
    "prompt_body": None,
    "gemini_confidence": None,
    "gemini_exemplars": None,
    "gemini_thinking_level": None,
    # #274 crosswalk legs: the class the confidence sentence names. None = "curb ramp",
    # the as-run text, so no cached confidence leg changes key.
    "gemini_target_noun": None,
    "claude_model": "claude-sonnet-5",
    "claude_effort": "low",
    "claude_tool_choice": "auto",
    # As-run encoding/decoding for the published Claude legs. ``None`` is what keeps
    # them OUT of the detection signature (a setting enters it only when it deviates
    # from as-run), so changing either default here silently rebuilds a different
    # cache key and every lookup misses.
    "claude_image_format": None,
    "claude_temperature": None,
    "claude_max_tokens": None,
    # Which account serves the calls. `vertex` is what all four published legs ran
    # on, so it stays the default; the Fable legs pin `anthropic` because Vertex
    # gates that family. Unlike the three settings above, this one does NOT enter
    # the detection signature -- see ClaudeDetector.signature -- so changing it
    # does not orphan the cache. It is still a pin, because reproducing a Fable
    # leg requires it.
    "claude_serving_path": "vertex",
    "qwen_model": "Qwen/Qwen3-VL-8B-Instruct",
    "qwen_coord_space": "auto",
    "owlv2_model": "google/owlv2-large-patch14-ensemble",
    "gdino_model": "IDEA-Research/grounding-dino-base",
    "molmo_model": "allenai/Molmo2-8B",
    "molmo_coord_scale": "auto",
    "yolo_conf": 0.05,
    "yolo_iou": 0.5,
    "yolo_imgsz": 1024,
    # #126. The checkpoint is the 65-class Vistas v1.2 head; the arm varies by class
    # set, which is the --models spec, not a default.
    "vistas_class_set": "curb-cut",
    "vistas_model": "facebook/mask2former-swin-large-mapillary-vistas-semantic",
    "vistas_min_area_px": 16,
    "vistas_dtype": "float16",
    # The two #129 overrides. ``None`` keeps each OUT of the detection signature
    # (VistasDetector.signature records them only when set), which is what keeps
    # the published 384 richmond arm's cache key intact. A leg that sets one is a
    # different leg -- the 1024x1024 parity arm (#163) pins ``vistas_input_size``.
    "vistas_input_size": None,
    "vistas_revision": None,
}

#: Providers whose calls cost money -- registry knowledge, so it lives here rather
#: than in the one script that currently reads it (compare.py's refusal to spend
#: without recording it). Note this is per PROVIDER, while pricing.py prices per
#: MODEL ID and does not consult it; `test_the_paid_provider_list_covers_every_priced_model`
#: is what keeps the two from disagreeing. Token counts are the one artifact that
#: cannot be back-filled -- a re-run reads the detection cache, makes zero calls, and so can
#: never reproduce them -- which is how the four Claude legs' $28.82 ended up with
#: no committed record.
PAID_PROVIDERS = frozenset({"gemini", "claude"})

# --------------------------------------------------------------------------- #
# Derived views — nothing below is hand-maintained
# --------------------------------------------------------------------------- #
def pin_value(value):
    """A pin value in comparable form.

    A pin arrives three ways -- as the registry's literal (a tuple for a size), as
    argparse's ``nargs=2`` list, and as the list JSON gave a published file's
    ``signature`` -- and ``[1024, 1024] == (1024, 1024)`` is False. Sequences are
    compared as tuples so all three spellings of one pin agree.
    """
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def pins_match(cargs, pins):
    """True when every pin in ``pins`` is what ``cargs`` carries."""
    return all(pin_value(getattr(cargs, k, None)) == pin_value(v) for k, v in pins)


def pin_token(value):
    """How a pin's value is spelled inside a published name.

    ``published_as`` has to say every pin's value so the file is self-describing
    (``claude-opus-5-effort-low``). A scalar is ``str(value)``; a size is joined with
    ``x`` -- ``(1024, 1024)`` -> ``1024x1024`` -- because ``str((1024, 1024))`` is not
    something anyone would put in a filename.
    """
    if isinstance(value, (list, tuple)):
        return "x".join(str(v) for v in value)
    if isinstance(value, bool):                 # a store_const flag: on/off, not True/False
        return "on" if value else "off"
    return str(value)


#: The as-run value of each opt-in knob whose detector leaves it OUT of the signature
#: when it is set to exactly this (``GEMINI_AS_RUN_TEMPERATURE``, ``CLAUDE_AS_RUN_*`` in
#: detectors.py; ``tests/test_roster.py`` pins the parity). A run that passes the as-run
#: value explicitly (``--gemini-temperature 0.0``) has the bare leg's signature, so it
#: IS the bare leg and ``set_opt_in_knobs`` does not count the knob as set (#286
#: re-review: it was refused as an unregistered leg). Knobs absent here count as set
#: at any non-``None`` value.
AS_RUN_VALUES = {
    "gemini_temperature": 0.0,
    "claude_image_format": "jpeg",
    "claude_max_tokens": 4096,
}


def is_opt_in_pin(key):
    """A pin whose default is ``None``, i.e. a knob that is ABSENT from the detection
    signature unless it is set.

    That is the convention the Claude image/temperature settings and the two Vistas
    overrides follow ("a setting enters the signature only when it deviates from
    as-run"), and it decides whether a model's bare-named leg has to be renamed when
    a pinned sibling arrives -- see ``needs_qualified_name``.
    """
    return key in PROVIDER_DEFAULTS and PROVIDER_DEFAULTS[key] is None


def needs_qualified_name(c):
    """Must this leg be published under a name other than its bare label?

    Always, if it is pinned. If it is NOT pinned, only when a sibling leg (same
    label) is pinned on a knob that is not opt-in, where opt-in means exactly
    ``is_opt_in_pin(key)``: ``PROVIDER_DEFAULTS[key] is None``. That is the whole
    criterion; it is a statement about the default, not about which detector
    signatures the knob appears in, so:

    * ``claude_effort`` (default ``"low"``) is not opt-in. The bare Claude leg's
      signature says ``effort: low`` and its sibling's says ``high``, so a bare
      ``claude-sonnet-5__annapolis.json`` would hide which one it is, and every leg
      of that model is qualified.
    * ``vistas_input_size`` (default ``None``) is opt-in. ``VistasDetector`` records
      it only when set, so ``mask2former-vistas-curb-cut__richmond.json`` carries no
      ``input_size`` key and the parity sibling's does: the two files describe
      themselves, the bare leg keeps its name, and a rename would only orphan every
      reference to the published one (#163). The half-qualified directory #122 was
      written against cannot arise, because a bare name can only ever mean "every
      opt-in knob unset" -- which ``leg_for`` enforces (``set_opt_in_knobs``).
    * ``claude_serving_path`` (default ``"vertex"``) is not opt-in, although it is
      not a signature field at all (#156: it changes who bills, not what was asked).
      A sibling pinned on it therefore forces the bare leg to qualify, which is the
      conservative answer: the published file's signature cannot tell the two apart,
      so the name has to.
    * A key ``PROVIDER_DEFAULTS`` does not know is not opt-in either (``False``), so
      a pin on an unregistered knob also forces qualification rather than being
      waved through.
    """
    if c.pins:
        return True
    return any(not is_opt_in_pin(k)
               for sib in ROSTER if sib.label == c.label and sib is not c
               for k, _ in sib.pins)


def is_default_leg(c):
    """True when this leg is what a bare ``--models <spec>`` reproduces.

    A leg whose pins all match ``PROVIDER_DEFAULTS`` needs no extra flags; anything
    else does. Only default legs go in ``BY_SPEC``, which is what keeps that mapping
    single-valued now that one spec can name several legs.
    """
    return all(pin_value(PROVIDER_DEFAULTS.get(k)) == pin_value(v) for k, v in c.pins)


def published_name(c):
    """The filename stem a leg's detections are published under."""
    return c.published_as or c.label


def published_filename(c, city):
    """``benchmark/model_detections/`` basename for one (leg, split)."""
    return slug(published_name(c)) + "__" + city + ".json"


#: The leg a bare spec resolves to. Legs with non-default pins are reachable through
#: ``ROSTER`` and ``BY_PUBLISHED``, not here: a spec alone does not identify them.
BY_SPEC = {c.spec: c for c in ROSTER if is_default_leg(c)}

#: Every leg by the name its detections are published under -- the key that is unique
#: by construction, because it is a filename.
BY_PUBLISHED = {published_name(c): c for c in ROSTER}

#: Legs with detections in ``benchmark/model_detections/``. ``rampnet`` is the one
#: member of the roster with none: it is read from each bundle's committed
#: ``records.jsonl`` and carries no detector signature.
PUBLISHED = tuple(c for c in ROSTER if c.provider != "rampnet")

# --------------------------------------------------------------------------- #
# Replicates -- the same leg, run again somewhere else
# --------------------------------------------------------------------------- #
#: A re-run of a published leg at the SAME signature, on a different host or in a
#: different environment. It is not a leg: the detections it produced have the same
#: cache key as the published ones (that is the point -- it measures whether the
#: published numbers reproduce), so it cannot be a pinned entry in ``ROSTER``, and
#: giving it one would need a pin that changes no signature field, which is what a
#: pin is not. ``of`` is the published name it replicates; ``tag`` names the run and
#: is the directory it publishes under:
#:
#:     benchmark/model_detections/replicates/<tag>/<slug(of)>__<split>.json
#:
#: written by ``export_model_cache.py --replicate <tag>``, which derives that path from
#: ``replicate_dir`` so it is never typed by hand (typing the published directory
#: instead used to overwrite the file being replicated, PR #167 M1) -- inside its
#: directory a replicate file is exactly a published file, and ``load_detections``
#: reads it with ``published_dir`` pointed there. What a replicate must share with the file it replicates is the header
#: (``model``, ``published_as``, ``signature``); what it may differ in is the
#: detections, and the size of that difference is the result it exists to record.
#: ``tests/test_roster.py`` holds both halves.
Replicate = namedtuple("Replicate", "of tag splits added note")

REPLICATES = (
    Replicate(
        of="mask2former-vistas-curb-cut", tag="makelab2-a40-2026-09-20",
        splits=("richmond",), added="2026-09-20",
        note="The same-environment 384x384 control for the resolution-parity arm "
             "(#126, #137, #163): the published arm ran on an RTX 3070 on transformers "
             "4.x, and the parity arm on makelab2's A40 on transformers 5.15, so "
             "without this the parity delta would confound input size with the "
             "environment. First run 2026-08-18 into a private cache that was later "
             "lost; this is the 2026-09-20 re-run, same host, same env. Read against "
             "the published file in docs/vistas_transfer_126.md, Resolution parity."),
    # #276 Step 7: the Flash zs+conf and expert+conf arms re-run twice on the open pool,
    # 2026-11-11, same host and code as Step 5, each into its own cache so every call was
    # paid again (Gemini at temperature 0.0 is not deterministic). They measure the
    # run-to-run spread the Step 5 expert-vs-zero-shot difference has to clear; scored by
    # scripts/analysis/prompt_276_replicates.py, read in docs/vlm_prompt_276.md, Step 7.
) + tuple(
    Replicate(
        of=_of, tag="flash-%s-conf-rep%d-2026-11-11" % (_arm, _k),
        splits=("laurens_mapillary", "bayonne"), added="2026-11-11",
        note="#276 Step 7 replicate %d of the Flash %s+confidence arm on the open pool "
             "(laurens_mapillary + bayonne): a fresh paid run of the Step 5 leg at the "
             "same signature. See docs/vlm_prompt_276.md, Step 7." % (_k, _arm))
    for _arm, _of in (("zs", "gemini-3.8-flash-confidence-on"),
                      ("expert", "gemini-3.8-flash-definition-expert-confidence-on"))
    for _k in (1, 2)
)

#: Every replicate by its tag -- the directory name, so unique by construction.
REPLICATES_BY_TAG = {r.tag: r for r in REPLICATES}


def replicate_dir(rep, published_dir=None):
    """The directory one replicate publishes into, relative to ``published_dir``
    when given (the caller supplies the absolute ``benchmark/model_detections``)."""
    parts = ("replicates", rep.tag)
    return os.path.join(published_dir, *parts) if published_dir else os.path.join(*parts)


def replicate_filename(rep, city):
    """Basename of one (replicate, split) file: the replicated leg's own filename."""
    return slug(rep.of) + "__" + city + ".json"

# A standing leg must be reproducible from its spec alone, because that is all the
# scored tuples below carry. A pinned leg is not: `--models claude:claude-opus-5`
# gives you the LOW-effort leg whatever the roster row says, so promoting the high
# one would have the tables claim one leg while fp_taxonomy and null_recall scored
# the other's detections, and read its density off the other's measurement. Caught
# here, at import, rather than as a wrong number in a table.
for _c in ROSTER:
    if _c.standing and _c.pins:
        raise ValueError(
            f"{_c.spec!r} is standing but pinned {dict(_c.pins)!r}. A scored entry has "
            f"to be what a bare --models spec reproduces, and the pinned legs of one "
            f"spec are indistinguishable there. Give the leg its own spec first, or "
            f"score it in its own table with standing=False.")
del _c

#: Standing entries, RampNet included — the set every results table scores.
SCORED = tuple(c for c in ROSTER if c.standing)

#: Standing challengers, i.e. everything scored except RampNet itself.
CHALLENGERS = tuple(c.spec for c in SCORED if c.provider != "rampnet")

#: What ``fp_taxonomy.py --models`` defaults to: RampNet plus the challengers.
SCORED_SPECS = tuple(c.spec for c in SCORED)

#: Published and verified, but not scored in the roster tables.
OFF_ROSTER = tuple(c for c in ROSTER if not c.standing)

#: Seed legs (``seed_of`` set): published and registered, but not on the scoreboard.
SEED_LEGS = tuple(c for c in ROSTER if c.seed_of)

#: Study legs (``study`` set): published and registered, scored in their study's doc.
STUDY_LEGS = tuple(c for c in ROSTER if c.study)

# Read off the entries, not by looking each spec back up in BY_SPEC: that mapping
# holds default legs only, so a spec-keyed lookup here would resolve to the wrong
# leg (or raise at import) the moment anything pinned reached this far. The check
# above makes that unreachable; deriving straight from the entry makes it moot.
#: Sparse enough that a hit is evidence rather than coverage.
SPARSE = tuple(c.spec for c in SCORED
               if c.provider != "rampnet" and c.density == "sparse")

#: So dense that a hit is mostly coverage; reported, never used for a headline.
DENSE = tuple(c.spec for c in SCORED
              if c.provider != "rampnet" and c.density == "dense")


def weights_stem(path):
    """A yolo checkpoint's identity: the file stem, not the path.

    ``detectors.YoloDetector`` keys its cache on this so the same checkpoint hits
    the same entries from a different working directory. Both spellings of a yolo
    run reach it -- ``--models yolo:<path>`` and ``--models yolo --yolo-model
    <path>`` -- because a label that agreed with the detector on one and not the
    other is the cache-key drift this registry exists to remove.
    """
    return os.path.splitext(os.path.basename(str(path).replace(chr(92), "/")))[0]


def label_for(spec, cargs=None):
    """The table row / filename label a ``--models`` spec resolves to.

    ``cargs`` is an optional namespace of provider defaults (``compare.py``'s parsed
    args, or ``fp_taxonomy._compare_args``). It is consulted so that a run with
    ``--gemini-model`` overridden labels itself with the model actually used rather
    than with the registry's default.
    """
    if spec in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[spec]
    provider, _, model_id = spec.partition(":")
    provider, model_id = provider.strip(), model_id.strip()
    if provider == "vistas":
        # The model_id slot carries the CLASS SET, not a model id: two arms share one
        # checkpoint and differ only by which classes they read out. So the label is
        # derived from the class set the same way VistasDetector derives its own
        # default -- not looked up in a table that has to be kept in step with
        # detectors.VISTAS_CLASS_SETS by hand. Forgetting that entry used to return
        # the bare class set, which is not a model name and slugs into a filename
        # with the "+" mangled.
        class_set = (model_id or getattr(cargs, "vistas_class_set", None)
                     or PROVIDER_DEFAULTS["vistas_class_set"])
        return "mask2former-vistas-" + class_set
    if model_id:
        return weights_stem(model_id) if provider == "yolo" else model_id
    key = f"{provider}_model"
    value = getattr(cargs, key, None) if cargs is not None else None
    if value:
        # ...including when the path arrives as --yolo-model rather than in the spec.
        return weights_stem(value) if provider == "yolo" else value
    return PROVIDER_DEFAULTS.get(key, provider)


def legs_of(spec, cargs=None):
    """Every registered leg a spec could name, in roster order.

    ``leg_for`` picks one of these by matching pins against ``cargs``. Callers that
    need to know *why* nothing matched -- the exporter, which must not fall back to
    a bare filename when every candidate is pinned -- read the whole list.
    """
    label = label_for(spec, cargs)
    return [c for c in ROSTER if c.spec == spec or c.label == label]


def leg_for(spec, cargs=None):
    """The registered leg a run resolves to, or ``None`` if it is not registered.

    A spec alone is not enough once pins exist, so the pinned settings are read off
    ``cargs`` and matched: ``claude:claude-opus-5`` with ``claude_effort='high'``
    is a different leg from the same spec at ``low``. This is what lets the exporter
    name a file without being told (see ``published_name``) instead of relying on
    whoever ran it to remember ``--publish-as``.
    """
    candidates = legs_of(spec, cargs)
    # A pinned leg wins when its pins match AND it pins every opt-in knob the run has
    # set: a run with a definition AND confidence is the definition leg, not the
    # confidence-only sibling whose one pin it also satisfies (#276 Step 5 found the
    # first-match rule exporting the alt arm under the zs+conf name). Among several,
    # the most specific (most pins) wins.
    set_knobs = set(set_opt_in_knobs(cargs, candidates))
    matched = [c for c in candidates
               if c.pins and pins_match(cargs, c.pins)
               and set_knobs <= {k for k, _ in c.pins}]
    if matched:
        return max(matched, key=lambda c: len(c.pins))
    if set_knobs:                             # an opt-in knob is SET: not the bare leg
        return None
    for c in candidates:                      # otherwise the leg the bare spec names
        if not c.pins:
            return c
    return None


# Opt-in knobs that are not named after one provider. ``definition`` is read by every
# prompted detector (``build_detector``: gemini, claude, qwen, molmo), so a run that
# sets it is a different leg for any of them. ``prompt_body`` is passed to the same
# four (Molmo refuses it at construction, so listing it there only keeps the rule
# uniform): a run that sets it and no leg registers resolves to None, not the bare leg.
GENERIC_OPT_IN_KNOBS = {"definition": ("gemini", "claude", "qwen", "molmo"),
                        "prompt_body": ("gemini", "claude", "qwen", "molmo")}


def opt_in_knobs_for(provider):
    """Every opt-in knob (``is_opt_in_pin``) that enters ``provider``'s signature:
    the ones named ``<provider>_...`` plus the generic ones that list it."""
    return sorted(k for k in PROVIDER_DEFAULTS if is_opt_in_pin(k)
                  and (k.startswith(provider + "_")
                       or provider in GENERIC_OPT_IN_KNOBS.get(k, ())))


def set_opt_in_knobs(cargs, candidates):
    """The opt-in knobs of the candidates' provider that ``cargs`` has set (non-``None``).

    A bare name means "every opt-in knob unset" (``needs_qualified_name``): the bare
    file's signature carries no such key, and that is what lets it keep its name
    beside a pinned sibling. So once a run SETS one of those knobs it is not the bare
    leg, whatever the value -- ``vistas_input_size=[512, 512]`` is a leg nobody has
    registered, not the 384 arm, and ``leg_for`` must answer ``None`` so the exporter
    refuses rather than writing ``mask2former-vistas-curb-cut__richmond.json`` with
    ``input_size: [512, 512]`` inside and ``pins: {}`` (PR #167 review, M2). Sorted,
    for the message. A knob set to its detector's as-run value (``AS_RUN_VALUES``) is
    not in the signature and so not set here.
    A pinned leg claims a run only if it pins every knob in this set (``leg_for``,
    #276 Step 5), so a run with a definition AND confidence is the definition leg,
    not the confidence-only sibling.

    The set is every opt-in knob the provider's signature can carry
    (``opt_in_knobs_for``), not only the ones some sibling happens to pin: a
    ``--gemini-thinking-level high`` run that no leg registers used to resolve to the
    expert+confidence leg, whose signature it does not share (#286 review). A knob of
    another provider (``vistas_input_size`` on a Gemini run) is not in the signature
    and is ignored. Knobs some sibling pins are kept in the set as well, so a provider
    whose knobs are not prefixed by its name still gets the M2 guard.
    """
    if cargs is None:
        return []
    knobs = {k for c in candidates for k, _ in c.pins if is_opt_in_pin(k)}
    for provider in {c.provider for c in candidates}:
        knobs.update(opt_in_knobs_for(provider))
    return sorted(k for k in knobs
                  if getattr(cargs, k, None) is not None
                  and getattr(cargs, k) != AS_RUN_VALUES.get(k, object()))


def density_of(spec):
    """``"sparse"`` or ``"dense"`` for a registered spec.

    Raises for anything unregistered or unmeasured. That is the point: density is
    measured boxes-per-panorama, not a setting, and the previous code silently
    treated an unknown model as dense — which would quietly move a headline, since
    only the sparse union feeds one.
    """
    entry = BY_SPEC.get(spec)
    if entry is None:
        raise KeyError(
            f"{spec!r} is not in the roster (rampnet/roster.py). Add an entry, or "
            f"pass a pool that excludes it.")
    if entry.density is None:
        raise ValueError(
            f"{spec!r} has no measured density yet, so it cannot join a witness pool: "
            f"a witness count is only meaningful against that model's own box rate. "
            f"Run it, read boxes/pano off null_recall.py, then set `density`.")
    return entry.density


def partition_by_density(specs):
    """``(sparse, dense)`` for an arbitrary pool, in the pool's own order."""
    sparse = tuple(s for s in specs if density_of(s) == "sparse")
    dense = tuple(s for s in specs if density_of(s) == "dense")
    return sparse, dense


#: Marks the generated roster table in a doc, so a test can find it and check it
#: still matches the registry. Prose that restates a roster count drifts silently —
#: docs/model_comparison.md said "all 8" and docs/replication.md "seven-model roster"
#: at the same time, and both were written by hand.
TABLE_MARKER = "<!-- roster-table: generated by `python -m rampnet.roster` -->"


def markdown_table():
    """The roster as a markdown table, for pasting under ``TABLE_MARKER`` in a doc.

    The first column is the leg's published name, not its ``label``: two legs of one
    model share a label, and a table with the same row twice is worse than no table.
    The last column is deliberately narrow -- "is this row in the tables below" --
    because off-roster covers two different situations (a write-up that has not landed
    yet, and a leg whose write-up is elsewhere in this doc), and which one applies is
    in the entry's note, not in a check mark.
    """
    rows = ["| leg | provider | density | joined | in the roster tables |",
            "| :--- | :--- | :--- | :--- | :--- |"]
    for c in ROSTER:
        scored = ("✅" if c.standing else
                  f"— study leg, scored in `{c.study}.md`" if c.study else
                  "— published, not in these tables")
        density = c.density or "not yet measured"
        rows.append(f"| `{published_name(c)}` | {c.provider} | {density} | "
                    f"{c.added} | {scored} |")
    return "\n".join(rows)


def pool_record(specs, cargs=None):
    """A JSON-able description of a model pool, to embed in an analysis artifact.

    Every published detections file already carries the detector ``signature`` that
    produced it; an analysis whose *item list* depends on which models ran needs the
    same treatment, or a verdict file can no longer be matched to the pool that
    generated its items.
    """
    specs = tuple(specs)
    sparse, dense = partition_by_density(specs)
    named = "WITNESS_POOL_46" if specs == WITNESS_POOL_46 else None
    return {"pool": named, "specs": list(specs),
            "labels": [label_for(s, cargs) for s in specs],
            "sparse": list(sparse), "dense": list(dense)}


if __name__ == "__main__":
    import sys
    # The table carries check marks, and a Windows console defaults to cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(TABLE_MARKER)
    print(markdown_table())
