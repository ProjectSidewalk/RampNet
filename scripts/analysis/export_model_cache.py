"""Publish the challenger detections so they stop living on one machine (#46, replication).

``.model_cache/`` holds every challenger's per-panorama detections — Gemini x2, Qwen x2,
Molmo, OWLv2, Grounding DINO across nine splits. They cost GPU-hours on Hyak and paid
API calls to produce, they are the input to ``fp_taxonomy.py``, ``silent_witness.py``,
``complementarity.py`` and ``null_recall.py``, and they are **git-ignored and
unpublished**. Every number those scripts produce is therefore reproducible only where
that directory happens to exist. ``docs/replication.md`` calls this blocker 1.

The cache is 18.8 MB — the same size class as ``analysis_out/op_cache``, which we
already commit for exactly this reason. The only real objection is its shape: 12,951
single-panorama shards keyed by an opaque SHA-1 of (label, signature, city, pano),
which is fine as a working cache and hostile as a published artifact — slow to check
out, and unreadable without reconstructing detector signatures.

So this consolidates it into **one JSON per (model, split)** — about 60 human-readable
files under ``benchmark/model_detections/`` — keyed by panorama id, with the detector's
signature recorded inside so the provenance survives.

    python scripts/analysis/export_model_cache.py --out benchmark/model_detections
    python scripts/analysis/export_model_cache.py --verify   # exported == cached

``--verify`` re-scores every split from the exported files and from ``.model_cache``
and asserts identical per-pano (TP, FP), because a published artifact that silently
differs from what produced the paper's numbers is worse than none. It fails rather
than passes when it had nothing to compare — a green run must mean "checked and
matched", never "found no cache and said nothing".

**``--models`` defaults to ``CHALLENGERS``, so a model outside that roster is neither
exported nor verified by the commands above.** Publishing an off-roster leg means
naming it explicitly, e.g.::

    python scripts/analysis/export_model_cache.py --models gemini:gemini-3.7-flash
    python scripts/analysis/export_model_cache.py --verify --models gemini:gemini-3.7-flash

and the exact command belongs in ``docs/replication.md`` beside the result, because
the default command will silently skip those files forever otherwise.

A **replicate** -- the same leg re-run at the same signature on another host, to show
the published numbers reproduce (``rampnet.roster.REPLICATES``) -- is published with the
same command plus ``--replicate <tag>``, which derives ``--out`` from the registry
(``roster.replicate_dir``) so the directory is never typed by hand::

    python scripts/analysis/export_model_cache.py --cache-dir <that run's cache> \
        --models vistas:curb-cut --splits richmond --replicate makelab2-a40-2026-09-20

Inside that directory the file is exactly a published file (same name, same header),
and ``--verify --replicate <tag>`` checks it the same way. The flag matters because of
the overwrite guard: a replicate has the published file's signature BY CONSTRUCTION, so
before PR #167 an export of the control's cache at the default ``--out`` replaced the
published 384 file's detections in place, ``collisions`` stayed empty and ``--verify``
then passed against the replaced file. ``export`` now refuses to overwrite a file whose
signature matches but whose detections do not, unless ``--replace`` says that is the
intent (a deliberate re-publication from a new cache, to be recorded next to the result).

Downstream code reads the export through :func:`load_detections`, preferring it over
``.model_cache`` when present, so a fresh clone works with no cache at all.
"""
import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "model_comparison"))

from rampnet import roster  # noqa: E402

from fp_taxonomy import CHALLENGERS, _compare_args  # noqa: E402
from miss_decomposition import ALL_SPLITS  # noqa: E402

PUBLISHED_DIR = os.path.join(REPO, "benchmark", "model_detections")


#: Filesystem-safe model id, e.g. ``IDEA-Research/grounding-dino-base`` ->
#: ``IDEA-Research__grounding-dino-base``. Defined in the roster so the test that
#: checks this directory against the registry can spell a filename without importing
#: the exporter; re-exported here because that is where callers look for it.
slug = roster.slug


def spec_label(spec, cargs):
    """The label a ``--models`` spec resolves to, WITHOUT building a detector.

    ``build_detector`` would give the same answer, but it imports the detector stack
    (torch, transformers). The whole point of publishing the detections is that a
    fresh clone can score them with neither, so the published path must not drag that
    import in. ``roster.label_for`` is that torch-free resolution, shared with every
    other caller; ``cargs`` is still consulted so a run with an overridden provider
    model labels itself with the model actually used.
    """
    return roster.label_for(spec, cargs)


def load_detections(label, city, published_dir=PUBLISHED_DIR, publish_as=None):
    """``{pano_id: [points]}`` from the published export, or ``None`` if absent.

    The published files are the replication path; ``.model_cache`` remains the working
    cache for runs that are still producing detections. Callers try this first so a
    clean clone needs no cache.
    """
    path = published_path(label, city, published_dir, publish_as)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["detections"]


def published_path(label, city, out_dir=PUBLISHED_DIR, publish_as=None):
    """Where one (model, split) export lives.

    ``publish_as`` exists because a model id is NOT always enough to name a leg.
    Claude (#122) was the first provider where one id yields several distinct
    legs — `claude-sonnet-5` at effort `low` and at effort `high` are different
    detections with different cache signatures — and both would land on
    ``claude-sonnet-5__annapolis.json``, the second silently overwriting the
    first. The cache LABEL must stay the bare model id (it is baked into the
    already-paid cache keys), so the distinguishing name belongs here, at
    publication time, and nowhere else.

    Callers should prefer ``publication_name`` to fill ``publish_as``: the registry
    already records every leg's published name, and a flag that has to be typed
    from memory is a flag that will one day not be."""
    return os.path.join(out_dir, f"{slug(publish_as or label)}__{city}.json")


def publication_name(spec, cargs, publish_as=None):
    """What this leg publishes under: the explicit flag, else the registry, else
    the plain label.

    Without this, re-exporting a pinned leg and forgetting ``--publish-as`` writes
    the bare model id — `claude-opus-5__annapolis.json` — which collides with
    nothing, so the overwrite guard stays quiet, and surfaces only later as a file
    that belongs to no registered leg. The registry knows the answer; this is the
    one place that writes the filename, so this is where it should ask.

    And when the registry knows the spec but none of its legs match the run's
    settings, this REFUSES rather than falling back to the plain label. Two ways
    that happens. Every leg of that model is pinned, so a run that matches none of
    them is either a new leg (name it with ``--publish-as``) or, far more likely,
    the right leg exported at the wrong flags: both Fable legs pin
    ``claude_serving_path=anthropic`` while the default is ``vertex``, so a plain
    ``--models claude:claude-fable-5`` used to write ``claude-fable-5__annapolis.json``
    with ``pins: {}`` and no error. The serving path is not in the cache key, so the
    lookup even succeeded. Or the model has a bare leg, but the run SETS an opt-in
    knob a sibling is pinned on, to a value no sibling registers: a bare name means
    every opt-in knob unset, so ``--vistas-input-size 512 512`` is not the 384 arm
    and must not be written as ``mask2former-vistas-curb-cut__richmond.json`` with
    ``input_size: [512, 512]`` inside (``roster.set_opt_in_knobs``, PR #167 M2).
    """
    if publish_as:
        return publish_as
    leg = roster.leg_for(spec, cargs)
    if leg is not None:
        return roster.published_name(leg)
    candidates = roster.legs_of(spec, cargs)
    if candidates:
        known = "; ".join(
            f"{roster.published_name(c)}: "
            + (", ".join(f"{k}={v}" for k, v in c.pins) or "(bare: every opt-in knob unset)")
            for c in candidates)
        set_knobs = roster.set_opt_in_knobs(cargs, candidates)
        pinned = {k for c in candidates for k, _ in c.pins}
        actual = ", ".join(
            f"{k}={getattr(cargs, k, None)}" for k in sorted(pinned | set(set_knobs)))
        unregistered = [k for k in set_knobs if k not in pinned]
        why = (f"this run sets {', '.join(unregistered)}, which no leg of it pins, so "
               f"it is not the bare leg either" if unregistered
               else f"this run sets {', '.join(set_knobs)}, a combination no leg pins, "
                    f"so it is not the bare leg either" if set_knobs
               else "every leg of it is pinned and none matches this run")
        raise ValueError(
            f"{spec!r} is registered, but {why} ({actual}). Refusing to publish it "
            f"as the bare label {spec_label(spec, cargs)!r}. Registered legs: {known}. "
            f"Pass the matching flags, or --publish-as to name a genuinely new leg.")
    return spec_label(spec, cargs)


def export(cache_dir, out_dir, splits, specs, allow_partial=False, overrides=None,
           publish_as=None, replace=False):
    """Consolidate ``.model_cache`` into one file per (model, split).

    A split whose cache is incomplete is REFUSED unless ``allow_partial``. A
    partial export is the dangerous artifact here: it looks like a finished split
    everywhere downstream (``load_detections`` returns only ``detections`` and
    drops ``n_uncached``; ``silent_witness`` narrows to the panos present without
    reporting a count), and ``--verify`` cannot catch it either, because a pano
    uncached at export time is absent from both sides and never compared. So the
    decision to publish a partial leg has to be made deliberately, not by default.

    ``overrides`` patches fields of the ``compare.py``-defaults namespace. Every
    field feeds the detector's cache signature, so an export must be run with the
    same settings as the run that produced the detections — e.g. the supervised
    YOLO pano arms (#51) ran ``--tiling none --yolo-imgsz 1280``, and an export at
    the defaults would rebuild a different signature and silently find no cache.

    An existing file is overwritten only when the write would change nothing. A file
    holding a DIFFERENT signature is another leg under this name and is refused
    outright; a file holding the SAME signature but different detections is a re-run
    of this leg (a replicate exported at the wrong ``--out``, or a genuinely new
    cache) and is refused unless ``replace``. Both land in ``collisions`` as
    ``(label, city, path, reason)`` with reason ``"signature"`` or ``"detections"``.
    """
    import compare as C
    from detectors import build_detector, parse_model_spec

    os.makedirs(out_dir, exist_ok=True)
    cache = C.DetectionCache(cache_dir, enabled=True)
    cargs = _compare_args(cache_dir)
    for k, v in (overrides or {}).items():
        setattr(cargs, k, v)
    written, skipped, partial, collisions = [], [], [], []
    if publish_as and len(specs) > 1:
        raise ValueError("--publish-as names ONE leg, so it cannot be combined with "
                         f"several --models specs (got {len(specs)}): every spec "
                         "would write to the same file.")
    for spec in specs:
        name = publication_name(spec, cargs, publish_as)
        leg = roster.leg_for(spec, cargs)
        pins = dict(leg.pins) if leg is not None else {}
        for city in splits:
            bundle = os.path.join(REPO, "benchmark", city)
            if not os.path.exists(os.path.join(bundle, "records.jsonl")):
                continue
            # unreviewed=True: a split staged ahead of its review (#159) exports its
            # detections over every record; there is no GT to restrict them to.
            unreviewed = not any(os.path.exists(os.path.join(bundle, n)) for n in
                                 ("verdicts.json", "bundle.json", "gt_source.json"))
            if unreviewed:
                records, _, _ = C.load_bundle(bundle, unreviewed=True)
                gts, pids = {}, list(records)
            else:
                records, verdicts, _ = C.load_bundle(bundle)
                gts = (C.load_manual_ground_truths(bundle) if verdicts is None
                       else C.ground_truths_from_verdicts(records, verdicts))
                pids = list(gts)
            provider, model_id = parse_model_spec(spec)
            label, det = build_detector(provider, model_id, records, cargs)
            sig = det.signature() if hasattr(det, "signature") else None
            if sig is None:
                continue
            dets, missing = {}, 0
            for pid in pids:
                pts = cache.get(C.cache_key(label, sig, city, pid))
                if pts is None:
                    missing += 1
                    continue
                dets[pid] = pts
            if not dets:
                skipped.append((label, city))
                continue
            if missing and not allow_partial:
                partial.append((label, city, len(dets), missing))
                continue
            path = published_path(label, city, out_dir, name)
            # Refuse to overwrite a DIFFERENT leg that happens to share this name.
            # Two legs of one model id (Claude at two effort levels) resolve to the
            # same filename, and a silent overwrite is the worst outcome available:
            # the file still looks complete, --verify still passes against whichever
            # leg was written last, and the other leg's numbers are simply gone.
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    existing = json.load(fh)
                existing_sig = existing.get("signature")
                if existing_sig is not None and existing_sig != sig:
                    collisions.append((label, city, path, "signature"))
                    continue
                # Same signature, different detections: a re-run of THIS leg. A
                # replicate has the published file's signature by construction, so
                # this is exactly what exporting the #163 control at the default
                # --out looked like, and it replaced 114 of 124 panos' detections
                # with `collisions=[]` (PR #167, M1). Refuse unless told otherwise.
                if existing.get("detections") != dets and not replace:
                    collisions.append((label, city, path, "detections"))
                    continue
            with open(path, "w", encoding="utf-8") as fh:
                # `pins` is the leg's identity as the registry states it. Every pin
                # used to be a signature field, so `signature` recorded them all by
                # construction; claude_serving_path (#156) is the first that is not
                # -- it changes who bills, not what was asked, so it is kept out of
                # the cache key on purpose. Recording the pins here keeps the
                # published file self-describing anyway, which is what lets a reader
                # tell a Vertex-served leg from a first-party one. Absent on files
                # published before this field existed; readers must tolerate that.
                json.dump({"model": label, "published_as": name,
                           "city": city, "signature": sig, "pins": pins,
                           "n_panos": len(dets), "n_uncached": missing,
                           "detections": dets}, fh, **DUMP_KW)
            written.append((label, city, len(dets), missing, os.path.getsize(path)))
    return written, skipped, partial, collisions


#: Exactly how a published file is serialized. Any writer must use these, or two
#: runs that agree on every value still produce different bytes.
DUMP_KW = {"separators": (",", ":"), "sort_keys": True}


def canonical_bytes(payload):
    """The published form of one export's payload."""
    return json.dumps(payload, **DUMP_KW).encode("utf-8")


def published_files(out_dir=PUBLISHED_DIR, replicates=True):
    """Every published detection file under ``out_dir``, sorted, as absolute paths.

    The top level holds one file per (leg, split). ``replicates/<tag>/`` holds a
    replicate's files (``rampnet.roster.REPLICATES``), which are published files
    in every respect but one: they are not legs, so anything that counts legs --
    the ledger count in ``docs/replication.md``, ``scoreboard.unregistered_exports``,
    the roster's orphan check -- enumerates the top level itself and must keep
    doing so. Everything that checks a file's FORM (canonical bytes, provenance
    header, structural soundness, pano coverage) wants both, which is the default.
    """
    top = glob.glob(os.path.join(out_dir, "*__*.json"))
    reps = glob.glob(os.path.join(out_dir, "replicates", "*", "*__*.json")) if replicates else []
    return sorted(top + reps)


def canonicalize(out_dir=PUBLISHED_DIR, write=False):
    """Bring published files up to the current envelope, without a cache.

    The detections are never touched -- only the metadata header around them. This
    exists because the header gains fields over time: ``published_as`` arrived with
    the Claude legs (#122), so the 110 files exported before it did not have it, and
    re-running the exporter on any of them would have produced a file that differed
    from the committed one. That is the thing docs/replication.md promises does not
    happen.

    The alternative was re-exporting from ``.model_cache``, which would mean finding
    the machine that produced each leg -- Hyak for the open detectors, makelab2 for
    the YOLO trio. Unnecessary: the serialization is deterministic (``DUMP_KW``), and
    for every one of those files the published name is recoverable from the file
    itself, so the result is byte-identical to what a real re-export would write.

    Returns ``(changed, unfixable)``. ``unfixable`` lists files whose published name
    cannot be derived -- ``slug(model)`` disagreeing with the filename means the file
    was published under a name only the run that made it knew, and guessing it is
    exactly the silent rename this whole mechanism exists to prevent.

    Covers the replicate files too (``published_files``): a replicate is a published
    file that happens to live one directory down, and it has to be provably what
    the exporter writes for the same reason (PR #167 m3c).
    """
    changed, unfixable = [], []
    for path in published_files(out_dir):
        raw = open(path, "rb").read()
        payload = json.loads(raw.decode("utf-8"))
        stem = os.path.basename(path).rpartition("__")[0]
        if "published_as" not in payload:
            if slug(payload["model"]) != stem:
                unfixable.append((os.path.basename(path), payload["model"]))
                continue
            payload["published_as"] = payload["model"]
        out = canonical_bytes(payload)
        if out != raw:
            changed.append(os.path.basename(path))
            if write:
                with open(path, "wb") as fh:
                    fh.write(out)
    return changed, unfixable


def verify(cache_dir, out_dir, splits, specs, overrides=None, publish_as=None):
    """Do the exported detections score identically to the cached ones?

    Returns ``(compared, problems, vacuous, unpublished)`` where ``compared``
    counts (model, split) pairs that actually had panos on both sides. A pair with
    nothing to compare is NOT a pass — see the ``vacuous`` bookkeeping below.
    ``overrides`` carries the producing run's signature knobs, exactly as in
    ``export``: verifying at the wrong ones finds no cache and compares nothing."""
    import compare as C
    from detectors import build_detector, parse_model_spec
    from rampnet.detection_eval import radius_sq_for, score_pano

    cache = C.DetectionCache(cache_dir, enabled=True)
    cargs = _compare_args(cache_dir)
    for k, v in (overrides or {}).items():
        setattr(cargs, k, v)
    rsq = radius_sq_for()
    problems, compared, vacuous, unpublished = [], 0, [], []
    for spec in specs:
        name = publication_name(spec, cargs, publish_as)
        for city in splits:
            bundle = os.path.join(REPO, "benchmark", city)
            if not os.path.exists(os.path.join(bundle, "records.jsonl")):
                continue
            records, verdicts, _ = C.load_bundle(bundle)
            gts = (C.load_manual_ground_truths(bundle) if verdicts is None
                   else C.ground_truths_from_verdicts(records, verdicts))
            provider, model_id = parse_model_spec(spec)
            label, det = build_detector(provider, model_id, records, cargs)
            sig = det.signature() if hasattr(det, "signature") else None
            if sig is None:
                continue
            pub = load_detections(label, city, out_dir, name)
            if pub is None:
                unpublished.append((label, city))
                continue
            # (tp, fp) per pano, compared as tuples. The old tp*1000+fp encoding
            # aliases once a split's FP count reaches 1000, and OWLv2 / Grounding
            # DINO run 7,300-9,700 detections per split -- an order of magnitude
            # past the modulus, so a compensating difference would have verified
            # as identical on exactly the legs with the most to hide.
            a, b, n = [], [], 0
            for pid, gt in gts.items():
                cached = cache.get(C.cache_key(label, sig, city, pid))
                if cached is None:
                    continue
                sa = score_pano(cached, gt, radius_sq=rsq)
                sb = score_pano(pub.get(pid, []), gt, radius_sq=rsq)
                a.append((pid, sa.tp, sa.fp))
                b.append((pid, sb.tp, sb.fp))
                n += 1
            if n == 0:
                # Nothing on the cache side: the old code counted this as a pass,
                # so a missing .model_cache printed a clean bill of health having
                # compared nothing at all.
                vacuous.append((label, city))
                continue
            compared += 1
            if a != b:
                diffs = sum(1 for x, y in zip(a, b) if x != y)
                problems.append(f"{label} / {city}: cached != published "
                                f"({diffs} of {n} panos differ)")
    return compared, problems, vacuous, unpublished


def build_parser():
    """The CLI as one object, so tests/test_roster.py can check that every
    signature-feeding default here matches ``roster.PROVIDER_DEFAULTS``."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cache-dir", default=os.path.join(REPO, ".model_cache"))
    p.add_argument("--out", default=PUBLISHED_DIR)
    p.add_argument("--splits", default=",".join(ALL_SPLITS))
    p.add_argument("--models", default=",".join(CHALLENGERS))
    p.add_argument("--verify", action="store_true",
                   help="Only check that the export scores identically to the cache.")
    p.add_argument("--allow-partial", action="store_true",
                   help="Publish a split whose cache is incomplete. Off by default: a "
                        "partial export looks complete to every downstream reader.")
    p.add_argument("--tiling", default="perspective", choices=["perspective", "none"],
                   help="Tiling mode of the run that produced the detections. It is part "
                        "of every detector's cache signature, so it must match the "
                        "producing run (the #51 YOLO pano arms ran --tiling none).")
    p.add_argument("--yolo-imgsz", type=int, default=1024,
                   help="YOLO inference imgsz of the producing run (signature field; "
                        "the #51 pano arms ran 1280).")
    p.add_argument("--claude-effort", default="low",
                   choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude reasoning effort of the producing run (signature field). "
                        "One model id yields a DIFFERENT leg per effort level, so this "
                        "must match the run or the export finds no cache.")
    p.add_argument("--claude-tool-choice", default="auto", choices=["auto", "forced"],
                   help="Claude tool choice of the producing run (signature field).")
    p.add_argument("--claude-max-tokens", type=int, default=None,
                   help="Claude max_tokens of the producing run. A signature field only "
                        "when it differs from the as-run 4096 (ClaudeDetector.signature), "
                        "so leave it unset for every leg except one that ran with it "
                        "raised: the effort=high legs of claude_effort_high ran 20000.")
    p.add_argument("--claude-serving-path", default="vertex",
                   choices=["vertex", "anthropic"],
                   help="Which account served the producing run. UNLIKE the two flags "
                        "above this is NOT a signature field -- the serving path does "
                        "not change the detections, so it plays no part in finding the "
                        "cache. It is here only so the registry lookup can match a leg "
                        "pinned on it (#156's Fable legs are), which is what lets the "
                        "filename come from the roster instead of a --publish-as typed "
                        "from memory.")
    p.add_argument("--vistas-input-size", type=int, nargs=2, metavar=("H", "W"),
                   default=None,
                   help="Input size the producing Vistas run overrode the processor "
                        "to (signature field, recorded only when set). Absent for the "
                        "published 384 arm; `1024 1024` addresses the resolution-parity "
                        "leg (#126, #163), which the registry pins on it, so the "
                        "filename again comes from the roster.")
    # The #276 Gemini knobs of the producing run (signature fields, recorded only
    # when set; None is as-run). A leg registered with one of these in ``pins`` is
    # matched on them, so the filename comes from the roster.
    _D = roster.PROVIDER_DEFAULTS
    p.add_argument("--gemini-temperature", type=float, default=_D["gemini_temperature"])
    p.add_argument("--definition", "--gemini-definition", dest="definition",
                   default=_D["definition"], metavar="NAME")
    p.add_argument("--prompt-body", default=_D["prompt_body"], metavar="NAME")
    p.add_argument("--gemini-confidence", action="store_const", const=True,
                   default=_D["gemini_confidence"])
    p.add_argument("--gemini-exemplars", default=_D["gemini_exemplars"], metavar="NAME")
    # #274: feeds the key through the confidence sentence, so it mirrors compare.py.
    p.add_argument("--gemini-target-noun", default=_D["gemini_target_noun"], metavar="TEXT")
    p.add_argument("--gemini-thinking-level", default=_D["gemini_thinking_level"],
                   choices=["minimal", "low", "medium", "high"])
    p.add_argument("--publish-as",
                   help="Filename stem for this leg, when the model id alone does not "
                        "identify it -- e.g. claude-sonnet-5 at two effort levels are two "
                        "legs that would otherwise both write claude-sonnet-5__<split>.json. "
                        "Names ONE leg, so it takes a single --models spec. The SAME value "
                        "must be passed to --verify.")
    p.add_argument("--replicate", metavar="TAG",
                   help="Publish (or --verify) a REPLICATE of a leg -- the same leg "
                        "re-run at the same signature on another host "
                        "(rampnet.roster.REPLICATES). Sets --out to the tag's "
                        "registered directory, benchmark/model_detections/replicates/"
                        "<tag>, so the path is never typed by hand and the replicate "
                        "cannot land on the published file it replicates. Refuses to be "
                        "combined with an explicit --out.")
    p.add_argument("--replace", action="store_true",
                   help="Overwrite a published file whose signature matches this run "
                        "but whose detections do not. Off by default: that shape is a "
                        "replicate exported at the wrong --out, or a new cache for a leg "
                        "whose numbers are already quoted, and either way it must be a "
                        "decision, not a side effect. Record why next to the result.")
    p.add_argument("--canonicalize", action="store_true",
                   help="Bring the published files up to the current metadata "
                        "envelope and exit. Touches no detections and needs no "
                        "cache. Reports what would change; add --write to apply.")
    p.add_argument("--write", action="store_true",
                   help="With --canonicalize, actually rewrite the files.")
    return p


def signature_overrides(args):
    """The parsed flags that patch the ``compare.py``-defaults namespace: the producing
    run's signature knobs, plus the serving path so ``roster.leg_for`` can match a leg
    pinned on it. A flag left out of here is parsed and then ignored, so the export
    rebuilds the default signature and finds no cache for that leg."""
    return {"tiling": args.tiling, "yolo_imgsz": args.yolo_imgsz,
            "claude_effort": args.claude_effort,
            "claude_tool_choice": args.claude_tool_choice,
            "claude_max_tokens": args.claude_max_tokens,
            "vistas_input_size": args.vistas_input_size,
            "gemini_temperature": args.gemini_temperature,
            "definition": args.definition,
            "prompt_body": args.prompt_body,
            "gemini_confidence": args.gemini_confidence,
            "gemini_exemplars": args.gemini_exemplars,
            "gemini_thinking_level": args.gemini_thinking_level,
            "gemini_target_noun": args.gemini_target_noun,
            # Not a signature field, so it does not affect the cache lookup --
            # it is here purely so leg_for() can match a leg pinned on it.
            "claude_serving_path": args.claude_serving_path}


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)

    if args.replicate:
        # An explicit --out beside --replicate is two answers to one question; the
        # registry's is the one the tests check, so refuse rather than pick.
        if args.out != PUBLISHED_DIR:
            p.error("--replicate derives --out from the registry; do not pass both")
        rep = roster.REPLICATES_BY_TAG.get(args.replicate)
        if rep is None:
            p.error(f"--replicate {args.replicate!r} is not registered; known tags: "
                    f"{', '.join(sorted(roster.REPLICATES_BY_TAG)) or '(none)'}. "
                    f"Add it to rampnet.roster.REPLICATES first.")
        args.out = roster.replicate_dir(rep, PUBLISHED_DIR)

    if args.canonicalize:
        changed, unfixable = canonicalize(args.out, write=args.write)
        for name, model in unfixable:
            print(f"  FAIL {name}: published under a name not derivable from "
                  f"model {model!r} -- re-export it from the cache that made it")
        verb = "rewrote" if args.write else "would rewrite"
        print(f"{verb} {len(changed)} file(s); {len(unfixable)} need a real re-export")
        return 1 if unfixable else 0

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    specs = [s.strip() for s in args.models.split(",") if s.strip()]
    overrides = signature_overrides(args)

    if args.replicate:
        # A tag's directory holds ONLY the leg and splits the registry says it
        # replicates (tests/test_roster.py checks the directory against that), so
        # refuse anything else up front rather than leave a stray file for the
        # test to find.
        rep = roster.REPLICATES_BY_TAG[args.replicate]
        cargs = _compare_args(args.cache_dir)
        for k, v in overrides.items():
            setattr(cargs, k, v)
        wrong = sorted({publication_name(spec, cargs, args.publish_as) for spec in specs}
                       - {rep.of})
        if wrong:
            p.error(f"--replicate {args.replicate} replicates {rep.of!r}, not "
                    f"{', '.join(repr(w) for w in wrong)}")
        extra = [c for c in splits if c not in rep.splits]
        if extra:
            p.error(f"--replicate {args.replicate} is registered for "
                    f"{', '.join(rep.splits)}, not {', '.join(extra)}; add the split "
                    f"to its REPLICATES entry first")

    if args.verify:
        compared, problems, vacuous, unpublished = verify(
            args.cache_dir, args.out, splits, specs, overrides, args.publish_as)
        print(f"compared {compared} (model, split) pair(s) against {args.cache_dir}")
        # ASCII only on this path: the failure branch used to print a U+2717 and
        # die with UnicodeEncodeError on a cp1252 console, i.e. exactly when it had
        # something to say (PR #167, n4).
        for msg in problems:
            print(f"  FAIL {msg}")
        for label, city in vacuous:
            print(f"  ! {label} / {city}: published, but the cache has none of its "
                  f"panos -- NOTHING was compared")
        for label, city in unpublished:
            print(f"  - {label} / {city}: no published export to check")
        if problems:
            print(f"{len(problems)} MISMATCH(ES)")
            return 1
        if compared == 0:
            # The whole point of --verify is proving the published files match what
            # produced the numbers. With nothing compared it proves nothing, and
            # printing a pass here is worse than printing nothing.
            print("NOTHING VERIFIED: no (model, split) pair had panos on both sides. "
                  "Point --cache-dir at the cache that produced the export.")
            return 1
        if vacuous:
            print(f"{len(vacuous)} published pair(s) had NO cached panos to check "
                  f"against -- they are unverified, not verified.")
        print(f"{compared} pair(s): published detections score IDENTICALLY to the cache")
        return 1 if vacuous else 0

    written, skipped, partial, collisions = export(
        args.cache_dir, args.out, splits, specs, allow_partial=args.allow_partial,
        overrides=overrides, publish_as=args.publish_as, replace=args.replace)
    total = sum(w[4] for w in written)
    print(f"wrote {len(written)} file(s), {total/1e6:.1f} MB total -> {args.out}\n")
    print(f"{'model':>42} {'split':>20} {'panos':>6} {'uncached':>9} {'KB':>7}")
    for label, city, n, missing, size in written:
        flag = "  <-- PARTIAL" if missing else ""
        print(f"{label:>42} {city:>20} {n:>6} {missing:>9} {size/1024:>7.0f}{flag}")
    for label, city in skipped:
        print(f"  (no cache: {label} / {city})")
    for label, city, n, missing in partial:
        print(f"  REFUSED (incomplete): {label} / {city} -- {n} cached, {missing} "
              f"uncached. Finish the leg, or pass --allow-partial to publish it "
              f"anyway and say so where the numbers are quoted.")
    for label, city, path, reason in collisions:
        if reason == "signature":
            print(f"  REFUSED (name collision): {label} / {city} -- {path} already "
                  f"holds a DIFFERENT leg's detections (its recorded signature does "
                  f"not match this run's). One model id can be several legs; give "
                  f"this one a distinct --publish-as instead of overwriting the other.")
        else:
            print(f"  REFUSED (same leg, different detections): {label} / {city} -- "
                  f"{path} already holds this leg (same signature) with detections "
                  f"that differ from this cache's. If this is a replicate, publish it "
                  f"with --replicate <tag>; if it really is a re-publication of the "
                  f"leg, pass --replace and record why beside the numbers it moves.")
    if collisions:
        return 1
    if any(w[3] for w in written):
        print("\nNOTE: a partial export is indistinguishable from a complete one "
              "downstream (load_detections drops n_uncached, and --verify never "
              "compares a pano the cache lacks). Record the gap next to the result.")
    print(f"\nNow run --verify before committing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
