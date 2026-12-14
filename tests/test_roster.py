"""The challenger registry (#122): its invariants, and the freeze it exists to hold.

The tests that matter here are the ones about ``WITNESS_POOL_46``. Everything else
in this file is ordinary consistency checking; those are a guard on a finished human
pass, and the failure they prevent is silent — the numbers simply change.
"""
import json
import os
import pathlib

import pytest

from rampnet import roster

REPO = pathlib.Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# The freeze
# --------------------------------------------------------------------------- #
def test_the_46_witness_pool_is_exactly_what_the_human_pass_ran_against():
    """The #46 tagging verdicts are only meaningful against the item list that
    produced them, and that list is a function of this pool. It is written out
    literally in roster.py rather than derived, so that adding a challenger cannot
    move it; this pins the literal."""
    assert roster.WITNESS_POOL_46 == (
        "gemini:gemini-3.6-flash",
        "gemini:gemini-3.1-pro-preview",
        "qwen:Qwen/Qwen3-VL-8B-Instruct",
        "qwen:Qwen/Qwen3-VL-32B-Instruct",
        "molmo:allenai/Molmo2-8B",
        "owlv2",
        "gdino",
    )


def test_the_witness_pool_is_not_derived_from_the_standing_roster():
    """The point of the freeze is that these two can diverge. They happen to be
    equal today; a test that asserted equality would re-create exactly the coupling
    #122 removed, so assert the weaker, permanent property instead."""
    assert set(roster.WITNESS_POOL_46) <= {c.spec for c in roster.ROSTER}


def test_the_committed_silent_witness_artifact_records_the_frozen_pool():
    """An analysis whose item list depends on which models ran has to say which
    models ran, or a verdict file cannot be matched to the pool that made its items."""
    data = json.loads((REPO / "analysis_out" / "silent_witness.json").read_text("utf-8"))
    assert data["models"]["pool"] == "WITNESS_POOL_46"
    assert tuple(data["models"]["specs"]) == roster.WITNESS_POOL_46


def test_the_committed_verdicts_still_match_the_gallery_they_were_made_on():
    """The end of the chain the freeze protects: 50 tagged items, one manifest
    digest. If a roster change ever reaches this, these stop agreeing."""
    base = REPO / "benchmark" / "miss_taxonomy_46"
    verdicts = json.loads((base / "silent__jonf.json").read_text("utf-8"))
    manifest = json.loads((base / "silent_gallery" / "manifest.json").read_text("utf-8"))
    assert verdicts["manifest_digest"] == manifest["digest"]
    assert verdicts["n_items"] == verdicts["n_tagged"] == manifest["n"] == 50
    assert set(verdicts["verdicts"]) == set(manifest["items"])


# --------------------------------------------------------------------------- #
# The docs say what the registry says
# --------------------------------------------------------------------------- #
def test_the_roster_table_in_the_docs_matches_the_registry():
    """The anti-drift mechanism for the docs is this test, not anyone's discipline.
    Before #122 the roster count was hand-written in four files and two of them
    disagreed — "all 8" in model_comparison.md against "seven-model roster" in
    replication.md — while a ninth leg sat published in the repo."""
    doc = (REPO / "docs" / "model_comparison.md").read_text("utf-8")
    assert roster.TABLE_MARKER in doc, (
        "the generated roster table is gone from docs/model_comparison.md; "
        "regenerate it with `python -m rampnet.roster`")
    after = doc.split(roster.TABLE_MARKER, 1)[1].lstrip("\n")
    table = "\n".join(_table_lines(after))
    assert table == roster.markdown_table(), (
        "docs/model_comparison.md's roster table is stale; regenerate with "
        "`python -m rampnet.roster`")


def _table_lines(text):
    for line in text.splitlines():
        if not line.startswith("|"):
            return
        yield line


# --------------------------------------------------------------------------- #
# Registry consistency
# --------------------------------------------------------------------------- #
def test_a_bare_spec_names_exactly_one_leg():
    """One spec can name several legs once a pin is involved, but only one of them is
    what running that spec with no extra flags reproduces."""
    default = [c.spec for c in roster.ROSTER if roster.is_default_leg(c)]
    assert len(default) == len(set(default))
    assert set(roster.BY_SPEC) == set(default)


def test_published_names_are_unique():
    """These are filenames. A collision does not raise -- the second leg overwrites
    the first, leaving a file that still looks complete and still passes --verify.
    That is exactly how the two claude-sonnet-5 legs collided (#122)."""
    names = [roster.published_name(c) for c in roster.ROSTER]
    assert len(names) == len(set(names))


def test_a_pinned_leg_is_published_under_a_name_that_says_so():
    """If a pin changes the detections, the filename has to change with it, or the
    directory claims one set of detections is the whole model. The value is spelled
    by ``pin_token``: a scalar as itself, a size as ``1024x1024`` (#163)."""
    for c in roster.ROSTER:
        if not c.pins:
            continue
        assert c.published_as, c.spec
        for _, value in c.pins:
            assert roster.pin_token(value) in c.published_as, (c.published_as, c.pins)


def test_pin_token_spells_a_size_as_a_filename_and_a_scalar_as_itself():
    assert roster.pin_token("low") == "low"
    assert roster.pin_token((1024, 1024)) == "1024x1024"
    assert roster.pin_token([1024, 1024]) == "1024x1024"
    assert roster.pin_token(True) == "on"          # a store_const flag (#276 --gemini-confidence)
    assert roster.pin_token(False) == "off"


def test_every_leg_of_a_pinned_model_is_qualified():
    """Half-qualified is worse than unqualified: a bare `claude-sonnet-5__annapolis`
    sitting next to `claude-sonnet-5-effort-high__annapolis` reads as the model
    rather than as one of its legs.

    The exception (#163): a sibling pinned only on an OPT-IN knob -- default
    ``None``, absent from the signature unless set -- leaves the bare leg bare.
    ``mask2former-vistas-curb-cut__richmond.json`` carries no ``input_size`` key
    and its 1024x1024 sibling does, so the two files describe themselves; renaming
    the published one would orphan every reference to it for no information."""
    for c in roster.ROSTER:
        if roster.needs_qualified_name(c):
            assert c.published_as, (c.label, "pinned, or a sibling is pinned on a "
                                             "knob that is always in the signature")
        else:
            assert not c.pins, c.label                # a pinned leg always qualifies
    # The rule, on the two cases it was written for.
    by = roster.BY_PUBLISHED
    assert roster.needs_qualified_name(by["claude-opus-5-effort-low"])
    assert roster.needs_qualified_name(by["mask2former-vistas-curb-cut-1024x1024"])
    assert not roster.needs_qualified_name(by["mask2former-vistas-curb-cut"])
    assert roster.is_opt_in_pin("vistas_input_size")
    assert not roster.is_opt_in_pin("claude_effort")
    assert not roster.is_opt_in_pin("no_such_knob")


def test_a_run_that_sets_two_opt_in_knobs_resolves_to_the_leg_pinning_both():
    """#276 Step 5: ``--gemini-confidence`` alone is the zs+conf leg; with
    ``--definition expert`` as well it is the expert leg, although the confidence-only
    sibling's one pin also matches. The first-match rule exported the alt arm under the
    zs+conf name (refused on the signature collision); the most specific leg wins now.
    A set opt-in knob that NO sibling pins is a leg nobody registered, so the answer
    is ``None`` (the #286 review found a thinking-level run resolving to the
    expert+confidence leg, whose signature it does not share); a knob of another
    provider is not in the signature and is ignored."""
    class _Args:
        gemini_confidence = None
        definition = None
        gemini_exemplars = None
        gemini_thinking_level = None
        gemini_temperature = None
        vistas_input_size = None

    a = _Args()
    a.gemini_confidence = True
    assert roster.leg_for("gemini:gemini-4-argon", a).published_as == "gemini-4-argon-confidence-on"
    a.definition = "expert"
    assert (roster.leg_for("gemini:gemini-4-argon", a).published_as
            == "gemini-4-argon-definition-expert-confidence-on")
    a.vistas_input_size = [512, 512]                 # another provider's knob: ignored
    assert (roster.leg_for("gemini:gemini-4-argon", a).published_as
            == "gemini-4-argon-definition-expert-confidence-on")
    a.gemini_thinking_level = "high"                 # set, pinned by no registered leg
    assert roster.leg_for("gemini:gemini-4-argon", a) is None
    assert roster.set_opt_in_knobs(a, roster.legs_of("gemini:gemini-4-argon")) == [
        "definition", "gemini_confidence", "gemini_thinking_level"]
    for knob, value in (("gemini_temperature", 1.0), ("gemini_exemplars", "ex1"),
                        ("gemini_thinking_level", "high"), ("definition", "expert")):
        c = _Args()
        setattr(c, knob, value)                      # alone, on a model with no such leg
        assert roster.leg_for("gemini:gemini-3.6-flash", c) is None, knob
    assert roster.opt_in_knobs_for("gemini") == [
        "definition", "gemini_confidence", "gemini_exemplars", "gemini_target_noun",
        "gemini_temperature", "gemini_thinking_level", "prompt_body"]
    assert roster.opt_in_knobs_for("vistas") == ["vistas_input_size", "vistas_revision"]
    assert "definition" in roster.opt_in_knobs_for("qwen")
    assert roster.opt_in_knobs_for("yolo") == []
    b = _Args()
    assert roster.leg_for("gemini:gemini-4-argon", b).published_as is None   # the bare leg
    b.gemini_temperature = 0.0                       # the as-run value, spelled out
    assert roster.leg_for("gemini:gemini-4-argon", b).published_as is None   # still bare
    assert roster.set_opt_in_knobs(b, roster.legs_of("gemini:gemini-4-argon")) == []
    b.gemini_temperature = 1.0
    assert roster.leg_for("gemini:gemini-4-argon", b) is None


def test_an_unregistered_prompt_body_run_resolves_to_no_leg():
    """--prompt-body (#276 whole-prompt arm) is opt-in for every provider that takes
    --definition, so a run that sets it and no leg registers is refused by the exporter
    (``None``), never exported under the bare or a definition leg's name."""
    import argparse
    for provider in ("gemini", "claude", "qwen", "molmo"):
        assert "prompt_body" in roster.opt_in_knobs_for(provider), provider
    assert roster.is_opt_in_pin("prompt_body")
    for spec in ("gemini:gemini-4-argon", "gemini:gemini-3.8-flash", "claude:claude-opus-5",
                 "qwen:Qwen/Qwen3-VL-32B-Instruct"):
        base = argparse.Namespace(**roster.PROVIDER_DEFAULTS)
        assert roster.leg_for(spec, base) is not None, spec          # the bare leg
        base.prompt_body = "prompt276-argon-r1"
        assert roster.leg_for(spec, base) is None, spec
    # beside confidence (which a registered leg pins) it is still nobody's leg
    a = argparse.Namespace(**roster.PROVIDER_DEFAULTS)
    a.gemini_confidence, a.prompt_body = True, "prompt276-argon-r1"
    assert roster.leg_for("gemini:gemini-4-argon", a) is None


def test_as_run_values_match_the_detectors():
    """``AS_RUN_VALUES`` is what lets ``--gemini-temperature 0.0`` export as the bare leg;
    the detector decides what stays out of the signature, so the two must agree, or an
    explicit as-run value is refused (#286 re-review) or, worse, a deviating one reads
    as bare."""
    import sys
    sys.path.insert(0, str(REPO / "scripts" / "model_comparison"))
    import detectors  # noqa: E402

    assert roster.AS_RUN_VALUES == {
        "gemini_temperature": detectors.GEMINI_AS_RUN_TEMPERATURE,
        "claude_image_format": detectors.CLAUDE_AS_RUN_IMAGE_FORMAT,
        "claude_max_tokens": detectors.CLAUDE_AS_RUN_MAX_TOKENS,
    }
    assert detectors.CLAUDE_AS_RUN_TEMPERATURE is None     # None is "unset" already
    for k in roster.AS_RUN_VALUES:
        assert roster.is_opt_in_pin(k), k


def test_the_parity_leg_is_reached_only_with_its_pin_and_in_every_spelling():
    """The 1024 arm and the 384 arm share a spec and a label. A bare spec, or one
    with the size unset, is the 384 leg; the size set is the parity leg -- whether
    it arrives as the registry's tuple, argparse's list, or JSON's list (#163).

    And a size that is SET but that no leg registers is neither: a bare name means
    every opt-in knob unset, so [512, 512] must resolve to no leg at all rather than
    to the 384 one (PR #167 M2 -- this test used to assert the opposite, and the
    exporter wrote `mask2former-vistas-curb-cut__richmond.json` with
    `input_size: [512, 512]` inside)."""
    class _Args:
        vistas_input_size = None
    assert roster.leg_for("vistas:curb-cut", _Args()).published_as is None
    assert roster.leg_for("vistas:curb-cut").published_as is None      # cargs None
    for size in ((1024, 1024), [1024, 1024]):
        _Args.vistas_input_size = size
        leg = roster.leg_for("vistas:curb-cut", _Args())
        assert leg.published_as == "mask2former-vistas-curb-cut-1024x1024"
    _Args.vistas_input_size = [512, 512]
    assert roster.leg_for("vistas:curb-cut", _Args()) is None
    assert roster.set_opt_in_knobs(_Args(), roster.legs_of("vistas:curb-cut")) == [
        "vistas_input_size"]
    _Args.vistas_input_size = None
    assert roster.set_opt_in_knobs(_Args(), roster.legs_of("vistas:curb-cut")) == []
    assert roster.set_opt_in_knobs(None, roster.legs_of("vistas:curb-cut")) == []
    assert roster.pin_value([1024, 1024]) == roster.pin_value((1024, 1024))
    assert roster.pin_value("low") == "low"


def test_a_set_non_opt_in_knob_still_reaches_a_bare_leg():
    """The M2 guard is about OPT-IN knobs only. A model whose siblings are pinned on
    a knob that is always in the signature (Claude's effort) has no bare leg to
    protect -- every leg is qualified -- and a model with no pinned sibling at all
    must keep resolving to its bare leg whatever `cargs` carries, or the guard
    would turn every ordinary export into a refusal."""
    class _Args:
        claude_effort = "medium"
        vistas_input_size = [512, 512]
    # No sibling of gemini-3.6-flash pins anything, so cargs is irrelevant.
    leg = roster.leg_for("gemini:gemini-3.6-flash", _Args())
    assert leg is not None and not leg.pins
    assert roster.set_opt_in_knobs(_Args(), roster.legs_of("gemini:gemini-3.6-flash")) == []
    # Claude: every leg pinned on a non-opt-in knob, no bare leg -- None, as before.
    assert roster.leg_for("claude:claude-sonnet-5", _Args()) is None


def test_every_published_filename_round_trips_to_its_model_and_city():
    """Published detections are ``{slug(label)}__{city}.json``, read back by splitting
    on the LAST ``__``. Most labels are HF ids whose ``/`` already slugs to ``__``
    (``Qwen__Qwen3-VL-8B-Instruct__richmond.json``), so containing the separator is
    the convention, not a bug — what must hold is that the split still recovers the
    right city, which fails the moment a *city* name gains a ``__``."""
    import re
    cities = ("richmond", "bend", "clovis", "morgantown", "annapolis", "paterson",
              "gainesville", "budapest_district5", "sao_paulo", "manual_gold")
    for c in roster.ROSTER:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "__", c.label)
        for city in cities:
            model_part, _, city_part = f"{slug}__{city}".rpartition("__")
            assert city_part == city, (c.label, city)
            assert model_part == slug, (c.label, city)


def test_every_entry_label_is_what_label_for_resolves():
    """`label` is data used to render the docs table; `label_for` is what the export
    path actually calls. They must not be two answers to one question."""
    for c in roster.ROSTER:
        assert roster.label_for(c.spec) == c.label, c.spec


def test_challengers_are_the_standing_roster_without_rampnet():
    assert "rampnet" not in roster.CHALLENGERS
    assert roster.SCORED_SPECS == ("rampnet",) + roster.CHALLENGERS
    assert all(roster.BY_SPEC[s].standing for s in roster.CHALLENGERS)


def test_sparse_and_dense_partition_the_standing_challengers():
    assert set(roster.SPARSE) | set(roster.DENSE) == set(roster.CHALLENGERS)
    assert not set(roster.SPARSE) & set(roster.DENSE)


def test_the_open_vocabulary_detectors_are_the_dense_ones():
    """Density is measured boxes/pano, not a preference: the open-vocab detectors sit
    at 55-88 against everything else's 1-4."""
    assert set(roster.DENSE) == {"owlv2", "gdino"}


def test_off_roster_entries_are_published_but_not_scored():
    assert roster.OFF_ROSTER, "gemini-3.7-flash should be registered (#120)"
    for c in roster.OFF_ROSTER:
        assert not c.standing
        # By entry, not by spec: a standing=False pinned leg can share its spec with
        # the standing bare leg of the same model (#276 Step 5's confidence legs).
        assert c not in roster.SCORED


def test_study_legs_are_registered_published_and_off_the_board():
    """A study leg (#276 Step 5) is standing=False, pinned, names its study doc, and is
    not a seed leg; the scoreboard and the Laurens record skip it (their own tests)."""
    assert sum(c.study == "vlm_prompt_276" for c in roster.STUDY_LEGS) == 7
    assert sum(c.study == "claude_effort_high" for c in roster.STUDY_LEGS) == 1
    for c in roster.STUDY_LEGS:
        assert not c.standing and c.pins and not c.seed_of, c.published_as
        assert (REPO / "docs" / f"{c.study}.md").exists(), c.study
        assert c in roster.OFF_ROSTER and c not in roster.SCORED


def test_every_entry_records_when_it_joined():
    for c in roster.ROSTER:
        assert c.added and len(c.added) == 10, c.spec
        assert c.note, c.spec


# --------------------------------------------------------------------------- #
# The registry and the published detections are the same statement
# --------------------------------------------------------------------------- #
DETECTIONS = REPO / "benchmark" / "model_detections"


def _published_files(replicates=False):
    """Published detection files, as paths relative to ``DETECTIONS``.

    Top level only by default: those are the LEGS' files, and the orphan check
    below is a statement about legs. ``replicates=True`` adds
    ``replicates/<tag>/*__*.json`` for checks about a file's own header, which a
    replicate has to pass exactly as the file it replicates does (PR #167 m3c)."""
    files = list(DETECTIONS.glob("*__*.json"))
    if replicates:
        files += DETECTIONS.glob("replicates/*/*__*.json")
    return sorted(p.relative_to(DETECTIONS).as_posix() for p in files)


def test_every_published_detections_file_belongs_to_a_registered_leg():
    """The registry claims to be every model the benchmark knows about. This is that
    claim, checked against the directory rather than against prose.

    It caught the gap it was written for: the registry covered 78 of 112 files. The
    three supervised YOLO arms (30 files, #51) and the four annapolis Claude legs (4
    files, #122) were published, scored and written up while the one place that is
    supposed to list them said nothing about them.
    """
    known = {roster.slug(roster.published_name(c)) for c in roster.ROSTER}
    orphans = sorted({f.rsplit("__", 1)[0] for f in _published_files(replicates=False)}
                     - known)
    assert not orphans, (
        "published detections with no roster entry: " + ", ".join(orphans) +
        " -- add them to rampnet/roster.py")


def test_every_registered_leg_has_published_detections():
    """The other direction. An entry with no files is a model someone meant to run,
    or a name that drifted from the filename it is supposed to predict."""
    missing = [roster.published_name(c) for c in roster.PUBLISHED
               if not list(DETECTIONS.glob(roster.published_filename(c, "*")))]
    assert not missing, "registered but nothing published: " + ", ".join(missing)


def test_rampnet_is_the_only_roster_member_without_detections():
    """It is read from each bundle's committed records.jsonl and carries no detector
    signature, which is why it is the one row with no file here."""
    assert {c.spec for c in roster.ROSTER} - {c.spec for c in roster.PUBLISHED} == {"rampnet"}


def test_each_published_file_names_the_leg_it_says_it_is():
    """The filename, the `published_as` recorded inside, and the registry all have to
    agree, or a file can be renamed into a different leg's identity. A replicate's
    file is held to the same header as the leg it replicates, so it is checked here
    too (PR #167 m3c)."""
    files = _published_files(replicates=True)
    assert any(f.startswith("replicates/") for f in files)
    for rel in files:
        name = rel.rpartition("/")[2]
        city = name.rpartition("__")[2][:-len(".json")]
        entry = next((c for c in roster.ROSTER
                      if roster.published_filename(c, city) == name), None)
        assert entry is not None, rel
        payload = json.loads((DETECTIONS / rel).read_text("utf-8"))
        assert payload["model"] == entry.label, name
        assert payload.get("published_as", entry.label) == roster.published_name(entry), name
        assert payload["signature"]["model_id"] == entry.label, name
        for key, value in entry.pins:
            # claude_effort -> effort; a provider-less pin (definition, #276) keeps its
            # name, and lives in the file's `pins` since the signature carries the
            # resolved text under `prompt`, not the short name.
            sig_key = key.split("_", 1)[1] if "_" in key else key
            if sig_key in payload["signature"]:
                # pin_value: JSON gives the 1024x1024 size back as a list.
                assert (roster.pin_value(payload["signature"][sig_key])
                        == roster.pin_value(value)), (name, key)
            else:
                # A pin that is NOT a signature field (claude_serving_path, #156:
                # it changes who bills, not what was asked, so it is deliberately
                # kept out of the cache key). The file still has to name it, or
                # nothing in the published artifact distinguishes a Vertex-served
                # leg from a first-party one. `pins` is absent on files published
                # before that field existed — those legs pin only signature
                # fields, so they never reach this branch.
                assert payload.get("pins", {}).get(key) == value, (name, key)


# --------------------------------------------------------------------------- #
# Replicates: the same leg again, elsewhere -- registered, and the same header
# --------------------------------------------------------------------------- #
REPLICATES_DIR = DETECTIONS / "replicates"


def test_every_replicate_directory_is_registered_and_vice_versa():
    """A replicate is published under its tag's directory. A directory nobody
    registered is a stray run; a registered tag with no directory is a run that
    was meant to be published and was not -- the #163 failure mode."""
    on_disk = (sorted(p.name for p in REPLICATES_DIR.iterdir() if p.is_dir())
               if REPLICATES_DIR.exists() else [])
    assert on_disk == sorted(roster.REPLICATES_BY_TAG), (on_disk, list(roster.REPLICATES_BY_TAG))
    # Nothing sits directly under replicates/: a file there belongs to no tag, so
    # no registry entry says what it is (PR #167 m3d).
    if REPLICATES_DIR.exists():
        assert [p.name for p in REPLICATES_DIR.iterdir() if not p.is_dir()] == []
    for rep in roster.REPLICATES:
        assert rep.of in roster.BY_PUBLISHED, rep.tag
        assert rep.added and len(rep.added) == 10 and rep.note, rep.tag
        assert rep.splits, rep.tag
        # A tag's directory holds EXACTLY the (rep.of, rep.splits) files: each one
        # present, and nothing else -- a second leg or an extra split in there would
        # be a run the registry does not describe.
        expected = sorted(roster.replicate_filename(rep, city) for city in rep.splits)
        assert sorted(p.name for p in (REPLICATES_DIR / rep.tag).iterdir()) == expected, rep.tag


def test_a_replicate_shares_the_header_of_the_leg_it_replicates():
    """What makes it a replicate rather than a leg: the same model, the same
    published name and the SAME signature (so the same cache key). Only the
    detections may differ, and that difference is the result it records."""
    for rep in roster.REPLICATES:
        leg = roster.BY_PUBLISHED[rep.of]
        for city in rep.splits:
            original = json.loads((DETECTIONS / roster.published_filename(leg, city))
                                  .read_text("utf-8"))
            copy = json.loads((REPLICATES_DIR / rep.tag / roster.replicate_filename(rep, city))
                              .read_text("utf-8"))
            for key in ("model", "published_as", "city", "signature"):
                assert copy[key] == original[key], (rep.tag, city, key)
            # `pins` is absent on files published before the field existed (#156).
            assert copy.get("pins", {}) == original.get("pins", {}), (rep.tag, city)
            assert copy["n_uncached"] == 0 and copy["n_panos"] == original["n_panos"]
            assert set(copy["detections"]) == set(original["detections"])


def test_a_replicate_carries_the_bare_leg_s_signature_and_no_pinned_sibling_s():
    """What "a replicate is not a leg" actually means, checked on the files: the
    replicate's recorded signature is the BARE leg's -- it names no pinned sibling,
    because every pinned sibling's pins, read as signature fields, fail to match it
    -- and its `published_as` is the bare leg's publication name. The earlier form
    of this test (`rep.tag not in BY_PUBLISHED`, and `replicate_dir` restated)
    could not fail (PR #167 m4)."""
    for rep in roster.REPLICATES:
        leg = roster.BY_PUBLISHED[rep.of]
        if leg.pins:
            continue    # a replicate of a PINNED leg: the test below covers it
        siblings = [c for c in roster.ROSTER if c.label == leg.label and c.pins]
        assert siblings, (rep.tag, "no pinned sibling: the property is vacuous here")
        for city in rep.splits:
            payload = json.loads((REPLICATES_DIR / rep.tag / roster.replicate_filename(rep, city))
                                 .read_text("utf-8"))
            sig = payload["signature"]
            assert payload["published_as"] == roster.published_name(leg), (rep.tag, city)
            assert payload.get("pins", {}) == {}, (rep.tag, city)
            for sib in siblings:
                matched = all(
                    roster.pin_value(sig.get(k.split("_", 1)[1])) == roster.pin_value(v)
                    for k, v in sib.pins)
                assert not matched, (rep.tag, city, sib.published_as,
                                     "the replicate's signature is a pinned sibling's")
            # ...and, for the opt-in pins specifically, the key is simply absent:
            # that is what makes the bare name mean "every opt-in knob unset".
            for sib in siblings:
                for k, _ in sib.pins:
                    if roster.is_opt_in_pin(k):
                        assert k.split("_", 1)[1] not in sig, (rep.tag, city, k)


# --------------------------------------------------------------------------- #
# density_of / partition_by_density refuse to guess
# --------------------------------------------------------------------------- #
def test_density_of_rejects_an_unregistered_model():
    with pytest.raises(KeyError):
        roster.density_of("gemini:not-a-real-model")


def test_density_of_rejects_an_unmeasured_model():
    """The old code filed anything outside SPARSE as dense, silently. Only the sparse
    union feeds a headline, so a wrong guess here moves a published number."""
    unmeasured = roster.Challenger(
        spec="vistas:curb-cut", label="x", provider="vistas", density=None,
        standing=False, added="2026-08-18", note="n/a")
    saved = dict(roster.BY_SPEC)
    roster.BY_SPEC[unmeasured.spec] = unmeasured
    try:
        with pytest.raises(ValueError):
            roster.density_of(unmeasured.spec)
    finally:
        roster.BY_SPEC.clear()
        roster.BY_SPEC.update(saved)


def test_partition_by_density_keeps_the_pools_own_order():
    pool = ("gdino", "gemini:gemini-3.6-flash", "owlv2", "molmo:allenai/Molmo2-8B")
    sparse, dense = roster.partition_by_density(pool)
    assert sparse == ("gemini:gemini-3.6-flash", "molmo:allenai/Molmo2-8B")
    assert dense == ("gdino", "owlv2")


# --------------------------------------------------------------------------- #
# pool_record — the provenance block embedded in analysis artifacts
# --------------------------------------------------------------------------- #
def test_pool_record_names_the_frozen_pool_only_when_it_is_that_pool():
    assert roster.pool_record(roster.WITNESS_POOL_46)["pool"] == "WITNESS_POOL_46"
    # Same members, different order: not the same pool, because the pool is a
    # sequence and the artifact must not claim provenance it does not have.
    shuffled = tuple(reversed(roster.WITNESS_POOL_46))
    assert roster.pool_record(shuffled)["pool"] is None
    assert roster.pool_record(roster.WITNESS_POOL_46 + ("gemini:gemini-3.7-flash",))["pool"] is None


def test_pool_record_is_json_serializable_and_complete():
    rec = roster.pool_record(roster.WITNESS_POOL_46)
    json.dumps(rec)
    assert set(rec) == {"pool", "specs", "labels", "sparse", "dense"}
    assert len(rec["labels"]) == len(rec["specs"])
    assert len(rec["sparse"]) + len(rec["dense"]) == len(rec["specs"])


# --------------------------------------------------------------------------- #
# label_for's override path and the cargs override
# --------------------------------------------------------------------------- #
def test_label_for_follows_an_overridden_provider_model():
    """A run with --gemini-model set must publish under the model actually used, not
    under the registry default, or its detections land in the wrong file."""
    class _Args:
        gemini_model = "gemini-2.5-flash"
    assert roster.label_for("gemini", _Args()) == "gemini-2.5-flash"
    # An explicit model id in the spec still wins over the namespace.
    assert roster.label_for("gemini:gemini-3.6-flash", _Args()) == "gemini-3.6-flash"


def test_label_overrides_win_for_providers_whose_model_id_slot_is_not_a_model():
    saved = dict(roster.LABEL_OVERRIDES)
    roster.LABEL_OVERRIDES["vistas:curb-cut"] = "mask2former-vistas-curb-cut"
    try:
        assert roster.label_for("vistas:curb-cut") == "mask2former-vistas-curb-cut"
    finally:
        roster.LABEL_OVERRIDES.clear()
        roster.LABEL_OVERRIDES.update(saved)


# --------------------------------------------------------------------------- #
# The registry vs. the parsers that consume it
# --------------------------------------------------------------------------- #
def test_provider_defaults_match_compare_pys_parser():
    """The defaults feed build_detector and so the cache key. A drift does not crash;
    it silently misses every already-paid cached detection."""
    import sys
    sys.path.insert(0, str(REPO / "scripts" / "model_comparison"))
    import compare  # noqa: E402

    # Deliberately not guarded by hasattr(): this test spent its whole life skipping
    # because compare.py built its parser inline, so it read as coverage of the most
    # load-bearing invariant here while asserting nothing. If build_parser goes away,
    # this must fail, not skip.
    defaults = {a.dest: a.default for a in compare.build_parser()._actions}
    for key, value in roster.PROVIDER_DEFAULTS.items():
        assert defaults[key] == value, key


def test_seed_of_names_a_registered_non_seed_leg():
    """A seed leg's parent must be a registered leg that is not itself a seed leg, and a seed
    leg is never standing: a typo in ``seed_of`` would otherwise drop the leg from the board
    and leave a dangling parent (#259 re-review)."""
    from rampnet.roster import BY_PUBLISHED, SEED_LEGS

    assert SEED_LEGS, "the guard should have something to check"
    for c in SEED_LEGS:
        assert c.seed_of in BY_PUBLISHED, (c.published_as, c.seed_of)
        assert not BY_PUBLISHED[c.seed_of].seed_of, (c.published_as, c.seed_of)
        assert not c.standing, c.published_as



def test_provider_defaults_match_the_exporters_parser():
    """export_model_cache.py rebuilds a leg's signature from its own flags to find the
    cache. Any signature-feeding flag it exposes must default exactly as the registry
    says, or an export at the defaults looks for a key no run ever wrote (#276 added
    the Gemini knobs there; before that only the Claude and vistas pins existed)."""
    import sys
    sys.path.insert(0, str(REPO / "scripts" / "analysis"))
    sys.path.insert(0, str(REPO / "scripts" / "model_comparison"))
    import export_model_cache  # noqa: E402

    defaults = {a.dest: a.default for a in export_model_cache.build_parser()._actions}
    shared = [k for k in defaults if k in roster.PROVIDER_DEFAULTS]
    assert len(shared) >= 7, shared      # the Claude pins, vistas_input_size, the Gemini knobs
    for key in shared:
        assert defaults[key] == roster.PROVIDER_DEFAULTS[key], key


def test_a_replicate_of_a_pinned_leg_records_that_leg_s_pins_and_no_other_s():
    """The #276 Step 7 replicates re-run PINNED study legs (zs+conf, expert+conf), so
    the bare-leg test above does not apply. A definition pin lives inside the prompt
    text, not in a signature field of its own, so the property is checked on the
    file's recorded ``pins``: they are exactly the replicated leg's, no other leg of
    the same model has the same pins, and the publication name is that leg's. (That
    the signature equals the original file's is the test two above.)"""
    seen = 0
    for rep in roster.REPLICATES:
        leg = roster.BY_PUBLISHED[rep.of]
        if not leg.pins:
            continue
        seen += 1
        same_pins = [c for c in roster.ROSTER
                     if c.label == leg.label and dict(c.pins) == dict(leg.pins)]
        assert same_pins == [leg], (rep.tag, [c.published_as for c in same_pins])
        for city in rep.splits:
            payload = json.loads((REPLICATES_DIR / rep.tag / roster.replicate_filename(rep, city))
                                 .read_text("utf-8"))
            assert payload["published_as"] == roster.published_name(leg), (rep.tag, city)
            assert payload["pins"] == dict(leg.pins), (rep.tag, city, payload["pins"])
    assert seen, "no replicate of a pinned leg is registered: this test is vacuous"
