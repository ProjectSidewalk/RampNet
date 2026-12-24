# Pre-registration (DRAFT, run not submitted): inventory-attested fine-tune on open imagery

Written 2026-12-23, before any training. **Status: built, not recommended, not submitted** (REPORT.md section 3).
It is here so the run can be picked up without re-deriving it. Any change to it before submission is a new version.

- **Question.** Does fine-tuning DINOv3 RampNet on Mapillary ramps attested by city inventories lift
  open-imagery accuracy more than the same fine-tune on GSV alone?
- **Arms.** T: half inventory-labelled Mapillary, half GSV replay. C: GSV replay only. Same 24,000 draws,
  1,500 optimizer steps, LR 1e-5, batch 16. Seeds 42, 1, 2, each from its own one-epoch DINOv3 checkpoint.
- **Labels.** A crop-model placement at an inventory bearing, kept only where the three-seed DINOv3 ensemble
  also scores >= .30 (`build_labels.py --min-ens .30`), projected with the camera's pitch and roll.
- **Test sets.** Open-rig 3 (laurens_mapillary, bayonne, juneau) is primary. These have been read many times,
  so a pass there is provisional until one fresh reviewed open-imagery town confirms it.
- **Adopt only if all hold:** mean max-F1 gain T - C >= +.015 with its 95% interval above 0; every seed pair
  positive; recall at the control's precision above 0 (interval); GSV US pool and manual_gold max-F1 no worse
  than -.010; and T beats the UNTRAINED DINOv3 seed it started from by the same +.015 (added after the debate:
  the GSV-only control is known to regress).
- **Stop:** no interim look. `submit.sh` runs all six and scores once; a miss on any adoption clause ends this lever.
- **No tuning** on any reviewed split. Rio Linda is never read by this run; Budapest is reported, never gated.
