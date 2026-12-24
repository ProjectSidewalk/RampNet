# openrig: the next training run for curb-ramp recall on open imagery (2026-12-23/24)

Status: IN PROGRESS. Branch `overnight/openrig`, local only.

## 1. What has been tried

Open-rig 3 = laurens_mapillary, bayonne, juneau (pooled, 344 panos). F1 at threshold 0.30 unless noted.

| lever | measured effect [95% interval] | where it stands |
|---|---|---|
| **Backbone (DINOv3-ConvNeXt, one epoch, 3 seeds)** | open-rig 3 vs released: recall +.101 / +.091 / +.045, F1 +.059 [+.036,+.083] / +.058 [+.033,+.082] / +.044 [+.021,+.068]; GSV about equal | the only large gain on record. Trained already, not adopted; the default is still ConvNeXt V2 |
| More GSV-only fine-tuning (2,000 steps, LR 1e-5) | open-rig 4 max-F1 -.004 [-.015,+.004]; laurens_mapillary **-.050** [-.073,-.025] | no gain. It is the control every other arm must beat |
| More epochs, augmentation | flat after epoch 1; augmentation shows no transfer gain | closed |
| Resolution, two-scale, road band | far recall up, 0-8 m recall .841 to .611; two-scale no better than a threshold; band: no F1 gain | the open-rig deficit is near field, so zoom is not expected to fix it |
| Second-pass validator (fused, fitted on sao_paulo) | recall at matched precision: open pool +.024 [+.002,+.054], GoPro Max pair +.096 [+.042,+.143] | works on V2; not measured on DINOv3; needs a second model at run time |
| Threshold | released, leave-one-rig-out thresholds: recall +.069 [+.051,+.087] for precision -.087; F1 +.010 [-.007,+.026] | moves along the curve, does not lift it |
| V2 + DINOv3 ensemble | not shown to beat a second DINOv3 seed | closed |
| Multi-view mined positives (Richmond) | precision .855 [.764,.915], .747 counting offset rings | placement noise; never trained on |
| Lyon self-labels | precision .83-.95 at 0.55, recall .26 | positives the model already has; not approved for training |
| Dense negatives | none measured for curb ramps. Crosswalks: harvest arm found 95 of 110 against 63, but 67 against 64 at equal false points | a precision lever, not a recall lever |

Miss buckets on the GoPro Max pool at 0.30: 52.6% below threshold, 38.5% silent, 5.6% merged.
