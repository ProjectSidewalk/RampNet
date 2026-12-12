"""Neon finding 1: does s6 keep its Juneau recall gain when its threshold is raised until its rig-masked
false alarms on the 119 confirmed-empty panos match its paired s4 seed? Uses stored predictions only.
In-sample diagnostic (threshold chosen on the same empties), not an adoption test."""
import json, os, sys
WT = 'D:/Git/RampNet-wt/crosswalk-followups-285'
sys.path.insert(0, WT + '/scripts/analysis/stage1_crosswalk_sdot_274')
import recall_check as rc
V = json.load(open(sys.argv[1], encoding='utf-8'))['panos']
C = ['juneau-ak', 'laurens-ia']
def stats(label, t):
    m, e = rc._pano_stats(V, C, label, t, 'juneau-ak')
    return sum(v[1] for v in m.values()), sum(v[0] for v in m.values()), sum(v[2] for v in e.values()), sum(v[1] for v in e.values())
base = [('crosswalk_s4_klone', .23), ('crosswalk_s4_seed2', .30), ('crosswalk_s4_seed3', .13)]
grid = [round(.05 + .01 * i, 2) for i in range(91)]
out = {}
FAMS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['s6full', 's6half', 's4_steps1397']
for fam in FAMS:
    news = ([n for n in (f'crosswalk_{fam}', f'crosswalk_{fam}_seed2', f'crosswalk_{fam}_seed3') if os.path.isdir(os.path.join(rc.OUT, 'preds', n))] if fam != 's4_steps1397'
            else ['crosswalk_s4_steps1397'])
    for (bl, bt), nl in zip(base, news):
        bh, n, bfa, _ = stats(bl, bt)
        curve = [(t,) + stats(nl, t) for t in grid]
        ok = [c for c in curve if c[3] <= bfa]          # rig-masked FA no worse than the paired s4 seed
        t, h, _, fa, fa_all = ok[0]                      # lowest threshold that meets it = most recall
        out[nl] = dict(paired_s4=f'{bl}@{bt}', s4_hit=bh, s4_rigmasked_fa=bfa, matched_threshold=t,
                       hit=h, marks=n, rigmasked_fa=fa, all_fa=fa_all, hit_diff=h - bh)
        print(f'{nl:28s} vs {bl}@{bt}: s4 {bh}/{n} fa {bfa} | {nl} @ {t}: {h}/{n} fa {fa} (all {fa_all})  diff {h-bh:+d}')
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else 'fa_match.json', 'w'), indent=1)
