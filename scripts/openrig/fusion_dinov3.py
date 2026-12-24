#!/usr/bin/env python
"""Run #258's fusion read, unchanged, on each per-seed copy written by validator_dinov3.slurm.

    python scripts/openrig/fusion_dinov3.py --valid <dir with s42/ s1/ s2/ rel/>

First checks the control: the released model's validator scores from tonight's environment against the
committed ones. Then runs scripts/analysis/validator_fusion_258.py in each seed's own tree.
"""
import argparse, json, os, subprocess, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def leaves(x, k=''):
    if isinstance(x, dict):
        for a, b in x.items():
            yield from leaves(b, f'{k}/{a}')
    elif isinstance(x, list):
        for a, b in enumerate(x):
            yield from leaves(b, f'{k}/{a}')
    else:
        yield k, x


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--valid', required=True); a = ap.parse_args()
    for s in ('sao_paulo', 'laurens_mapillary'):
        f = f'analysis_out/verifier_258/validator_scores/{s}.json'
        try:
            x, y = (dict(leaves(json.load(open(os.path.join(d, f))))) for d in (REPO, os.path.join(a.valid, 'rel')))
        except OSError as e:
            print('control', s, 'missing:', e); continue
        num = [abs(x[k] - y[k]) for k in x if k in y and isinstance(x[k], float) and isinstance(y[k], (int, float))]
        print(f'control {s}: {len(num)} numbers compared, max difference {max(num):.5f}, keys only on one side {len(set(x) ^ set(y))}')
    for m in ('s42', 's1', 's2'):
        d = os.path.join(a.valid, m); r = subprocess.run([sys.executable, 'scripts/analysis/validator_fusion_258.py'], cwd=d, capture_output=True, text=True)
        print(m, 'rc', r.returncode, r.stderr[-400:] if r.returncode else os.path.join(d, 'analysis_out/verifier_258/validator_fusion.json'))


if __name__ == '__main__':
    main()
