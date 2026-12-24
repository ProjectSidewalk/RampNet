#!/usr/bin/env python
"""Stage the two training roots (runs on klone, on scrubbed; images are symlinks).

  C: --draws GSV replay panos, dense, distinct.
  T: the first --draws * (1 - share) panos of C's own list, plus draws * share harvest panos with
     sparse labels, repeated as needed (suffix __r<k>), those with a weak or silent label first.
Both roots hold exactly --draws panos, so both arms see the same steps in one epoch. Writes
roots/<arm>.ids and .ids.sha256, which train.slurm checks. val/ is one replay pano outside C: train.py
wants a val split, and a --max-steps run never evaluates it.
"""
import argparse, hashlib, json, os, random


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replay', required=True); ap.add_argument('--labels', required=True)
    ap.add_argument('--stores', required=True, help='set=dir pairs'); ap.add_argument('--out', required=True)
    ap.add_argument('--never', required=True, help='reviewed pano ids, one per line')
    ap.add_argument('--draws', type=int, default=24000); ap.add_argument('--share', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=1223)
    a = ap.parse_args()
    never = {l.strip() for l in open(a.never)}
    st = dict(s.split('=', 1) for s in a.stores.split(','))
    rng = random.Random(a.seed)
    rep = sorted(f[:-5] for f in os.listdir(a.replay) if f.endswith('.json'))
    rep = [i for i in rep if i not in never]
    rng.shuffle(rep)
    assert len(rep) > a.draws, f'{len(rep)} replay panos for {a.draws} draws'
    lab = [json.loads(l) for l in open(a.labels)]
    assert not never & {r['pano_id'] for r in lab}
    want = round(a.draws * a.share)
    # passes over the harvest: whole passes for everyone, the remainder to panos with a new-to-the-model label
    hard = [r for r in lab if set(r['supervision']['sources']) & {'weak', 'silent'}]
    hid = {r['pano_id'] for r in hard}; easy = [r for r in lab if r['pano_id'] not in hid]
    order = []
    while len(order) < want:
        rng.shuffle(hard); rng.shuffle(easy); order += hard + easy
    seen, harvest = {}, []
    for r in order[:want]:
        k = seen[r['pano_id']] = seen.get(r['pano_id'], -1) + 1
        harvest.append((r, k))
    def link(src, dst):
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    arms = {'C': rep[:a.draws], 'T': rep[:a.draws - want]}
    for arm, ids in arms.items():
        d = os.path.join(a.out, arm, 'train'); os.makedirs(d, exist_ok=True)
        v = os.path.join(a.out, arm, 'val'); os.makedirs(v, exist_ok=True)
        names = []
        for i in ids:
            for x in ('.jpg', '.json'):
                link(os.path.join(a.replay, i + x), os.path.join(d, i + x))
            names.append(i)
        if arm == 'T':
            for r, k in harvest:
                i = r['pano_id']; n = i + (f'__r{k}' if k else '')
                link(os.path.join(st[r['pano_meta']['set']], i[:2], i + '.jpg'), os.path.join(d, n + '.jpg'))
                with open(os.path.join(d, n + '.json'), 'w') as f:
                    json.dump(r, f)
                names.append(n)
        for x in ('.jpg', '.json'):
            link(os.path.join(a.replay, rep[-1] + x), os.path.join(v, rep[-1] + x))
        extra = {f[:-5] for f in os.listdir(d) if f.endswith('.json')} - set(names)
        assert not extra, f'{arm}: {len(extra)} stale panos in {d}'
        txt = ''.join(n + '\n' for n in sorted(names))
        open(os.path.join(a.out, arm + '.ids'), 'w').write(txt)
        open(os.path.join(a.out, arm + '.ids.sha256'), 'w').write(hashlib.sha256(txt.encode()).hexdigest() + f'  {arm}.ids\n')
        print(arm, len(names), 'distinct', len({n.split('__r')[0] for n in names}))
    print('harvest panos', len(lab), 'with a weak or silent label', len(hard), 'max repeats', max(seen.values()) + 1)


if __name__ == '__main__':
    main()
