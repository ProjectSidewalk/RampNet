"""Turn ens_bench.slurm's peaks into operating_point caches (GT copied from the committed DINOv3 caches),
so analyse.py can compare the 3-seed mean heatmap with each single seed through one scorer.
    python ens_to_cache.py peaks_00.jsonl ensb_panos.jsonl out_dir"""
import collections, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
D = os.path.join(ROOT, 'docs/data/dinov3_107/caches')
pk = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1])}
by = collections.defaultdict(list)
for l in open(sys.argv[2]):
    r = json.loads(l); by[r['set']].append(r['id'])
for s, ids in by.items():
    if not all(i in pk for i in ids):
        print(s, 'incomplete'); continue
    for name in ('ens', 's42', 's1', 's2'):
        c = json.load(open(f'{D}/a1_e1/{s}.json'))
        for p in c['panos']:
            p['preds'] = [q for q in pk[p['pano']][name] if q[2] >= .05]
        c['meta'].update(model=f'openrig {name} (fp16 re-extraction)')
        os.makedirs(os.path.join(sys.argv[3], name), exist_ok=True)
        json.dump(c, open(os.path.join(sys.argv[3], name, s + '.json'), 'w'))
