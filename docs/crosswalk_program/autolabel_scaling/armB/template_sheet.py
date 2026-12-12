"""Arm B: one-page template sheet. For each rig spot (source run, rig, x and y rounded to 0.02), 3 seeded candidate
panos: a crop around the candidate with the 30-heatmap-px negative disc drawn (radius 30/1024 of the width), plus a
small whole-pano strip. Jon marks a spot "keep" (no crosswalk ever under the disc) or "drop". Run on klone from a
labeler checkout (PYTHONPATH=., .env present): python template_sheet.py <out.html> <csv>... ; never prints the token."""
import base64, collections, csv, io, json, random, sys
from dotenv import load_dotenv
load_dotenv(".env")  # the labeler checkout (cwd), not this script's folder
from PIL import ImageDraw
from sources import mapillary as M

out, files = sys.argv[1], sys.argv[2:]
spots = collections.defaultdict(list)
for f in files:
    run = f.rsplit('/', 1)[-1].split('.')[0]
    for r in csv.DictReader(open(f)):
        k = (run, r['rig'], round(round(float(r['x']) / 0.02) * 0.02, 2), round(round(float(r['y']) / 0.02) * 0.02, 2))
        spots[k].append(r)
rng = random.Random(20261211)
def b64(im, q=80):
    bio = io.BytesIO(); im.save(bio, 'JPEG', quality=q); return base64.b64encode(bio.getvalue()).decode()
cards = []
for k, rows in sorted(spots.items(), key=lambda kv: -len(kv[1])):
    # one pano per sequence first, so the 3 examples come from different drives where possible
    by_seq = collections.defaultdict(list)
    for r in rows: by_seq[r['sequence_id']].append(r)
    picks = [rng.choice(v) for v in rng.sample(list(by_seq.values()), min(3, len(by_seq)))]
    while len(picks) < min(3, len(rows)):
        picks.append(rng.choice(rows))
    imgs = []
    for r in picks:
        res = M.fetch_pano(r['pano_id'], 0, 0)
        im = res.get('image') if isinstance(res, dict) else None
        if im is None:
            imgs.append(f"<div class=miss>{r['pano_id']}: {res.get('reason') if isinstance(res, dict) else 'fetch failed'}</div>"); continue
        W, H = im.size; x, y = float(r['x']) * W, float(r['y']) * H; rad = 30 / 1024 * W
        cw, ch = int(0.10 * W), int(0.075 * W)
        box = (int(x - cw / 2), int(y - ch / 2), int(x + cw / 2), int(y + ch / 2))
        crop = im.crop(box).convert('RGB'); d = ImageDraw.Draw(crop)
        cx, cy = x - box[0], y - box[1]
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(255, 0, 255), width=max(2, W // 1500))
        crop = crop.resize((480, int(480 * ch / cw)))
        strip = im.convert('RGB').resize((640, 320)); ds = ImageDraw.Draw(strip)
        sx, sy = float(r['x']) * 640, float(r['y']) * 320
        ds.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), outline=(255, 0, 255), width=2)
        imgs.append(f"<figure><img src='data:image/jpeg;base64,{b64(crop)}'><img class=strip src='data:image/jpeg;base64,{b64(strip, 70)}'>"
                    f"<figcaption>{r['pano_id']} conf {r['conf']}, {r['n_panos']} panos, {r['span_m']} m, {r['turn_deg']}&deg;</figcaption></figure>")
    kid = '|'.join(map(str, k))
    cards.append(f"<section data-k='{kid}'><h2>{k[0]} &middot; {k[1]} &middot; x {k[2]} y {k[3]} &middot; {len(rows)} candidates</h2>"
                 f"<div class=row>{''.join(imgs)}</div><div class=btns>"
                 f"<button data-v=keep>Keep: never a crosswalk under the disc (K)</button>"
                 f"<button data-v=drop>Drop: a crosswalk could be under it (D)</button></div></section>")
html = """<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>Arm B rig-spot check</title><style>
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}section{background:#fff;border:1px solid #ccc;margin:12px 0;padding:8px}
section.keep{border:3px solid #2a7}section.drop{border:3px solid #c33}.row{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0}img{display:block;max-width:480px}img.strip{width:480px;opacity:.9}figcaption{font-size:12px;color:#444}
button{font-size:15px;margin:6px 6px 0 0;padding:6px 10px}.miss{color:#a00;font-size:12px}</style></head><body>
<h1>Arm B: rig spots (sequence physics)</h1>
<p>Each block is one spot where the crosswalk detector keeps firing at the same image position as the car drives
(&ge; 8 panos, &ge; 100 m, &ge; 30&deg; of turning). The magenta circle is the area that would train as
"no crosswalk". Mark <b>Keep</b> if nothing under the circle is ever a real crosswalk, <b>Drop</b> otherwise. Then Export.</p>
<p><button id=exp>Export verdicts (JSON)</button> <span id=n></span></p>
CARDS
<script>
const K='armB_rig_spots_v1';const v=JSON.parse(localStorage.getItem(K)||'{}');
function paint(){document.querySelectorAll('section').forEach(s=>{s.className=v[s.dataset.k]||''});
document.getElementById('n').textContent=Object.keys(v).length+' of '+document.querySelectorAll('section').length+' marked';}
document.querySelectorAll('section button').forEach(b=>b.onclick=()=>{v[b.closest('section').dataset.k]=b.dataset.v;
localStorage.setItem(K,JSON.stringify(v));paint();});
document.getElementById('exp').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify({sheet:K,verdicts:v},null,1)],{type:'application/json'}));
a.download='armB_rig_spots_verdicts.json';a.click();};paint();
</script></body></html>""".replace('CARDS', '\n'.join(cards))
open(out, 'w', encoding='utf-8').write(html)
print('spots', len(cards), 'written', out)
