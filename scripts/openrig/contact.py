"""Contact sheet of strips (rescue_study --list): 60-degree views toward an inventory ramp, with the
flat-ground projection of the inventory point (cross) and a scale of its range error. For a model's or
a person's look at WHY the detector is silent there; never ground truth.
    python contact.py list.json out.jpg set=dir,... [first] [count]"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

L, out, roots = json.load(open(sys.argv[1])), sys.argv[2], dict(r.split('=') for r in sys.argv[3].split(','))
first, count = int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else 20
W, H, F = 480, 400, 480 / 2 / np.tan(np.radians(35))
tiles = []
for n, s in list(enumerate(L))[first:first + count]:
    im = np.asarray(Image.open(os.path.join(roots[s['set']], s['id'][:2], s['id'] + '.jpg')).convert('RGB'))
    ph, th = np.radians(-np.degrees(np.arctan2(s['H'], s['d']))), np.radians(s['b'] - s['h'])
    u, v = np.meshgrid(np.arange(W) - W / 2, H / 2 - np.arange(H)); u = u / F; v = v / F
    y = v * np.cos(ph) + np.sin(ph); z = -v * np.sin(ph) + np.cos(ph)
    lon = np.arctan2(u, z) + th; lat = np.arctan2(y, np.hypot(u, z))
    if 'pr' in s:       # gravity frame to image, so a leaning camera's tile is upright and aimed right
        from rampnet.stage1_geometry import gravity_to_rig
        a, e = gravity_to_rig(np.degrees(lon), np.degrees(lat), *s['pr']); lon, lat = np.radians(a), np.radians(e)
    x = ((lon / (2 * np.pi) + .5) % 1 * im.shape[1]).astype(int) % im.shape[1]
    r = np.clip(((.5 - lat / np.pi) * im.shape[0]).astype(int), 0, im.shape[0] - 1)
    t = Image.fromarray(im[r, x]); d = ImageDraw.Draw(t); c = (W // 2, H // 2)
    d.line([c[0] - 9, c[1], c[0] + 9, c[1]], fill=(255, 0, 255), width=2); d.line([c[0], c[1] - 9, c[0], c[1] + 9], fill=(255, 0, 255), width=2)
    d.rectangle([0, 0, 190, 13], fill=(0, 0, 0)); d.text((3, 1), f"{n} {s['rig'][:10]} {s['d']:.1f} m", fill=(255, 255, 255))
    tiles.append(t)
cols = 5; S = Image.new('RGB', (cols * W, -(-len(tiles) // cols) * H))
for i, t in enumerate(tiles):
    S.paste(t, (i % cols * W, i // cols * H))
S.save(out, quality=80)
