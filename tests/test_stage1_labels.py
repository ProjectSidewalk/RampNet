"""Stage 1 label version 2 (#113, #130), and version 1 pinned to the code that made the 1.0 data.

The old code is read from git at ``BEFORE``, the last commit without the switch, and run beside the
new code on the same inputs. Nothing here uses the network, a GPU or a checkpoint.
"""
import ast
import hashlib
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

import rampnet.gsv as gsv
from rampnet import crop_dataset
from rampnet import stage1_labels as sl
from test_gsv import tile_server  # noqa: F401  (a fixture)

REPO = pathlib.Path(__file__).resolve().parents[1]
BEFORE = "e7b0292df1e0e9e519629775cca9690739681105"
TRAIN = ["stage_one/crop_model/ps_model/model/train.py",
         "stage_one/crop_model/ps_and_manual_model/train.py"]
GENERATOR = "stage_one/dataset_generation/download_dataset.py"
CROPS = "stage_one/crop_model/ps_model/data/download_data.py"


@pytest.fixture(autouse=True)
def no_switch(monkeypatch):
    monkeypatch.delenv(sl.LABELS_ENV, raising=False)


def old_source(path):
    got = subprocess.run(["git", "show", f"{BEFORE}:{path}"], cwd=REPO, capture_output=True)
    if got.returncode:
        pytest.skip(f"no history back to {BEFORE[:8]} in this checkout")
    return got.stdout.decode("utf-8")


# --------------------------------------------------------------------------- the switch
def test_version_is_1_unless_asked(monkeypatch):
    assert sl.label_version() == 1
    monkeypatch.setenv(sl.LABELS_ENV, "")
    assert sl.label_version() == 1
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    assert sl.label_version() == 2
    for bad in ("3", "v2", "true"):
        monkeypatch.setenv(sl.LABELS_ENV, bad)
        with pytest.raises(ValueError, match=sl.LABELS_ENV):
            sl.label_version()


# --------------------------------------------------------------------------- the edge
def bumps(points, shape=(2048, 4096), sigma=9.0):
    """A uint8 composite with one round bump per normalized (x, y, height), wrapping at the edge."""
    h, w = shape
    out = np.zeros(shape)
    for x, y, top in points:
        dx = np.abs(np.arange(w) - x * w)
        dx = np.minimum(dx, w - dx)
        dy = np.arange(h) - y * h
        out = np.maximum(out, top * np.exp(-dy[:, None] ** 2 / (2 * sigma ** 2))
                         * np.exp(-dx[None] ** 2 / (2 * sigma ** 2)))
    return (out * 255).astype(np.uint8)


def judged_pairs():
    doc = json.loads((REPO / "benchmark/manual_gold/seam_verdicts__jon.json").read_text("utf-8"))
    return doc["verdicts"]


def test_the_14_judged_pairs_come_out_right():
    verdicts = judged_pairs()
    assert sorted(v["verdict"] for v in verdicts) == ["one"] * 10 + ["two"] * 4
    for v in verdicts:
        # rendered as two separate peaks, however close: the fault under test is a split response
        hm = np.zeros((2048, 4096), np.uint8)
        for (x, y), top in ((v["a"], 230), (v["b"], 200)):
            hm[round(y * 2048), round(x * 4096) % 4096] = top
        assert len(sl.heatmap_points(hm, 1)) == 2, v["pano"]
        got = sl.heatmap_points(hm, 2)
        assert len(got) == (1 if v["verdict"] == "one" else 2), v["pano"]
        assert got[0] == (round(v["a"][0] * 4096) % 4096 / 4096, round(v["a"][1] * 2048) / 2048)  # stronger


def test_the_committed_count_agrees_with_the_seam_scan():
    """docs/seam.md section 3's 6,312 pairs, from two separate scans of the published labels."""
    count, scan = (json.loads((REPO / "analysis_out" / f).read_text("utf-8"))
                   for f in ("stage1_label_v2_count.json", "stage1_seam_scan.json"))
    assert (count["labels"], count["panoramas"]) == (scan["labels"], scan["panos"])
    assert count["limit_px"] == sl.SEAM_MERGE_PX
    assert count["pairs_under_limit"] == sum(d < sl.SEAM_MERGE_PX for d in scan["seam_pair_separations_px"])
    doc = (REPO / "docs/seam.md").read_text("utf-8")
    for key in ("pairs_under_limit", "labels_dropped", "labels_dropped_in_reverse_order"):
        assert f"{count[key]:,}" in doc, key


def test_only_pairs_across_the_edge_are_merged():
    inside = bumps([(.500, .6, .9), (.512, .6, .8)])            # 12 matching px apart, mid-photo
    assert len(sl.heatmap_points(inside, 1)) == len(sl.heatmap_points(inside, 2)) == 2
    across = np.roll(inside, 2048 - 24, axis=1)                 # the same two ramps on the edge
    assert len(sl.heatmap_points(across, 1)) == 2
    assert len(sl.heatmap_points(across, 2)) == 1


@pytest.mark.parametrize("gap_px, labels", [(59, 1), (60, 2)])   # 15 matching px = 60 here, exclusive
def test_the_limit_is_15_matching_pixels(gap_px, labels):
    hm = np.zeros((2048, 4096), np.uint8)
    hm[1200, 10], hm[1200, 4096 + 10 - gap_px] = 200, 180
    assert len(sl.heatmap_points(hm, 2)) == labels


@pytest.mark.parametrize("gap_px, down_px, labels", [
    (11, 70, 2),        # (2.75, 17.5) matching px: too far
    (44, 40, 1),        # (11, 10): 14.9, and 22.8 if height were counted on a 1024-high grid
])
def test_height_counts_towards_the_distance(gap_px, down_px, labels):
    hm = np.zeros((2048, 4096), np.uint8)
    hm[1200, 5], hm[1200 + down_px, 4096 + 5 - gap_px] = 200, 180
    assert len(sl.heatmap_points(hm, 2)) == labels


def test_a_version_given_as_text_or_none_is_resolved_not_ignored(monkeypatch):
    hm = np.zeros((2048, 4096), np.uint8)
    hm[1200, 10], hm[1200, 4090] = 200, 180
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    assert [len(sl.heatmap_points(hm, v)) for v in (1, "1", 2, "2", None)] == [2, 2, 1, 1, 1]
    with pytest.raises(ValueError):
        sl.heatmap_points(hm, 3)
    a, b = (crop_dataset.generate_heatmap((100, 100), (256, 88), (1024, 352), 12, v) for v in (2, "2"))
    assert torch.equal(a, b)


def test_the_documented_examples_are_true():
    import doctest
    result = doctest.testmod(sl)
    assert result.attempted and not result.failed


def load_generator(source, monkeypatch, tmp_path, name):
    """download_dataset.py run in its folder, with the pano, the crop model and the clock faked."""
    equi = np.zeros((64, 128, 3), np.uint8)
    composite = bumps([(.0005, .6, .9), (.9985, .601, .7), (.3, .55, .6)])
    composite[300, [1000, 1041]] = 200, 190                     # as close as two peaks may be
    composite[300, [2000, 2040]] = 200, 190                     # one pixel too close: one peak
    maps = iter([composite] * 9)
    work = tmp_path / name / "stage_one" / "dataset_generation"
    work.mkdir(parents=True)
    (tmp_path / name / "dataset").mkdir()
    monkeypatch.chdir(work)
    fakes = {
        "search_panos": dict(search_panoramas=None, get_pano_heading=lambda p: 12.5),
        "inference_isolator": dict(infer_image=lambda p: np.zeros((256, 88), np.float32),
                                   CROP_MODEL_PATH=str(tmp_path / "best_model.pth")),
        "cv2": dict(resize=lambda a, *k, **kw: a, copyMakeBorder=lambda a, *k, **kw: a,
                    INTER_CUBIC=0, BORDER_CONSTANT=0,
                    imwrite=lambda p, a: pathlib.Path(p).write_bytes(a.tobytes())),
        "pyproj": dict(Geod=lambda **kw: types.SimpleNamespace(inv=lambda *a: (40.0, 0, 0))),
        "tqdm": dict(tqdm=None),
    }
    for mod, attrs in fakes.items():
        m = types.ModuleType(mod)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, mod, m)
    ns = {"__name__": name}
    exec(compile(source, name, "exec"), ns)
    ns["fetch_panorama"] = lambda p: equi
    ns["equirectangular_to_perspective"] = lambda *a: np.zeros((1024, 1024, 3), np.uint8)
    ns["perspective_to_equirectangular"] = lambda *a: np.repeat(next(maps)[..., None], 3, 2)
    ns["time"] = types.SimpleNamespace(time=lambda: 1.0)
    ns["process_line"](7, json.dumps({"pano_id": "P", "pano_coords": [45.0, -122.0],
                                      "curb_ramps_coords": [[45.0001, -122.0]]}))
    return {p.name: p.read_bytes() for p in [*sorted((tmp_path / name / "dataset").iterdir()),
                                             work / "progress.txt"]}


def test_the_checked_version_file_belongs_to_the_crop_model_that_is_loaded():
    """The generator is tested below with this module faked, so its one path is pinned here."""
    src = (REPO / "stage_one/dataset_generation/inference_isolator.py").read_text("utf-8")
    assert 'CROP_MODEL_PATH = "../crop_model/ps_and_manual_model/best_model.pth"' in src
    assert src.count("best_model.pth") == 1 and "load_checkpoint(model, CROP_MODEL_PATH," in src


def test_the_generator_writes_the_same_bytes_as_before(monkeypatch, tmp_path, capsys):
    new = (REPO / GENERATOR).read_text("utf-8")
    old = load_generator(old_source(GENERATOR), monkeypatch, tmp_path, "old")
    assert set(old) == {"P.jpg", "P.json", "progress.txt"}
    assert len(json.loads(old["P.json"])["curb_ramp_points_normalized"]) == 6
    assert load_generator(new, monkeypatch, tmp_path, "v1") == old
    assert capsys.readouterr().out == ""                        # nor does it say anything new
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    with pytest.raises(SystemExit, match="best_model.pth.label_version"):
        load_generator(new, monkeypatch, tmp_path, "unmarked")
    assert not list((tmp_path / "unmarked" / "dataset").iterdir())
    capsys.readouterr()                                         # so the refused run's line cannot count below
    (tmp_path / "best_model.pth").write_bytes(b"weights")
    sl.mark_version(str(tmp_path / "best_model.pth.label_version"), 2)
    v2 = json.loads(load_generator(new, monkeypatch, tmp_path, "v2")["P.json"])
    assert "Stage 1 label version: 2" in capsys.readouterr().out
    assert len(v2["curb_ramp_points_normalized"]) == 5
    assert v2["label_version"] == v2["crop_model_label_version"] == 2


# --------------------------------------------------------------------------- the crop model's marks
def old_dataset(path):
    """The dataset class as ``path`` held it, without running the script's training."""
    tree = ast.parse(old_source(path))
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            and n.name in ("generate_heatmap", "KeypointDataset")]
    assert len(keep) == 2
    from torch.utils.data import Dataset
    from torchvision.transforms import functional as F
    ns = dict(os=os, random=random, np=np, Image=Image, torch=torch, Dataset=Dataset, F=F)
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return ns["KeypointDataset"]


@pytest.fixture
def crop_dir(tmp_path):
    d = tmp_path / "crops"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, (w, marks) in enumerate([(683, "_-_17_900_-_640_1201"), (682, "_-_333_40"), (683, "")]):
        Image.fromarray(rng.integers(0, 255, (2048, w, 3), np.uint8)).save(d / f"crop{i}{marks}.jpg")
    return d


@pytest.mark.parametrize("path", TRAIN)
@pytest.mark.parametrize("flip", [False, True])
def test_version_1_gives_the_same_training_examples_as_before(path, flip, crop_dir):
    tf = transforms.Compose([transforms.Resize((1024, 352)), transforms.ToTensor()])
    sets = [cls(str(crop_dir), transform=tf, apply_horizontal_flip=flip)
            for cls in (old_dataset(path), crop_dataset.KeypointDataset)]
    for seed in range(4):                                       # both flip outcomes
        for i in range(3):
            random.seed(seed)
            old = sets[0][i]
            random.seed(seed)
            new = sets[1][i]
            assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(old, new))


def centre_of(weights):
    """(x, y) centre of mass, in pixel indices."""
    w = np.asarray(weights, float)
    yy, xx = np.mgrid[:w.shape[0], :w.shape[1]]
    return (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()


@pytest.mark.parametrize("width", [683, 682])                   # round 1's crops, round 2's
@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("x, y", [(20, 60), (341, 1024), (660, 1990)])
def test_version_2_marks_land_on_a_drawn_dot(tmp_path, monkeypatch, width, flipped, x, y):
    """Within a quarter pixel (half was asked for), in the resized picture and again on the heatmap the model must learn."""
    img = np.zeros((2048, width, 3), np.uint8)
    img[y - 6:y + 7, x - 6:x + 7] = 255
    Image.fromarray(img).save(tmp_path / f"dot_-_{x}_{y}.jpg", quality=100)
    monkeypatch.setattr(crop_dataset.random, "random", lambda: 0.0 if flipped else 1.0)

    def example(version):
        ds = crop_dataset.KeypointDataset(
            str(tmp_path), transform=transforms.Compose([transforms.Resize((1024, 352)),
                                                         transforms.ToTensor()]),
            sigma=.7, apply_horizontal_flip=True, label_version=version)
        image, target, marks = ds[0]
        dot = image[0].numpy() * (image[0].numpy() > .1)
        small = dot.reshape(256, 4, 88, 4).mean((1, 3))         # the picture on the 256 x 88 grid
        return centre_of(dot), marks[0].numpy(), centre_of(small), target[0].numpy()

    dot, mark, small, target = example(2)
    assert np.abs(np.subtract(dot, mark)).max() < .25           # a wrong crop width would show
    assert np.abs(np.subtract(small, centre_of(target))).max() < .25
    if x == 660 and not flipped:                                # the fault: 10 px here, on the 352-wide picture
        dot, mark, small, target = example(1)
        assert 9 < dot[0] - mark[0] < 11
        assert 2 < small[0] - centre_of(target)[0] < 3


def test_the_environment_variable_reaches_the_training_dataset(crop_dir, monkeypatch):
    assert crop_dataset.KeypointDataset(str(crop_dir)).label_version == 1
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    assert crop_dataset.KeypointDataset(str(crop_dir)).label_version == 2


@pytest.mark.parametrize("path, trained_on", [
    (TRAIN[0], "../data/dataset_1/label_version"), (TRAIN[1], "ps_model.pth.label_version")])
def test_the_training_scripts_changed_only_where_listed_here(path, trained_on):
    """Seed, sigma, flip, sizes, epochs: anything else that differs from the old script fails."""
    source = old_source(path)
    model = "from rampnet.model import KeypointModel\n"
    loader = "train_loader = DataLoader("
    save = '        torch.save(model.state_dict(), "best_model.pth")\n'
    for old, new in [
        ("import numpy as np\n", ""),
        ("import Dataset, DataLoader", "import DataLoader"),
        ("from torchvision.transforms import functional as F\n", ""),
        (model, "from rampnet.crop_dataset import KeypointDataset\n" + model),
        ("\ntorch.manual_seed(42)\n", "from rampnet.stage1_labels import mark_version, warn_unless_marked\n"
                                      "torch.manual_seed(42)\n"),
        (loader, 'print(f"Stage 1 label version: {train_dataset.label_version}")\n'
                 f'warn_unless_marked("{trained_on}", train_dataset.label_version)\n' + loader),
        (save, save + '        mark_version("best_model.pth.label_version", train_dataset.label_version)\n'),
    ]:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    expected = ast.parse(source)
    moved = [n for n in expected.body if getattr(n, "name", None) in ("generate_heatmap", "KeypointDataset")]
    assert len(moved) == 2
    expected.body = [n for n in expected.body if n not in moved]
    assert ast.dump(ast.parse((REPO / path).read_text("utf-8"))) == ast.dump(expected)


# --------------------------------------------------------------------------- which version made it
def test_version_files(tmp_path, capsys):
    (tmp_path / "best_model.pth").write_bytes(b"weights")
    mark = str(tmp_path / "best_model.pth.label_version")
    sl.mark_version(mark, 1)
    assert not os.path.exists(mark)                             # version 1 writes nothing
    sl.warn_unless_marked(mark, 1)
    assert capsys.readouterr().out == ""
    sl.warn_unless_marked(mark, 2)
    assert "WARNING" in capsys.readouterr().out
    sl.mark_version(mark, 2)
    digest = hashlib.sha256(b"weights").hexdigest()
    assert pathlib.Path(mark).read_bytes() == f"2 {digest}\n".encode()
    sl.require_marked(mark)
    sl.warn_unless_marked(mark, 2)
    assert capsys.readouterr().out == ""
    sl.mark_version(mark, 1)                                    # a version 1 model saved over it
    with pytest.raises(SystemExit, match="label_version"):
        sl.require_marked(mark)


def accepted(mark, capsys):
    """Whether ``mark`` passes, by the refusal and the warning, which must agree."""
    capsys.readouterr()
    sl.warn_unless_marked(mark, "2")
    warned = "WARNING" in capsys.readouterr().out
    try:
        sl.require_marked(mark)
    except SystemExit:
        assert warned
        return False
    assert not warned
    return True


def test_a_version_file_vouches_only_for_its_own_model(tmp_path, capsys):
    model, mark = tmp_path / "best_model.pth", tmp_path / "best_model.pth.label_version"
    model.write_bytes(b"weights")
    sl.mark_version(str(mark), "2")
    good = mark.read_bytes()
    assert accepted(str(mark), capsys)
    shutil.copy(model, tmp_path / "ps_model.pth")               # copied under round 2's name, with its file
    shutil.copy(mark, tmp_path / "ps_model.pth.label_version")
    assert accepted(str(tmp_path / "ps_model.pth.label_version"), capsys)
    model.write_bytes(b"another model")                         # replaced, and the old file left behind
    assert not accepted(str(mark), capsys)
    model.unlink()
    assert not accepted(str(mark), capsys)
    model.write_bytes(b"weights")
    for bad in (b"", b"1\n", b"2\n", good[:20], good.replace(b"2 ", b"1 ", 1), b"\x80\x02\xff"):
        mark.write_bytes(bad)
        assert not accepted(str(mark), capsys), bad
    mark.unlink()
    mark.mkdir()
    assert not accepted(str(mark), capsys)


def test_the_crop_folder_version_file_is_a_plain_2(tmp_path, capsys):
    mark = tmp_path / "label_version"
    sl.mark_version(str(mark), 2)
    assert mark.read_bytes() == b"2\n"
    assert accepted(str(mark), capsys)


def test_an_unknown_version_does_not_remove_a_version_file(tmp_path):
    mark = tmp_path / "label_version"
    sl.mark_version(str(mark), 2)
    with pytest.raises(ValueError):
        sl.mark_version(str(mark), 3)
    assert mark.exists()


def test_the_version_file_stays_out_of_the_crop_split(tmp_path):
    if not shutil.which("shuf"):
        pytest.skip("splititup.sh needs GNU shuf")
    (tmp_path / "dataset_1").mkdir()
    for i in range(20):
        (tmp_path / "dataset_1" / f"crop{i}.jpg").write_text("x")
    script = REPO / "stage_one/crop_model/ps_model/data/splititup.sh"

    def split():
        subprocess.run(["bash", str(script), "dataset_1"], cwd=tmp_path, check=True)
        return sorted(str(p.relative_to(tmp_path)) for d in ("train", "val", "test")
                      for p in (tmp_path / d).iterdir())
    before = split()
    assert len(before) == 20
    sl.mark_version(str(tmp_path / "dataset_1" / "label_version"), 2)
    assert split() == before


# --------------------------------------------------------------------------- the crops' photos
def crop_fetcher(source):
    """download_data.py up to its first projection, so that none of its downloads run."""
    tree = ast.parse(source)
    stop = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)
                and n.name == "equirectangular_to_perspective")
    ns = {}
    exec(compile(ast.Module(body=tree.body[:stop], type_ignores=[]), CROPS, "exec"), ns)
    return ns["fetch_panorama"]


def test_version_1_keeps_the_old_fetch_word_for_word():
    pytest.importorskip("pandas")
    def fetch(source):
        return next(ast.dump(n) for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "fetch_panorama")
    new = (REPO / CROPS).read_text("utf-8")
    assert fetch(new) == fetch(old_source(CROPS))
    assert crop_fetcher(new).__code__.co_name == "fetch_panorama"
    assert "gsv" not in crop_fetcher(new).__code__.co_names


@pytest.mark.parametrize("lost", [[(2, 2)], [(x, 0) for x in range(8)], [(7, 3)], [(5, 2)]])
def test_version_2_returns_no_photo_when_a_tile_is_lost(tile_server, monkeypatch, lost):  # noqa: F811
    pytest.importorskip("pandas")
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    fetch = crop_fetcher((REPO / CROPS).read_text("utf-8"))
    whole = fetch("P")
    assert whole.shape == (4096, 8192, 3) and (whole.sum(axis=2) > 0).all()
    tile_server.update({xy: 99 for xy in lost})
    assert fetch("P") is None


def test_version_2_asks_for_zoom_4_and_probes_the_old_first_tile(tile_server, monkeypatch):  # noqa: F811
    pytest.importorskip("pandas")
    urls = []
    session = sys.modules["requests"].Session
    real = session.get
    monkeypatch.setattr(session, "get", lambda self, url, **kw: urls.append(url) or real(self, url, **kw))
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    crop_fetcher((REPO / CROPS).read_text("utf-8"))("P")
    assert urls[0].endswith("x=5&y=2&zoom=4")
    assert all(u.endswith("zoom=4") for u in urls)


def run_crops(source, monkeypatch, folder):
    """All of download_data.py on four labels, one whose photo is gone and one that raises, with a
    fake tile server and fake label lists. Returns the bytes of every file it wrote."""
    import io
    pd = pytest.importorskip("pandas")
    requests = pytest.importorskip("requests")
    labels = pd.DataFrame({
        "Panorama ID": ["A", "A", "GONE", "B"], "Label ID": [1, 2, 3, 4], "Label Type": "CurbRamp",
        "Panorama X": [4000, 4300, 900, float("nan")], "Panorama Y": [2500, 2600, 2500, 2500],
        "Panorama Width": 8192, "Panorama Height": 4096, "Agree Count": 3, "Disagree Count": 0})
    cities = iter([labels] + [labels.iloc[:0]] * 11)

    def get(url, **kw):
        if "panoid=" not in url:
            return types.SimpleNamespace(text="")
        q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
        x, y, buf = int(q["x"]), int(q["y"]), io.BytesIO()
        color = (14 * x + 20, 25 * y + 40, 200) if x < 16 and y < 8 else (0, 0, 0)
        Image.new("RGB", (32, 32), color).save(buf, format="PNG")
        return types.SimpleNamespace(status_code=404 if q["panoid"] == "GONE" else 200,
                                     content=buf.getvalue())
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: next(cities))
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: get(url))
    monkeypatch.setattr(gsv, "time", types.SimpleNamespace(sleep=lambda s: None))
    folder.mkdir()
    monkeypatch.chdir(folder)
    random.seed(0)                                              # the script names its crops at random
    exec(compile(source, CROPS, "exec"), {"__name__": "__main__"})
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_the_crop_script_writes_the_same_files_as_before(monkeypatch, tmp_path, capsys):
    new = (REPO / CROPS).read_text("utf-8")
    old = run_crops(old_source(CROPS), monkeypatch, tmp_path / "old")
    assert len(old) == 2 and all(f.endswith(".jpg") for f in old)
    capsys.readouterr()
    assert run_crops(new, monkeypatch, tmp_path / "v1") == old
    said = capsys.readouterr().out
    assert "label version" not in said
    assert "Skipped 2 of 4 labels" in said
    monkeypatch.setenv(sl.LABELS_ENV, "2")
    v2 = run_crops(new, monkeypatch, tmp_path / "v2")
    assert v2.pop("dataset_1/label_version") == b"2\n"
    assert set(v2) == set(old)
    said = capsys.readouterr().out
    assert "Stage 1 label version: 2" in said and "Skipped 2 of 4 labels" in said


def test_the_zoom_is_what_the_caller_asked_for(tile_server, monkeypatch):  # noqa: F811
    urls = []
    session = sys.modules["requests"].Session
    real = session.get
    monkeypatch.setattr(session, "get", lambda self, url, **kw: urls.append(url) or real(self, url, **kw))
    gsv.fetch_panorama("P")
    assert urls and all(u.endswith("zoom=3") for u in urls)
    urls.clear()
    gsv.fetch_panorama("P", zoom=4, size=(8192, 4096), first_tile=(5, 2))
    assert urls[0].endswith("x=5&y=2&zoom=4") and all(u.endswith("zoom=4") for u in urls)


# --------------------------------------------------------------------------- added in review
def test_version_1_keeps_the_published_peak_settings_at_their_limits():
    """Found in review: a peak threshold of 0.41 in place of 0.4 passed every test. The settings that
    made the 1.0 data are written out here, and tried where one step either way changes the answer."""
    from skimage.feature import peak_local_max
    hm = np.zeros((2048, 4096), np.uint8)
    hm[300, [1000, 1041]] = 200, 190            # 41 px apart: two peaks
    hm[600, [2000, 2040]] = 200, 190            # 40 px apart: one
    hm[900, [500, 900, 1300]] = 102, 103, 104   # 0.4 * 255 = 102: 103 is a peak, 102 is not
    published = peak_local_max(hm, min_distance=40, threshold_abs=0.4 * 255, exclude_border=False)
    assert sorted((c, r) for r, c in published) == [(900, 900), (1000, 300), (1041, 300), (1300, 900), (2000, 600)]
    assert sl.heatmap_points(hm, 1) == [(c / 4096, r / 2048) for r, c in published]


@pytest.mark.parametrize("path", TRAIN)
def test_only_the_switch_chooses_the_training_scripts_label_version(path):
    """A script that passed ``label_version=`` itself would train under it whatever the switch says."""
    calls = [n for n in ast.walk(ast.parse((REPO / path).read_text("utf-8")))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "KeypointDataset"]
    assert len(calls) == 2
    assert not [k.arg for c in calls for k in c.keywords if k.arg == "label_version"]
