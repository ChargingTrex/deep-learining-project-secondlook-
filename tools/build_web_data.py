"""Build the data files of the static web front end in docs/ (GitHub Pages / Vercel).

    python tools/build_web_data.py --fracatlas /path/to/FracAtlas

Writes docs/data/samples.json (sample X-rays with the doctors' boxes and a saved SecondLook result, computed with the
same JSON API the page calls), docs/data/training.json (detector training log) and docs/data/manifest.json (the
44,422-image split). The sample X-rays are FracAtlas test / unseen-hospital images (CC BY 4.0).
"""
import argparse, base64, datetime, json, os, runpy, shutil
from pathlib import Path
import numpy as np, pandas as pd, cv2

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / 'docs'
SAMPLES = [  # FracAtlas image, folder, our split, what the doctors marked
    ('IMG0002591', 'Fractured', 'test', 'Leg, four fractures marked by the doctors'),
    ('IMG0002345', 'Fractured', 'test', 'Leg with a metal implant, three fractures'),
    ('IMG0002454', 'Fractured', 'test', 'Leg, two fractures'),
    ('IMG0002347', 'Fractured', 'test', 'Leg, one subtle fracture (SecondLook misses it)'),
    ('IMG0003037', 'Non_fractured', 'test', 'Leg, no fracture'),
    ('IMG0000753', 'Non_fractured', 'test', 'Knee, no fracture (SecondLook marks one wrong box)'),
    ('IMG0002620', 'Fractured', 'external', 'Shoulder from the unseen hospital set'),
]

ap = argparse.ArgumentParser()
ap.add_argument('--fracatlas', default='/home/claude/marvy-o/fracatlas')
ap.add_argument('--skip-results', action='store_true', help='keep the saved results already in samples.json')
args = ap.parse_args()
FA = Path(args.fracatlas)

# ---------------------------------------------------------------- training log of the detector (rounds 25-60)
r = pd.read_csv(REPO / 'results/detector_run/results.csv')
r.columns = [c.strip() for c in r.columns]
training = dict(
    note='YOLO11s detector, 1024 px, validation set. The log covers rounds 25-60 (rounds 1-24 ran before a restart).',
    round=[int(e) + 24 for e in r['epoch']],
    **{k: [round(float(v), 5) for v in r[c]] for k, c in [
        ('train_box', 'train/box_loss'), ('train_cls', 'train/cls_loss'), ('train_dfl', 'train/dfl_loss'),
        ('val_box', 'val/box_loss'), ('val_cls', 'val/cls_loss'), ('val_dfl', 'val/dfl_loss'),
        ('precision', 'metrics/precision(B)'), ('recall', 'metrics/recall(B)'), ('map50', 'metrics/mAP50(B)'),
        ('map5095', 'metrics/mAP50-95(B)'), ('lr', 'lr/pg0')]})
(DOCS / 'data/training.json').write_text(json.dumps(training, separators=(',', ':')))

# ---------------------------------------------------------------- manifest (columnar, short codes)
m = pd.read_csv(REPO / 'results/manifest.csv')
NAMES = dict(bonefract='BoneFract', mura='MURA', fracatlas='FracAtlas', hbfmid='HBFMID', kaggle_det='Kaggle-boxes')
roots = {src: os.path.commonpath(list(g.path)) for src, g in m.groupby('source')}   # each dataset's own folder
short = [NAMES.get(src, src) + p[len(roots[src]):] for src, p in zip(m.source, m.path)]
cats = {c: sorted(m[c].astype(str).unique()) for c in ('source', 'region', 'split')}
manifest = dict(
    columns=['path', 'source', 'region', 'label', 'split', 'doctor_boxes'], codes=cats,
    note='Paths are relative to each dataset\'s own folder.',
    path=short, label=[int(v) for v in m.label],
    source=[cats['source'].index(v) for v in m.source.astype(str)],
    region=[cats['region'].index(v) for v in m.region.astype(str)],
    split=[cats['split'].index(v) for v in m.split.astype(str)],
    doctor_boxes=[int(isinstance(b, str)) for b in m.boxes])
(DOCS / 'data/manifest.json').write_text(json.dumps(manifest, separators=(',', ':')))

# ---------------------------------------------------------------- sample X-rays, doctors' boxes, saved results
old = {}
if (DOCS / 'data/samples.json').exists():
    old = {s['id']: s for s in json.loads((DOCS / 'data/samples.json').read_text())['samples']}
g = None
if not args.skip_results:
    os.environ.setdefault('SECONDLOOK_DEVICE', 'cpu')
    g = runpy.run_path(str(REPO / 'app/app.py'), run_name='secondlook_web_data')
out = []
for sid, folder, split, note in SAMPLES:
    src = FA / 'images' / folder / f'{sid}.jpg'
    shutil.copy(src, DOCS / 'samples' / f'{sid}.jpg')
    gray = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    gt = []
    lab = FA / 'Annotations/YOLO' / f'{sid}.txt'
    if lab.exists():
        for line in lab.read_text().split('\n'):
            p = line.split()
            if len(p) == 5:
                _, cx, cy, w, h = map(float, p)
                gt.append([round((cx - w / 2) * W, 1), round((cy - h / 2) * H, 1), round((cx + w / 2) * W, 1), round((cy + h / 2) * H, 1)])
    row = m[m.path.str.contains(f'/{sid}.jpg', regex=False)].iloc[0]
    s = dict(id=sid, file=f'samples/{sid}.jpg', source='FracAtlas', licence='CC BY 4.0', split=split,
             region=str(row.region), label=int(row.label), note=note, width=W, height=H, doctor_boxes=gt)
    if g is not None:
        url = 'data:image/jpeg;base64,' + base64.b64encode(src.read_bytes()).decode()
        s['saved_result'] = g['analyse_json'](url, '{}')
        s['saved_at'] = datetime.date.today().isoformat()
    elif sid in old:
        s['saved_result'], s['saved_at'] = old[sid].get('saved_result'), old[sid].get('saved_at')
    out.append(s)
    print(sid, W, H, len(gt), 'boxes:', len(s.get('saved_result', {}).get('boxes', [])))
(DOCS / 'data/samples.json').write_text(json.dumps(dict(
    note='FracAtlas X-rays (Abedeen et al., 2023, CC BY 4.0) held out of training. saved_result is the JSON API output '
         'computed with the default settings; the page can also analyse them live.',
    samples=out), separators=(',', ':')))
print('web data written')
