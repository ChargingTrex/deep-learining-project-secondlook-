"""SecondLook web app: upload an arm, leg or shoulder X-ray and see the fracture boxes, a heatmap and a verdict.

Built from the final notebook (notebooks/SecondLook_Final.ipynb), sections 1, 2, 6, 6b, 14 and 15, unchanged except for
paths, plus a JSON API (/analyse_json, last section) used by the web front end in web/. The trained models are read from
models/ (router.pt, classifier.pt, detector.pt, unet.pt, thresholds.json).

    pip install -r requirements.txt
    python app/app.py            # http://127.0.0.1:7860   (--share for a public gradio.live link)

Research prototype. Not a medical device. Not for diagnosis.
Licence: AGPL-3.0 (see LICENSE). The trained models in models/ are CC BY-NC 3.0.
"""
import os
from pathlib import Path

HOME = Path(os.environ.get('SECONDLOOK_HOME', Path(__file__).resolve().parents[1]))   # folder that holds models/

# ====================================================================================================
# Section 1. Setup
# ====================================================================================================
import subprocess, sys

import json, random, shutil, time, warnings, zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEVICE = os.environ.get('SECONDLOOK_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
print('Running on:', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU')
if DEVICE == 'cpu':
    print('No GPU: the analysis takes about 10 seconds per X-ray.')


# ====================================================================================================
# Section 2. Settings
# ====================================================================================================
CFG = dict(
    WORK=str(HOME),                        # the folder that holds models/
    USE_DRIVE=False,                                 # False: models stay in Colab and you download them in section 17 (no Drive permission asked).
                                                     # True: also save a copy to Google Drive (Colab will ask for Drive permission).
    DRIVE_DIR='/content/drive/MyDrive/SecondLook',   # Drive folder used only when USE_DRIVE=True
    MODELS_ZIP=str(HOME / 'SecondLook_models.zip'),     # optional: a zip placed here is unpacked into models/

    # Backup sources, used when the main download fails (tried in order):
    FRACATLAS_KAGGLE=['mahmudulhasantasin/fracatlas-original-dataset', 'abdohamdg/fracatlas-dataset',
                      'shyamgupta196/fracatlas'],          # copies of FracAtlas (CC BY 4.0), used if figshare blocks the download
    KAGGLE_DET=['pkdarabi/bone-fracture-detection-computer-vision-project',
                'sonialikhan/bone-fracture-detection-computer-vision-project'],

    # MURA is downloaded inside Colab. The first source that works is used:
    MURA_URL='',                                     # 1) paste the download link from Stanford's MURA email here (official route)
    MURA_KAGGLE=['anishnaskar/mura-version-11',      # 2) otherwise, unofficial copies on Kaggle, tried in order.
                 'lietalobo/murav11'],               #    Stanford's research-use terms still apply: register on their page and cite the paper.

    USE_BONEFRACT=True,                # BoneFract (Mendeley): arm, thigh and lower-leg X-rays from a third hospital
    USE_MULTIREGION=False,             # Kaggle Multi-Region set: always downloaded, but has no body-part labels and includes
                                       # hands and wrists, so it is only added to the fracture classifier if you turn this on
    USE_HBFMID=True,                   # HBFMID (Mendeley 2024): fracture boxes, mixed body parts, about 20% MRI.
                                       # Body part not labelled, so it is used as extra training data only, never for testing
    USE_HUMANBONE=True,                # Human Bone Fractures (Mendeley 2026): same classes and split sizes as HBFMID, so
                                       # probably the same images; the duplicate check (4b) keeps one copy of each
    DUP_CHECK=True,                    # 4b: find the same X-ray stored twice (inside one dataset or across datasets),
                                       # keep the copies in one split, and drop repeats across datasets

    FRACATLAS_HAND_AS_ARM=False,       # FracAtlas "hand" images are left out (hand/wrist are out of scope). Look at a few before turning this on.
    HOLD_OUT_FRACATLAS_SHOULDER=True,  # keep FracAtlas shoulder images unseen, as the cross-hospital test (only applies when MURA is present)

    PRETRAINED=False,                   # no ImageNet download needed: the trained weights come from models/
    IMG_CLS=512, BATCH_CLS=24, LR=3e-4,  # 512px input gives a 128x128 heatmap (input / 4). If Colab runs out of memory, set BATCH_CLS=16.
    EPOCHS_ROUTER=4, EPOCHS_CLS=12,
    CAM_LAYERS=(2, 3, 5, 8),           # network stages combined in the heatmap: 1/4, 1/8, 1/16 and 1/32 of the input size

    # Second look (sections 6b, 13): when the first pass finds nothing confident, zoom in and check again.
    LOOK='pyramid',         # 'pyramid' = zoom on tiles of 3 sizes (whole image, 2x2, 3x3), 'grid' = 2x2 tiles only,
                            # 'guided' = zoom only where the models are suspicious, 'none' = off
    LOOK_ALWAYS=True,       # True: always do the second look, to find a 2nd or 3rd fracture even after a confident one
    LOOK_CONF=0.15,         # confidence needed for a box found in a guided zoom
    TILE_CONF=0.3,          # confidence needed for a box found in a grid / pyramid tile (they scan everything, so stricter)
    NMS_IOU=0.6,            # two boxes overlapping more than this count as the same fracture
    DET_CONF=0.25,          # confidence a box needs to be shown. Section 12 replaces it with a value chosen on the
                            # validation X-rays: the detector's correct boxes are often weak, and a fixed 0.25 hid most
                            # 2nd and 3rd fractures (on real FracAtlas X-rays: 4 of 54 fractures found at 0.25, 23 at 0.05)
    MAX_FALSE_ALARM=0.10,   # when choosing the cut-offs: at most this share of normal validation X-rays may get a box
    CUTOFF_GRID=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5),  # cut-offs tried
    SPOT_CONF=0.02,         # weak detector candidates down to this confidence count as suspicious spots
    SPOT_HEAT=0.6,          # heatmap values above this count as suspicious spots
    MAX_SPOTS=4,            # at most this many zoomed crops per image
    LOOK_EVAL_MAX=600,      # section 13 compares the second-look versions on up to this many test images

    # U-Net (sections 11b, 12b): a per-pixel fracture heatmap with one hot spot per fracture
    UNET=True,                 # train the U-Net (about 45-60 min on a T4). False skips training; a saved unet.pt is still used
    USE_UNET=True,             # use the U-Net's hot spots to search for 2nd / 3rd fractures, and show its heatmap
    UNET_ENCODER='resnet34',   # 'resnet18' is faster
    UNET_SIZE=512, UNET_BATCH=8, UNET_EPOCHS=30, UNET_LR=3e-4,
    UNET_POS_WEIGHT=10.0,      # fracture pixels are rare, so missing one costs this many times more than a false pixel
    UNET_BOX_MASKS=True,       # also learn from box-only data (Kaggle set, HBFMID), drawn as an ellipse inside each box
    UNET_EXTRA_FRACATLAS=True, # also learn crack shapes from FracAtlas hand and hip X-rays (never used for testing)
    UNET_NEG_RATIO=1.0,        # normal X-rays per fracture X-ray in U-Net training
    UNET_CONF=0.5,             # hot spot strength that counts as a fracture on its own; section 12b picks it on validation
    SPOT_UNET=0.25,            # weaker hot spots still get a zoomed detector check
    UNET_MIN_AREA=2e-5,        # hot spots smaller than this share of the image are ignored

    YOLO_WEIGHTS='yolo11s.pt',         # 'yolo11n.pt' is faster, 'yolo11m.pt' is more accurate but slower
    DET_GRIDS=3,                       # 3 = YOLO11's standard grids, 8/16/32 px cells (the same multi-scale idea as YuNet);
                                       # 4 = adds a finer 4 px grid for hairline cracks (slower; lower BATCH_DET to 4 if memory runs out)
    DET_CONTINUE=False,                # True = train the finished detector in your uploaded zip for EPOCHS_DET more rounds
    IMG_DET=1024, BATCH_DET=8, EPOCHS_DET=60,

    # Several Colab sessions: upload your newest SecondLook_models zip and run every cell (Run all).
    RETRAIN=False,      # False: models already in the uploaded zip are loaded, not trained again, and a model whose
                        # training was cut off carries on from its last checkpoint. True: train everything from scratch.
    SAVE_MINUTES=20,    # while a model trains, save a checkpoint into SecondLook_models.zip (and download it) this often

    WORKERS=2, SEED=42,
)


# ====================================================================================================
# Section 2. Folders and seed
# ====================================================================================================
SEED = CFG['SEED']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

REGIONS = ['arm', 'leg', 'shoulder']        # body parts the router tells apart
IMG_EXT = ('.jpg', '.jpeg', '.png')
WORK = Path(CFG['WORK']); DATA = WORK / 'data'; MODELS = WORK / 'models'
for d in (WORK, DATA, MODELS):
    d.mkdir(parents=True, exist_ok=True)

# Carry on from an earlier session: copy every model out of your newest uploaded zip. The browser may have renamed
# it (e.g. "SecondLook_models (3).zip"), so any SecondLook_models*.zip next to MODELS_ZIP counts.
uploads = sorted(Path(CFG['MODELS_ZIP']).parent.glob('SecondLook_models*.zip'), key=lambda p: p.stat().st_mtime)
if uploads and not CFG['RETRAIN']:
    with zipfile.ZipFile(uploads[-1]) as z:
        got = [n[7:] for n in z.namelist() if n.startswith('models/') and not n.endswith('/') and not (WORK / n).exists()]
        for name in got:
            z.extract(f'models/{name}', WORK)
    if got:
        print(f'From {uploads[-1].name}: {", ".join(got)}')
        print('Finished models are loaded instead of trained again; a model with a checkpoint carries on from it.')

PREVIOUS_DETECTOR = WORK / 'detector_previous.pt'
if CFG['DET_CONTINUE'] and not PREVIOUS_DETECTOR.exists():
    if not (MODELS / 'detector.pt').exists():
        raise FileNotFoundError(f"DET_CONTINUE=True: upload a SecondLook_models zip that holds detector.pt to "
                                f"{Path(CFG['MODELS_ZIP']).parent} first (Files panel)")
    shutil.copy(MODELS / 'detector.pt', PREVIOUS_DETECTOR)   # section 11 trains on from this copy
    print('DET_CONTINUE: the detector in your zip will be trained further in section 11')

if CFG['USE_DRIVE']:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        Path(CFG['DRIVE_DIR']).mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print('Google Drive not mounted:', e)
        CFG['USE_DRIVE'] = False


# ====================================================================================================
# Section 6. Shared code for the two classifiers
# ====================================================================================================
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torchvision import models

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img if img is not None else np.zeros((64, 64), np.uint8)

def letterbox(gray, size):
    h, w = gray.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out

def prep(gray, size=None):
    """Contrast-enhance and pad to a square."""
    return letterbox(_clahe.apply(gray), size or CFG['IMG_CLS'])

def to_tensor(square):
    x = np.repeat(square[None].astype(np.float32) / 255.0, 3, 0)
    return torch.from_numpy((x - MEAN) / STD)

def augment(g):
    if random.random() < 0.5:
        g = g[:, ::-1]
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-12, 12), random.uniform(0.9, 1.1))
    g = cv2.warpAffine(np.ascontiguousarray(g), M, (w, h))
    return np.clip(g.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-15, 15), 0, 255).astype(np.uint8)

class XrayDS(torch.utils.data.Dataset):
    def __init__(self, frame, target, train=False):
        self.paths, self.y, self.train = frame.path.tolist(), frame[target].tolist(), train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        g = prep(load_gray(self.paths[i]))
        return to_tensor(augment(g) if self.train else g), self.y[i]

def loader(frame, target, train=False):
    bs = CFG['BATCH_CLS']
    return torch.utils.data.DataLoader(XrayDS(frame, target, train), batch_size=bs, shuffle=train,
                                       drop_last=train and len(frame) > bs, num_workers=CFG['WORKERS'],
                                       pin_memory=DEVICE == 'cuda')

def make_model(n_out):
    weights = models.EfficientNet_B0_Weights.DEFAULT if CFG['PRETRAINED'] else None
    m = models.efficientnet_b0(weights=weights)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_out)
    return m.to(DEVICE)

@torch.no_grad()
def predict(model, dl):
    model.eval()
    outs, ys = [], []
    for x, y in dl:
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            outs.append(model(x.to(DEVICE)).float().cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(outs), torch.cat(ys)

def trained_already(name):
    """True when <name>.pt came finished from your uploaded zip (no unfinished-training note next to it)."""
    return (MODELS / f'{name}.pt').exists() and not (MODELS / f'{name}_progress.json').exists() and not CFG['RETRAIN']

def resume_point(name, steps_per_epoch, sched):
    """If <name>'s training was cut off, put the learning-rate schedule back where it stopped.
    Returns (rounds already done, best validation score so far)."""
    note = MODELS / f'{name}_progress.json'
    if CFG['RETRAIN'] or not note.exists():
        note.unlink(missing_ok=True)
        return 0, None
    p = json.loads(note.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # stepping the schedule without training steps is intended here
        for _ in range(p['epochs_done'] * steps_per_epoch):
            sched.step()
    print(f"{name}: carrying on after round {p['epochs_done']} (best validation score so far {p['best']:.4f}), "
          f"from the best weights saved before the cut-off")
    return p['epochs_done'], p['best']

class Checkpointer:
    """Saves SecondLook_models.zip (and downloads it) at most every SAVE_MINUTES while a model trains."""
    def __init__(self, label):
        self.label, self.last = label, time.time()
    def __call__(self, done, total):
        if done < total and time.time() - self.last >= CFG['SAVE_MINUTES'] * 60:
            save_progress(f'{self.label} round {done} of {total} (checkpoint)', quiet=True)
            self.last = time.time()

def fit(model, train_df, val_df, target, loss_fn, score_fn, epochs, name):
    """Train, keep the weights from the epoch with the best validation score. A note (<name>_progress.json) records
    how far training got, so a session that is cut off can carry on from the last checkpoint in the next one."""
    tl, vl = loader(train_df, target, train=True), loader(val_df, target)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['LR'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG['LR'], total_steps=epochs * len(tl))
    scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
    path, note = MODELS / f'{name}.pt', MODELS / f'{name}_progress.json'
    start, best = resume_point(name, len(tl), sched)
    if start:
        model.load_state_dict(torch.load(path, map_location=DEVICE))
    checkpoint = Checkpointer(name)
    for ep in range(start, epochs):
        model.train()
        total = 0.0
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(x)
        score = score_fn(*predict(model, vl))
        keep = best is None or score > best
        if keep:
            best = score
            torch.save(model.state_dict(), path)
        note.write_text(json.dumps({'epochs_done': ep + 1, 'best': best}))
        print(f'{name} epoch {ep + 1}/{epochs}  train loss {total / max(1, len(tl.dataset)):.4f}  val score {score:.4f}{"  (saved)" if keep else ""}')
        checkpoint(ep + 1, epochs)
    note.unlink(missing_ok=True)   # finished
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()

def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, np.asarray(s))) if len(np.unique(y)) == 2 else float('nan')

if 'df' in globals():  # not there in a new session that only reloads saved models
    TRAIN, VAL, TEST, EXT = (df[df.split == s] for s in ('train', 'val', 'test', 'external'))
    print({s: len(d) for s, d in zip(('train', 'val', 'test', 'external'), (TRAIN, VAL, TEST, EXT))})


# ====================================================================================================
# Section 6b. Heatmap and detector tools
# ====================================================================================================
from torchvision.ops import nms

def gradcam(model, x, layers=None):
    """Multi-layer LayerCAM. x: 1x3xHxW tensor. Returns (heatmap HxW in 0..1, fracture probability)."""
    layers = list(CFG['CAM_LAYERS'] if layers is None else layers)
    acts = {}
    hooks = [model.features[i].register_forward_hook(lambda m, inp, out, i=i: acts.__setitem__(i, out)) for i in layers]
    model.eval()
    try:
        logit = model(x.to(DEVICE))[0, 0]
        grads = torch.autograd.grad(logit, [acts[i] for i in layers])
    finally:
        for h in hooks:
            h.remove()
    grid = max((acts[i].shape[-2:] for i in layers), key=lambda s: s[0] * s[1])
    maps = []
    for i, g in zip(layers, grads):
        cam = F.relu((F.relu(g) * acts[i]).sum(1, keepdim=True))          # LayerCAM for one layer
        cam = F.interpolate(cam, size=tuple(grid), mode='bilinear', align_corners=False)
        maps.append(cam / cam.amax().clamp_min(1e-12))
    deep = maps[int(np.argmax([acts[i].shape[1] for i in layers]))]     # deepest layer = most fracture-specific
    cam = torch.stack(maps).mean(0) * deep                              # fine detail, gated by the deep map
    cam = (cam / cam.amax().clamp_min(1e-12))[0, 0].detach().cpu().numpy()
    gradcam.grid = tuple(int(v) for v in grid)
    return cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_LINEAR), float(torch.sigmoid(logit.detach()))

def overlay(square, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(cv2.addWeighted(cv2.cvtColor(square, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0), cv2.COLOR_BGR2RGB)

def detect(img, conf=0.25):
    """img: file path or image array. Returns (boxes as x1,y1,x2,y2 in pixels, confidences)."""
    detect.calls = getattr(detect, 'calls', 0) + 1
    if isinstance(img, np.ndarray) and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    r = detector.predict(img, imgsz=CFG['IMG_DET'], conf=conf, iou=CFG['NMS_IOU'], verbose=False,
                         device=0 if DEVICE == 'cuda' else 'cpu')[0]
    return r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy()

def merge(box_sets, conf_sets, iou=None):
    """Combine boxes from the whole image and the zoomed crops into one list, one box per fracture.
    A box is dropped as a duplicate if it overlaps a stronger box by more than NMS_IOU, or if 70% of the smaller
    of the two lies inside the other (the same crack seen whole in one crop and cut off at the edge of another).
    Separate fractures side by side (for example tibia and fibula) overlap little, so both are kept."""
    iou = CFG['NMS_IOU'] if iou is None else iou
    pairs = [(b, c) for b, c in zip(box_sets, conf_sets) if b is not None and len(b)]
    if not pairs:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b = torch.tensor(np.concatenate([p[0] for p in pairs]), dtype=torch.float32)
    c = torch.tensor(np.concatenate([p[1] for p in pairs]), dtype=torch.float32)
    keep = nms(b, c, iou).numpy()          # strongest first
    b, c = b[keep].numpy(), c[keep].numpy()
    final = []
    for i in range(len(b)):
        if all(inside_share(b[i], b[j]) < 0.7 for j in final):
            final.append(i)
    return b[final], c[final]

def inside_share(a, b):
    """Overlap of two boxes as a share of the smaller one (1.0 = one lies completely inside the other)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0

def rect_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def detect_in(gray, rect, conf):
    """Run the detector on one crop at full detector resolution; boxes come back in whole-image pixels."""
    x0, y0, x1, y1 = rect
    b, c = detect(np.ascontiguousarray(gray[y0:y1, x0:x1]), conf)
    return b + np.array([x0, y0, x0, y0], np.float32), c

def tiles(shape, grid, overlap=0.25):
    """Overlapping tiles covering the image in a grid x grid layout."""
    H, W = shape[:2]
    th, tw = min(H, int(H / grid * (1 + overlap))), min(W, int(W / grid * (1 + overlap)))
    rects = []
    for gy in range(grid):
        for gx in range(grid):
            x0 = int(round(gx * (W - tw) / max(1, grid - 1))); y0 = int(round(gy * (H - th) / max(1, grid - 1)))
            rects.append((x0, y0, x0 + tw, y0 + th))
    return rects

def grid_look(gray, conf=None, grids=(2,)):
    """Second look by tiles. grids=(2,): 4 overlapping tiles, each zoomed 2x.
    grids=(2, 3): the 'pyramid', tiles of three sizes (the whole image from the first pass, 2x2 and 3x3).
    Small cracks get 2-3x more pixels, while a long fracture still fits whole in the bigger tiles."""
    conf = CFG['TILE_CONF'] if conf is None else conf
    rects = [r for g in grids for r in tiles(gray.shape, g)]
    found = [detect_in(gray, r, conf) for r in rects]
    boxes, confs = merge([f[0] for f in found], [f[1] for f in found])
    return boxes, confs, rects

def square_to_image(x, y, shape, size):
    """Map a point on the classifier's padded square (see letterbox) back to the original image."""
    h, w = shape[:2]
    s = size / max(h, w)
    return (x - (size - max(1, round(w * s))) // 2) / s, (y - (size - max(1, round(h * s))) // 2) / s

def suspicious_spots(gray, weak_boxes, weak_confs, cam=None):
    """Places worth a closer look: detector candidates too weak to report, and the hottest parts of the
    classifier heatmap. Returns [(centre x, centre y, size, score, source)], most suspicious first."""
    H, W = gray.shape[:2]
    spots = [((x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1), float(c), 'detector')
             for (x1, y1, x2, y2), c in zip(weak_boxes, weak_confs)]
    if cam is not None:
        size = cam.shape[0]
        n, lab, stats, cents = cv2.connectedComponentsWithStats((cam >= CFG['SPOT_HEAT']).astype(np.uint8), 8)
        for k in range(1, n):
            cx, cy = square_to_image(cents[k][0], cents[k][1], gray.shape, size)
            ext = max(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]) * max(H, W) / size
            spots.append((cx, cy, ext, float(cam[lab == k].max()), 'heatmap'))
    return sorted(spots, key=lambda sp: -sp[3])

def guided_look(gray, weak_boxes, weak_confs, cam=None, conf=None, found=None):
    """Second look, version 2: zoom in only where the models are suspicious. Each spot is cropped with
    context (3x its size, at least a third of the image's short side) and checked again at full resolution.
    Returns (boxes, confs, rects); rects is empty when nothing looked suspicious."""
    conf = CFG['LOOK_CONF'] if conf is None else conf
    H, W = gray.shape[:2]
    rects = []
    for cx, cy, ext, score, src in suspicious_spots(gray, weak_boxes, weak_confs, cam):
        if found is not None and any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in found):
            continue  # already marked: spend the zoom on finding a different fracture
        side = int(min(max(3 * ext, min(H, W) / 3), H, W))
        x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
        r = (x0, y0, x0 + side, y0 + side)
        if all(rect_iou(r, q) < 0.5 for q in rects):
            rects.append(r)
        if len(rects) >= CFG['MAX_SPOTS']:
            break
    found = [detect_in(gray, r, conf) for r in rects]
    boxes, confs = merge([f[0] for f in found], [f[1] for f in found])
    return boxes, confs, rects

class UNet(nn.Module):
    """U-Net with a ResNet encoder. The encoder shrinks the X-ray step by step (1/2 down to 1/32 of its size) to work
    out what it shows; the decoder grows it back to full size; skip connections hand each decoder step the
    encoder's detail at the same size, so thin crack lines are not lost. Output: a fracture score for every pixel."""
    def __init__(self, encoder='resnet34', pretrained=True):
        super().__init__()
        weights = {'resnet18': models.ResNet18_Weights.DEFAULT, 'resnet34': models.ResNet34_Weights.DEFAULT}[encoder] if pretrained else None
        r = getattr(models, encoder)(weights=weights)
        self.stem, self.pool = nn.Sequential(r.conv1, r.bn1, r.relu), r.maxpool
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])   # 64, 128, 256, 512 channels
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.dec = nn.ModuleList([block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64), block(64 + 64, 64)])
        self.head = nn.Sequential(block(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        s0 = self.stem(x)                     # 1/2 size
        s1 = self.enc[0](self.pool(s0))       # 1/4
        s2 = self.enc[1](s1)                  # 1/8
        s3 = self.enc[2](s2)                  # 1/16
        y = self.enc[3](s3)                   # 1/32
        for skip, blk in zip((s3, s2, s1, s0), self.dec):
            y = F.interpolate(y, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.head(y)

def make_unet(pretrained=None):
    return UNet(CFG['UNET_ENCODER'], CFG['PRETRAINED'] if pretrained is None else pretrained).to(DEVICE)

def save_unet(model, path):
    """Half-precision copy: half the size in SecondLook_models.zip, same heatmap."""
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, path)

def load_unet(path):
    m = make_unet(pretrained=False)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(path, map_location=DEVICE).items()})
    return m.eval()

def square_to_full(sq, shape):
    """Undo letterbox(): crop the padding off a map made on the padded square and stretch it to the image size."""
    h, w = shape[:2]
    size = sq.shape[0]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    return cv2.resize(np.ascontiguousarray(sq[y0:y0 + nh, x0:x0 + nw]), (w, h), interpolation=cv2.INTER_LINEAR)

@torch.no_grad()
def unet_heatmap(gray, model=None):
    """Fracture probability for every pixel of the X-ray (0..1, same size as the image). Averaged with a mirrored copy."""
    model = unet if model is None else model
    model.eval()
    x = to_tensor(prep(gray, CFG['UNET_SIZE']))[None].to(DEVICE)
    x = torch.cat([x, torch.flip(x, dims=[3])])
    with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
        p = torch.sigmoid(model(x).float())
    sq = ((p[0, 0] + torch.flip(p[1, 0], dims=[1])) / 2).cpu().numpy()
    return square_to_full(sq, gray.shape)

def heat_spots(heat, conf=None):
    """The separate hot spots of a U-Net heatmap, normally one per fracture.
    Returns boxes (x1, y1, x2, y2) around each hot spot and its peak value."""
    conf = CFG['UNET_CONF'] if conf is None else conf
    H, W = heat.shape[:2]
    s = min(1.0, 1024 / max(H, W))
    small = cv2.resize(heat, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else heat
    n, lab, stats, _ = cv2.connectedComponentsWithStats((small >= conf).astype(np.uint8), 8)
    boxes, peaks = [], []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < CFG['UNET_MIN_AREA'] * small.size:
            continue
        pad = 0.15 * max(w, h) + 2
        boxes.append([max(0, (x - pad) / s), max(0, (y - pad) / s), min(W, (x + w + pad) / s), min(H, (y + h + pad) / s)])
        peaks.append(float(small[lab == k].max()))
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(peaks, np.float32)

def heat_overlay(gray, heat, boxes=None):
    """The X-ray with the U-Net heatmap on top (blue = nothing, red = fracture) and each hot spot outlined."""
    base = cv2.cvtColor(_clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    col = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.15 + 0.5 * np.clip(heat, 0, 1))[..., None]
    out = (base * (1 - alpha) + col * alpha).astype(np.uint8)
    t = max(1, gray.shape[1] // 400)
    for x1, y1, x2, y2 in ([] if boxes is None else boxes.astype(int)):
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), t)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

def find_fractures(gray, look=None, cam=None, heat=None):
    """First pass on the whole image, then a second look:
    'pyramid' (tiles of 3 sizes), 'grid' (2x2 tiles), 'guided' (zoom where the models are suspicious; falls back
    to 'grid' if nothing is) or 'none'. With LOOK_ALWAYS=False the second look is skipped once any box reaches 0.5,
    which is faster but tends to stop at the first fracture. Returns boxes, confidences, which second look ran
    and the zoomed crops."""
    look = CFG['LOOK'] if look is None else look
    b_all, c_all = detect(gray, min(CFG['SPOT_CONF'], CFG['DET_CONF']))
    strong = c_all >= CFG['DET_CONF']
    boxes, confs = merge([b_all[strong]], [c_all[strong]])
    confident = len(confs) and confs.max() >= 0.5
    used, rects = 'none', []
    if look != 'none' and not (confident and not CFG['LOOK_ALWAYS']):
        used, b2, c2 = look, None, None
        if look == 'guided':
            b2, c2, rects = guided_look(gray, b_all[~strong], c_all[~strong], cam, found=boxes)
            if not rects:
                used = 'grid'
        if used in ('grid', 'pyramid'):
            b2, c2, rects = grid_look(gray, grids=(2, 3) if used == 'pyramid' else (2,))
        boxes, confs = merge([boxes, b2], [confs, c2])
    if heat is not None:
        boxes, confs, hot_rects = second_fracture_search(gray, heat, boxes, confs)
        rects = list(rects) + hot_rects
        used = used + '+unet' if used != 'none' else 'unet'
    return boxes, confs, used, rects

def second_fracture_search(gray, heat, boxes, confs):
    """Go through every U-Net hot spot that has no box yet: that is where a 2nd or 3rd fracture would be.
    Each one gets a zoomed detector check; the hot spot's own box is also kept if it is strong (>= UNET_CONF).
    Runs even after a confident fracture was found. Returns boxes, confidences and the zoomed crops."""
    H, W = gray.shape[:2]
    hb, hp = heat_spots(heat, min(CFG['SPOT_UNET'], CFG['UNET_CONF']))
    extra_b, extra_c, rects = [], [], []
    for b, peak in zip(hb, hp):
        if any(inside_share(b, q) >= 0.5 for q in boxes):
            continue  # already marked
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = int(min(max(3 * max(b[2] - b[0], b[3] - b[1]), min(H, W) / 4), H, W))
        x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
        rect = (x0, y0, x0 + side, y0 + side)
        db, dc = detect_in(gray, rect, CFG['LOOK_CONF'])
        rects.append(rect); extra_b.append(db); extra_c.append(dc)
        if peak >= CFG['UNET_CONF']:
            extra_b.append(b[None]); extra_c.append(np.array([peak], np.float32))
    boxes, confs = merge([boxes] + extra_b, [confs] + extra_c)
    return boxes, confs, rects

def gt_boxes(r, shape):
    """The doctors' boxes for one image, in pixels."""
    H, W = shape[:2]
    return np.array([[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]
                     for _, x, y, w, h in parse_yolo(r.boxes)], np.float32).reshape(-1, 4)

def match_boxes(pred, gt):
    """Pair predicted and true boxes one-to-one (a prediction counts for one fracture only). A pair matches if they
    overlap by 10% or more, or the prediction's centre is inside the true box.
    Returns (true fractures found, predicted boxes that match no fracture)."""
    pairs = []
    for i, p in enumerate(pred):
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        for j, g in enumerate(gt):
            o = rect_iou(p, g)
            if o >= 0.1 or (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]):
                pairs.append((o, i, j))
    used_p, used_g = set(), set()
    for o, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j)
    return len(used_g), len(pred) - len(used_p)

def fracture_scores(res):
    """Summary table from per-X-ray results with columns n_true, n_found, n_false, flagged, fracture."""
    p, n = res[res.fracture], res[~res.fracture]
    multi = p[p.n_true >= 2]
    return pd.Series({'fracture X-rays': len(p), 'normal X-rays': len(n),
                      'fracture X-rays flagged': p.flagged.mean() if len(p) else np.nan,
                      'fractures found (each one)': p.n_found.sum() / max(1, p.n_true.sum()),
                      'X-rays with 2+ fractures': len(multi),
                      '...all of them found': (multi.n_found == multi.n_true).mean() if len(multi) else np.nan,
                      'wrong boxes per X-ray': res.n_false.mean(),
                      'normal X-rays flagged': n.flagged.mean() if len(n) else np.nan})

second_look = lambda gray: grid_look(gray)[:2]  # name used by older versions of this notebook

def unpack_models_zip():
    """Copy the models out of an uploaded SecondLook_models.zip into the models folder (never overwrites)."""
    z = Path(CFG['MODELS_ZIP'])
    if not z.exists():
        return False
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if name.startswith('models/') and not name.endswith('/') and not (WORK / name).exists():
                zf.extract(name, WORK)
    return True

def restore_models():
    """Load saved models if they are not already in memory."""
    global router, classifier, detector, CLS_THR, unet
    from ultralytics import YOLO
    needed = ('router.pt', 'classifier.pt', 'detector.pt', 'thresholds.json')
    if not all((MODELS / f).exists() for f in needed) and unpack_models_zip():
        print('Loaded models from', CFG['MODELS_ZIP'])
    if CFG['USE_DRIVE']:
        for f in needed:
            if not (MODELS / f).exists() and (Path(CFG['DRIVE_DIR']) / 'models' / f).exists():
                shutil.copy(Path(CFG['DRIVE_DIR']) / 'models' / f, MODELS / f)
    missing = [f for f in needed if not (MODELS / f).exists()]
    assert not missing, f'Missing {missing}: train them (sections 7-11) or upload SecondLook_models.zip to /content'
    if 'router' not in globals():
        router = make_model(len(REGIONS)); router.load_state_dict(torch.load(MODELS / 'router.pt', map_location=DEVICE)); router.eval()
    if 'classifier' not in globals():
        classifier = make_model(1); classifier.load_state_dict(torch.load(MODELS / 'classifier.pt', map_location=DEVICE)); classifier.eval()
    if 'detector' not in globals():
        detector = YOLO(str(MODELS / 'detector.pt'))
    if 'CLS_THR' not in globals():
        CLS_THR = json.loads((MODELS / 'thresholds.json').read_text())['cls_thr']
    if 'unet' not in globals() and (MODELS / 'unet.pt').exists():
        unet = load_unet(MODELS / 'unet.pt')
    saved = json.loads((MODELS / 'thresholds.json').read_text())
    for key in ('DET_CONF', 'TILE_CONF', 'UNET_CONF', 'SPOT_UNET'):  # cut-offs chosen in sections 12 / 12b, if they ran
        if key.lower() in saved:
            CFG[key] = saved[key.lower()]

def save_progress(step='', quiet=False):
    """Pack everything trained so far into SecondLook_models.zip and send it to your computer.
    Called automatically after each model is trained, so a Colab reset only loses the step in progress.
    The browser download only works while this Colab tab is open; with USE_DRIVE=True a copy also goes to Drive."""
    zip_path = Path(CFG['MODELS_ZIP'])
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(MODELS.glob('*')):
            z.write(f, f'models/{f.name}')
        for f in ('manifest.csv', 'hard_case_results.csv'):
            if (WORK / f).exists():
                z.write(WORK / f, f)
        run_dir = WORK / 'runs' / 'detector'
        if run_dir.exists():
            for f in sorted(run_dir.glob('*')):
                if f.is_file():
                    z.write(f, f'detector_run/{f.name}')
    names = sorted(zipfile.ZipFile(zip_path).namelist())
    print(f'Saved progress{" after " + step if step else ""}: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, '
          f'models: {", ".join(n[7:] for n in names if n.startswith("models/")) or "none yet"})')
    if not quiet:
        for name in names:
            print('  ', name)
    try:
        from google.colab import files
        files.download(str(zip_path))
    except Exception as e:
        print('  automatic download not available here:', e)
    if CFG['USE_DRIVE']:
        try:
            shutil.copy(zip_path, Path(CFG['DRIVE_DIR']) / zip_path.name)
            print('  also copied to', CFG['DRIVE_DIR'])
        except Exception as e:
            print('  Drive copy failed:', e)
    return zip_path


# ====================================================================================================
# Section 14. Full pipeline
# ====================================================================================================
from ultralytics import YOLO

restore_models()

def analyse(image, look=None, min_conf=None):
    """image: file path or image array (grayscale or RGB). look: 'guided', 'grid' or 'none' (default: CFG['LOOK']).
    min_conf: hide boxes below this confidence (the web demo's filter, default 0.2 there); None keeps every box.
    Returns a dict with the findings and two pictures."""
    if isinstance(image, (str, Path)):
        gray = load_gray(image)
    else:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)

    square = prep(gray)
    x = to_tensor(square)[None]
    with torch.no_grad():
        rp = torch.softmax(router(x.to(DEVICE)).float(), 1)[0].cpu().numpy()
    region = REGIONS[int(rp.argmax())]
    cam, prob = gradcam(classifier, x)
    heat = unet_heatmap(gray) if CFG['USE_UNET'] and 'unet' in globals() else None

    boxes, confs, used, rects = find_fractures(gray, look, cam, heat)
    if min_conf:   # confidence filter: show only boxes at or above min_conf
        keep = confs >= min_conf
        boxes, confs = boxes[keep], confs[keep]

    if len(confs) and confs.max() >= 0.5:
        verdict = 'Fracture likely' if len(confs) < 2 else f'{len(confs)} possible fractures, at least one likely'
    elif len(confs) or prob >= CLS_THR:
        verdict = 'Possible subtle fracture: needs review'
    else:
        verdict = 'No fracture found'

    drawn = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    t = max(2, gray.shape[1] // 300)
    for x1, y1, x2, y2 in rects:  # zoomed crops of the second look, thin blue
        cv2.rectangle(drawn, (x1, y1), (x2, y2), (60, 160, 255), max(1, t // 2))
    for (x1, y1, x2, y2), c in zip(boxes.astype(int), confs):
        colour = (255, 60, 60) if c >= 0.5 else (255, 190, 0)
        cv2.rectangle(drawn, (x1, y1), (x2, y2), colour, t)
        cv2.putText(drawn, f'{c:.2f}', (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, colour, t)

    if heat is not None:   # U-Net heatmap: one hot spot per fracture
        spots, _ = heat_spots(heat)
        heat_img, heat_kind = heat_overlay(gray, heat, spots), f'U-Net, {len(spots)} hot spot(s)'
    else:                  # no U-Net: the classifier's heatmap (usually one spot only)
        spots, heat_img, heat_kind = [], overlay(square, cam), 'classifier'
    return dict(region=region, region_conf=float(rp.max()), fracture_prob=prob, boxes=boxes, confs=confs,
                second_look=used, zoom_crops=rects, verdict=verdict, boxes_image=drawn, heatmap_image=heat_img,
                heatmap_kind=heat_kind, hot_spots=len(spots))


# ====================================================================================================
# Section 15. Web demo
# ====================================================================================================
import gradio as gr

def demo_fn(image, look, min_conf=0.2):
    if image is None:
        return None, None, 'Upload an X-ray first.'
    r = analyse(image, look, min_conf)
    text = (f"### {r['verdict']}\n"
            f"- Body region: **{r['region']}** (confidence {r['region_conf']:.0%})\n"
            f"- Classifier abnormality score: **{r['fracture_prob']:.0%}** (review threshold {CLS_THR:.0%})\n"
            f"- Possible fractures marked: **{len(r['confs'])}**" + (f", strongest {r['confs'].max():.0%}" if len(r['confs']) else '') + '\n'
            f"- Showing fractures with confidence of at least **{min_conf:.0%}** (filter)\n"
            f"- Second look: **{r['second_look']}** ({len(r['zoom_crops'])} zoomed crops)\n"
            f"- Heatmap: **{r['heatmap_kind']}**\n\n"
            '*Research prototype. Not a medical device. Not for diagnosis.*')
    return r['boxes_image'], r['heatmap_image'], text

demo = gr.Interface(
    fn=demo_fn,
    inputs=[gr.Image(type='numpy', label='X-ray (arm, leg or shoulder)'), gr.Radio(['pyramid', 'guided', 'grid', 'none'], value=CFG['LOOK'], label='Second look'),
            gr.Slider(0.0, 1.0, value=0.2, step=0.05, label='Show fractures with confidence above (filter)')],
    outputs=[gr.Image(label='Detector boxes (red = confident, yellow = unsure, blue = zoomed crops)'), gr.Image(label='Fracture heatmap (one hot spot per fracture with the U-Net)'), gr.Markdown()],
    title='SecondLook: limb fracture detection')


# ====================================================================================================
# JSON API for the web front end (app only, not in the notebook)
# ====================================================================================================
# JSON API for the web front end (web/index.html). Not part of the notebook: it calls the notebook's functions and
# returns every stage's output as JSON instead of pictures, so a static web page can draw them itself.
#
#   POST /gradio_api/call/analyse_json   {"data": ["data:image/png;base64,...", "{\"look\": \"pyramid\"}"]}
#   GET  /gradio_api/call/analyse_json/<event_id>   (server-sent events; the last "data:" line holds the result)
import base64, io, json, time

API_VERSION = 'secondlook-json-1'
API_DEFAULTS = dict(look=CFG['LOOK'], det_conf=float(CFG['DET_CONF']), tile_conf=float(CFG['TILE_CONF']),
                    unet_conf=float(CFG['UNET_CONF']), spot_unet=float(CFG['SPOT_UNET']))
API_MAX_BYTES, API_MAX_SIDE, API_MIN_SIDE = 20_000_000, 4096, 64


def _api_image(data):
    """A data URL or plain base64 string of a PNG or JPG -> grayscale uint8 array (read as load_gray() reads files)."""
    if not isinstance(data, str) or not data.strip():
        raise gr.Error('No image received.')
    b64 = data.split(',', 1)[1] if data.lstrip().startswith('data:') else data
    try:
        raw = base64.b64decode(b64)
    except Exception:
        raise gr.Error('The image is not valid base64.')
    if len(raw) > API_MAX_BYTES:
        raise gr.Error('The image is larger than 20 MB.')
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise gr.Error('Could not read the image. Upload a PNG or JPG X-ray.')
    h, w = gray.shape[:2]
    if min(h, w) < API_MIN_SIDE:
        raise gr.Error(f'The image is too small ({w} x {h} pixels); it needs at least {API_MIN_SIDE} pixels a side.')
    s = API_MAX_SIDE / max(h, w)
    if s < 1:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray)


def _api_options(text):
    """Request settings as a JSON object; missing keys take the validated defaults from thresholds.json."""
    try:
        opts = json.loads(text) if isinstance(text, str) and text.strip() else (text or {})
    except Exception:
        raise gr.Error('Options must be a JSON object.')
    if not isinstance(opts, dict):
        raise gr.Error('Options must be a JSON object.')
    t = dict(API_DEFAULTS)
    if 'look' in opts:
        if opts['look'] not in ('pyramid', 'guided', 'grid', 'none'):
            raise gr.Error('look must be pyramid, guided, grid or none.')
        t['look'] = opts['look']
    for k in ('det_conf', 'tile_conf', 'unet_conf', 'spot_unet'):
        if k in opts:
            v = float(opts[k])
            if not 0.01 <= v <= 0.99:
                raise gr.Error(f'{k} must be between 0.01 and 0.99.')
            t[k] = v
    return t


def _api_png(a):
    """Small grayscale PNG (longest side at most 512 px) of a 0..1 map, as a data URL."""
    h, w = a.shape[:2]
    s = min(1.0, 512 / max(h, w))
    small = cv2.resize(a, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else a
    ok, buf = cv2.imencode('.png', (np.clip(small, 0, 1) * 255).astype(np.uint8))
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()


def _api_search(gray, look, cam, heat, t):
    """find_fractures() with the cut-offs taken from t instead of CFG, so one request's settings never change another
    request. Same steps and, with the default cut-offs, the same boxes. Also records where each box came from."""
    sets = []                                    # (boxes, confs, source) of every candidate set
    b_all, c_all = detect(gray, min(CFG['SPOT_CONF'], t['det_conf']))
    strong = c_all >= t['det_conf']
    sets.append((b_all[strong], c_all[strong], 'detector'))
    boxes, confs = merge([b_all[strong]], [c_all[strong]])
    confident = len(confs) and confs.max() >= 0.5
    used, rects = 'none', []
    if look != 'none' and not (confident and not CFG['LOOK_ALWAYS']):
        used, b2, c2 = look, None, None
        if look == 'guided':
            b2, c2, rects = guided_look(gray, b_all[~strong], c_all[~strong], cam, found=boxes)
            if not rects:
                used = 'grid'
        if used in ('grid', 'pyramid'):
            b2, c2, rects = grid_look(gray, conf=t['tile_conf'], grids=(2, 3) if used == 'pyramid' else (2,))
        if b2 is not None:
            sets.append((b2, c2, 'zoomed tile' if used in ('grid', 'pyramid') else 'zoomed spot'))
        boxes, confs = merge([boxes, b2], [confs, c2])
    spots = []
    if heat is not None:                        # second_fracture_search() with the cut-offs from t
        H, W = gray.shape[:2]
        hb, hp = heat_spots(heat, min(t['spot_unet'], t['unet_conf']))
        extra_b, extra_c, hot_rects = [], [], []
        for b, peak in zip(hb, hp):
            spots.append(dict(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3]), peak=float(peak),
                              searched=False))
            if any(inside_share(b, q) >= 0.5 for q in boxes):
                continue
            spots[-1]['searched'] = True
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = int(min(max(3 * max(b[2] - b[0], b[3] - b[1]), min(H, W) / 4), H, W))
            x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
            rect = (x0, y0, x0 + side, y0 + side)
            db, dc = detect_in(gray, rect, CFG['LOOK_CONF'])
            hot_rects.append(rect); extra_b.append(db); extra_c.append(dc)
            sets.append((db, dc, 'U-Net search'))
            if peak >= t['unet_conf']:
                extra_b.append(b[None]); extra_c.append(np.array([peak], np.float32))
                sets.append((b[None], np.array([peak], np.float32), 'U-Net hot spot'))
        boxes, confs = merge([boxes] + extra_b, [confs] + extra_c)
        rects = list(rects) + hot_rects
        used = used + '+unet' if used != 'none' else 'unet'
    source = []
    for b, c in zip(boxes, confs):
        src = 'detector'
        for sb, sc, name in sets:
            if len(sb) and np.any(np.all(np.isclose(sb, b, atol=1e-3), axis=1) & np.isclose(sc, c, atol=1e-6)):
                src = name
                break
        source.append(src)
    return boxes, confs, used, rects, source, spots


def analyse_json(image: str, options: str = '{}') -> dict:
    """Analyse one X-ray and return every stage's output as JSON: body region, classifier score, all boxes down to
    det_conf (the page applies its own confidence filter), zoomed crops, U-Net hot spots and heatmap, timings."""
    gray = _api_image(image)
    t = _api_options(options)
    ms = {}
    calls0 = getattr(detect, 'calls', 0)
    t0 = time.perf_counter()
    square = prep(gray)
    x = to_tensor(square)[None]
    with torch.no_grad():
        rp = torch.softmax(router(x.to(DEVICE)).float(), 1)[0].cpu().numpy()
    ms['router'] = (time.perf_counter() - t0) * 1000; t1 = time.perf_counter()
    cam, prob = gradcam(classifier, x)
    ms['classifier'] = (time.perf_counter() - t1) * 1000; t1 = time.perf_counter()
    heat = unet_heatmap(gray) if CFG['USE_UNET'] and 'unet' in globals() else None
    ms['unet'] = (time.perf_counter() - t1) * 1000; t1 = time.perf_counter()
    boxes, confs, used, rects, source, spots = _api_search(gray, t['look'], cam, heat, t)
    ms['detector'] = (time.perf_counter() - t1) * 1000
    ms['total'] = (time.perf_counter() - t0) * 1000
    order = np.argsort(-confs) if len(confs) else []
    H, W = gray.shape[:2]
    unet = dict(available=heat is not None)
    if heat is not None:
        unet.update(peak=float(heat.max()), area=float((heat >= t['unet_conf']).mean()), spots=spots,
                    heatmap=_api_png(heat))
    return dict(
        api=API_VERSION, image=dict(width=int(W), height=int(H)),
        region=dict(label=REGIONS[int(rp.argmax())], confidence=float(rp.max()),
                    probs={r: float(p) for r, p in zip(REGIONS, rp)}),
        classifier=dict(probability=float(prob), threshold=float(CLS_THR)),
        boxes=[dict(x1=float(boxes[i][0]), y1=float(boxes[i][1]), x2=float(boxes[i][2]), y2=float(boxes[i][3]),
                    conf=float(confs[i]), source=source[i]) for i in order],
        zoom_crops=[[int(v) for v in r] for r in rects], second_look=used,
        detector_runs=int(getattr(detect, 'calls', 0) - calls0), unet=unet,
        thresholds=dict(t, cls_thr=float(CLS_THR), min_conf_default=0.2),
        timings_ms={k: round(v, 1) for k, v in ms.items()}, device=DEVICE,
        note='Research prototype. Not a medical device. Not for diagnosis.')


# Share the web demo's queue slot, so the models analyse one X-ray at a time (gradcam() hooks the shared classifier).
_MODEL_QUEUE = next((bf.concurrency_id for bf in demo.fns.values() if bf.fn is demo_fn), None)
with demo:   # adds the endpoint to the web demo's server; the page itself does not change
    gr.api(analyse_json, api_name='analyse_json', concurrency_id=_MODEL_QUEUE)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='SecondLook web demo')
    ap.add_argument('--share', action='store_true', help='also create a public gradio.live link (valid 72 hours)')
    ap.add_argument('--port', type=int, default=int(os.environ.get('GRADIO_SERVER_PORT', 7860)))
    args = ap.parse_args()
    demo.queue().launch(share=args.share, server_port=args.port)
