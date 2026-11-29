# SecondLook: AI Detection of Limb Fractures in Road-Crash X-rays

[![Open the live demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/ChargingTREX/SecondLook)

SecondLook is a deep learning second reader for arm, leg and shoulder X-rays. It marks every possible fracture with a box,
including hairline cracks and a second or third fracture in the same X-ray, shows a fracture heatmap, and gives a
plain-language verdict.

**Deep Learning (CDS301) project** · School of Computing and Data Science, Sai University · Semester V, 2026–27  
**Team:** Arun Balaji S (240200057), Jeffrey Harris (240200068) · **Faculty:** Dr Krishna Kant Singh

**Live demo:** https://huggingface.co/spaces/ChargingTREX/SecondLook · **Web workstation:** https://chargingtrex.github.io/deep-learining-project-secondlook-/ · **Report:** [report/SecondLook_Project_Report.pdf](report/SecondLook_Project_Report.pdf) · **Presentation:** [presentation/SecondLook_Presentation.pdf](presentation/SecondLook_Presentation.pdf) · **Final notebook:** [notebooks/SecondLook_Final.ipynb](notebooks/SecondLook_Final.ipynb)

> Research prototype. Not a medical device. Not for diagnosis.

![SecondLook web app](figures/ui_result.png)

## What is in this repository

| Path | Contents |
|---|---|
| `notebooks/SecondLook_Final.ipynb` | **Final notebook**: all 17 steps, from downloading the data to the web demo, with the outputs of our final Colab run (T4 GPU), plus a results summary (section 18) |
| `report/SecondLook_Project_Report.docx` / `.pdf` | Project report (course template) |
| `presentation/SecondLook_Presentation.pdf` / `.pptx` | Project presentation, 13 slides (the PowerPoint file holds each slide as a picture) |
| `app/app.py` | Web app (Gradio), built from notebook sections 1, 2, 6, 6b, 14 and 15 |
| `models/` | Trained models: `router.pt`, `classifier.pt` (EfficientNet-B0), `detector.pt` (YOLO11s), `unet.pt` (U-Net, ResNet34 encoder), `thresholds.json` (cut-offs chosen on validation data) |
| `results/` | `manifest.csv` (split of all 44,422 images), detector training curves and metrics, CPU re-run on FracAtlas test X-rays, functional test results, timings |
| `figures/` | Pipeline and architecture diagrams, training curves, example predictions, app screenshot |
| `tests/test_api.py` | Functional tests against the running app |
| `samples/` | Two FracAtlas test X-rays to try the app (CC BY 4.0) |
| `docs/` | **Web workstation**: a static front end (based on the OrthoVision workstation design) that calls the models on the Hugging Face Space; ready for GitHub Pages or Vercel |
| `tools/build_web_data.py` | Builds the web workstation's data files (sample results, training log, split) |
| `huggingface_space/` | Files of the [Hugging Face Space](https://huggingface.co/spaces/ChargingTREX/SecondLook) (it downloads `app/app.py` and `models/` from this repository at start-up) |

## How it works

![Pipeline](figures/pipeline.png)

1. **Region router** (EfficientNet-B0): says whether the X-ray shows an arm, a leg or a shoulder.
2. **Abnormality classifier** (EfficientNet-B0): gives a fracture/abnormality score and a LayerCAM heatmap.
3. **Fracture detector** (YOLO11s, 1024 px input, 3 grids of 8, 16 and 32-pixel cells): draws a box around each fracture.
4. **U-Net** (ResNet34 encoder): gives a fracture score for every pixel, so each fracture gets its own hot spot.
5. **Second look**: the detector re-checks zoomed tiles (the "pyramid") and a zoomed crop around every U-Net hot spot that
   has no box yet. All boxes are merged (non-maximum suppression at IoU 0.6, and a box lying 70% inside a stronger one is dropped).
6. **Confidence filter**: the app shows only fractures whose box confidence is at least the value on the filter slider
   (default **0.2**). The evaluation used the validation cut-off of 0.05; at 0.2 fewer wrong boxes appear, but weak boxes on
   real fractures are hidden too (in `samples/fracatlas_IMG0002591_fracture.png`, 2 of the 4 fractures show at 0.2, all 4 at 0.05).
7. **Verdict**: a shown box with confidence ≥ 0.5 gives *Fracture likely*; any shown box, or a classifier score ≥ 0.615, gives
   *Possible subtle fracture: needs review*; otherwise *No fracture found*.

## Data

### Datasets and total size

We combined six public datasets and kept only arm, leg and shoulder X-rays (wrist, hand, foot and hip are out of scope).
All **46,376** in-scope images were checked for duplicates; **44,422** X-rays remain.

| Dataset | Images used | Body parts | Labels | Used for |
|---|---|---|---|---|
| MURA v1.1 (Stanford) | 17,606 | elbow, forearm, humerus, shoulder | abnormal / normal per study | router, classifier |
| FracAtlas | 2,195 | leg; shoulder held out | boxes and fracture outlines | all models; shoulder = unseen-hospital test |
| Kaggle bone-fracture detection (Roboflow export) | 1,029 | arm, shoulder | boxes | all models |
| BoneFract (Pakistan) | 22,056 | arm, thigh, lower leg | fracture / normal | router, classifier |
| HBFMID | 1,536 | mixed, ~20% MRI, body part not labelled | boxes | training only |
| Human Bone Fractures | 0 of 1,536 | same images as HBFMID | boxes | dropped by the duplicate check |
| **Total** | **44,422** | | | |

### How we processed the data

- **One clean image list.** Every dataset was read into one table (path, body region, label, source, patient/study group,
  split, box file). Unreadable or cut-off files were skipped (30 in FracAtlas), and 25,875 BoneFract images of out-of-scope
  body parts were left out. HBFMID's "Healthy" boxes mark a normal X-ray.
- **Labels.** MURA labels a whole study "abnormal", which also covers implants and arthritis, so for arm and shoulder the
  classifier learns "abnormal" rather than strictly "fracture". The detector learns only from fracture boxes. The U-Net learns
  from FracAtlas fracture outlines (922 fractures in 717 X-rays) and from boxes drawn as ellipses.
- **Image pre-processing.** Grayscale, CLAHE contrast enhancement (clip 2.0, 8×8 tiles), then padding to a square instead of
  squashing, because squashing changes how thin cracks look. 512 px for the router, classifier and U-Net; 1024 px for the detector.
- **Augmentation.** Flips, ±12° rotation, 0.9–1.1 scaling and brightness/contrast changes; for the detector, brightness ±30%,
  ±10° rotation, flips and 50% mosaic, and no colour changes because X-rays are grayscale.

### Duplicate check

Public fracture datasets often re-publish each other's X-rays, resized, flipped, turned a few degrees or made brighter.
A copy in both the training and the test set would make the test score look better than it is, so every image was compared
with every other image (notebook section 4b):

1. **Coarse search.** Each image is shrunk to a blurred 16×16 thumbnail; the 16 most similar images (over 4 flips) become candidates.
2. **Fine score.** The candidates are compared as 64×64 thumbnails over 4 flips and 9 rotations (−6° to +6°).
3. **Detail check.** Borderline pairs are aligned (ECC) and compared on fine bone texture, which tells two exposures of the same
   X-ray apart from two similar-looking knees.

A pair counts as a copy when the fine score is ≥ 0.995, or ≥ 0.985 with a detail score ≥ 0.85. The check found **6,883 copy
pairs**: 6,186 between HBFMID and Human Bone Fractures, 618 between the Kaggle set and MURA, 44 inside FracAtlas, 16 inside
HBFMID and 19 inside Human Bone Fractures. Copies were joined into groups (699 groups, the largest with 23 images) so that they
always land in the same split, and repeats across datasets were dropped: 418 MURA images and all 1,536 Human Bone Fractures
images.

### Train / validation / test split

| Region | Train | Validation | Test | Unseen hospital | Abnormal share (test) |
|---|---:|---:|---:|---:|---:|
| Arm (MURA, BoneFract, Kaggle) | 11,722 | 1,688 | 1,673 | – | 40% |
| Leg (BoneFract, FracAtlas) | 14,655 | 1,949 | 1,952 | – | 38% |
| Shoulder (MURA, Kaggle) | 7,352 | 1,190 | 607 | 98 (FracAtlas) | 51% (unseen: 10%) |
| Unknown region (HBFMID) | 1,536 | – | – | – | – |
| **Total (44,422)** | **35,265** | **4,827** | **4,232** | **98** | 41% |

The detector uses the X-rays that have fracture boxes plus normal X-rays: 3,952 for training (1,406 of them normal), 365 for
validation and 345 for testing (74 fracture X-rays with 90 fractures, 13 of them with two or more, and 271 normal leg X-rays).
`results/manifest.csv` lists the split of every image.

### How we verified the split and the results

- **Patient-level split.** Images were grouped by patient or study and split with `StratifiedGroupKFold` (about 80/10/10),
  keeping each dataset's official split where it had one, so no patient appears in two splits.
- **Leak check.** After splitting, a final check moved 64 copies and 678 images of patients that still sat in two splits.
- **Unseen-hospital test.** All 98 FracAtlas shoulder X-rays were kept out of training to test a hospital the models never saw.
  HBFMID (body part unknown, some MRI) was used for training only.
- **Cut-offs on validation only.** Every cut-off (classifier 0.615, detector 0.05, zoomed tiles 0.5, U-Net hot spot 0.3) was
  chosen on validation data, allowing at most 10% of normal validation X-rays to be flagged, and then applied once to the test set.
- **Re-run check.** We re-ran the final models on CPU on the 35 FracAtlas leg test X-rays with fractures: 35 of 45 fractures
  found (0.778), the same as the Colab result for legs (`results/cpu_rerun_fracatlas_test.csv`).
- **Functional tests.** `tests/test_api.py` checks the running app with valid, empty and invalid inputs
  (`results/functional_tests.txt`).

## Heatmaps: how we use them

- **LayerCAM heatmap (classifier).** We combine LayerCAM maps from four stages of the EfficientNet (1/4, 1/8, 1/16 and 1/32 of
  the input size) and gate them with the deepest, most fracture-specific map, giving a 128×128 heatmap for a 512 px input.
  It shows where the classifier looked. Because one fracture is enough for the classifier's decision, it usually lights up
  only one place. In the *guided* second look, its hottest areas (together with detector boxes too weak to report) choose
  where to zoom in.
- **U-Net heatmap (fracture map).** The U-Net is trained to mark every fracture pixel (loss: pixel-wise cross-entropy with
  fracture pixels weighted ×10, plus Dice), so it gives **one hot spot per fracture**, including a second or third one.
  The map is averaged with a mirrored copy and mapped back to the original image size. Each connected area above 0.15 is a
  hot spot: if no box covers it, the detector re-checks a zoomed crop around it, and a hot spot above 0.3 is kept as a box
  itself. This is the *U-Net search*. The app shows the U-Net heatmap with a white box around each hot spot. Validation Dice: 0.423.

## Results (test set, cut-offs chosen on validation data)

| Model / search | Result |
|---|---|
| Region router | accuracy 0.980 on 4,232 X-rays |
| Abnormality classifier | AUC 0.933, sensitivity 0.809, specificity 0.916 (legs 0.952, arms 0.928, shoulders 0.870 AUC) |
| Fracture detector | mAP50 0.270, mAP50-95 0.082, precision 0.500, recall 0.233 |
| Detector alone | 66.7% of fractures found, 3.3% of normal X-rays flagged |
| **Full search (detector + pyramid + U-Net search)** | **77.8% of fractures found**, all found in 61.5% of X-rays with 2+ fractures, 13.7% of normal X-rays flagged |
| Unseen hospital (98 shoulder X-rays) | router 0.010 (calls them "arm"), classifier AUC 0.636, full search found 6 of 10 fractures |

### What the second look added, and what it did not

| Search (test set: 74 fracture X-rays, 90 fractures, 271 normal) | Fractures found | All found in 2+ fracture X-rays (13) | Wrong boxes per X-ray | Normal X-rays flagged | Detector runs |
|---|---:|---:|---:|---:|---:|
| Detector only | 0.667 | 0.538 | 0.194 | 0.033 | 1 |
| Detector + pyramid | 0.667 | 0.538 | 0.235 | 0.077 | 14 |
| U-Net only | 0.522 | 0.000 | 0.107 | 0.044 | 0 |
| **Detector + pyramid + U-Net search** | **0.778** | **0.615** | 0.359 | 0.137 | 14.1 |

**The pyramid tiles added nothing.** Re-running the detector on 2×2 and 3×3 zoomed tiles found no extra fractures on the test
set (0.667 before and after), yet it more than doubled the normal X-rays flagged (3.3% to 7.7%) and needs 14 detector runs
per X-ray instead of one. Likely reasons: the detector was trained on whole X-rays, so zoomed tiles look unlike its training
images, and the tile cut-off of 0.5, chosen on validation to keep false alarms down, leaves few tile boxes. **The U-Net search
made the difference**: it raised the share of fractures found from 0.667 to 0.778 (arm 0.607 to 0.786, leg 0.733 to 0.778,
shoulder 0.588 to 0.765) and found more fractures than the detector alone in 9 test X-rays.

**How we plan to improve it**

1. Add a **"detector + U-Net search" mode without the pyramid**: it should keep the gain with about 14 times fewer detector
   runs (on a CPU about 2.4–3.8 s per X-ray instead of about 10 s, measured with the pyramid switched off) and fewer false alarms.
2. **Train the detector on zoomed crops** as well as whole X-rays, so the second look sees images like its training data; try
   a larger detector (YOLO11m), a fourth, finer 4-pixel grid for hairline cracks (`DET_GRIDS=4`) and longer training.
3. **Cut false alarms** (13.7% of normal X-rays now) by asking two models to agree, for example a detector box that also lies
   on a U-Net hot spot, and by choosing cut-offs per body region.
4. **Test more fairly**: add normal arm and shoulder X-rays to the detector test (today's normals are all legs) and collect more
   X-rays with several fractures (only 13 in the test set).
5. **Generalise to new hospitals**: add Indian X-rays, retrain the router so it stops calling unfamiliar shoulder views
   "arm", and add a check that rejects uploads that are not X-rays.

## Web workstation (GitHub Pages or Vercel)

`docs/` holds a static web front end with no build step. It sends each X-ray to the Hugging Face Space and draws the
answer itself: boxes with a confidence filter, the U-Net heatmap, zoomed crops, the doctors' boxes on seven held-out
FracAtlas sample X-rays, the classifier score against its review threshold, and a pipeline trace with the time of each
model. Training curves and the full 44,422-row split are on the other two tabs.

- **GitHub Pages (live):** https://chargingtrex.github.io/deep-learining-project-secondlook-/ (Settings > Pages >
  *Deploy from a branch* > `main`, folder `/docs`). In a fork, choose the same setting.
- **Vercel:** *Add New > Project*, import this repository and deploy; `vercel.json` already points Vercel at `docs/`
  with no build step.
- **On your computer:** `python app/app.py`, then `cd docs && python -m http.server 8000` and open
  http://localhost:8000/?server=http://127.0.0.1:7860

The page uses the app's JSON API, which the Gradio app serves next to its own page:

```python
import base64, json
from gradio_client import Client
client = Client("https://chargingtrex-secondlook.hf.space/")          # or http://127.0.0.1:7860/
image = "data:image/png;base64," + base64.b64encode(open("samples/fracatlas_IMG0002591_fracture.png", "rb").read()).decode()
result = client.predict(image, json.dumps({"look": "pyramid"}), api_name="/analyse_json")
print(result["region"], result["classifier"], [round(b["conf"], 2) for b in result["boxes"]])
```

It returns the body region, the classifier score and threshold, every box down to the detector cut-off (0.05) with
where it came from, the zoomed crops, the U-Net hot spots and heatmap, and the time of each stage. Optional settings:
`look`, `det_conf`, `tile_conf`, `unet_conf` and `spot_unet` (defaults from `models/thresholds.json`).

## Run the web app on your computer

```bash
git clone https://github.com/ChargingTrex/deep-learining-project-secondlook-
cd deep-learining-project-secondlook-
pip install -r requirements.txt
python app/app.py              # then open http://127.0.0.1:7860
python app/app.py --share      # also prints a public gradio.live link (valid 72 hours)
```

No GPU is needed: the full analysis takes about 10 seconds per X-ray on a 2-core CPU. Try it with the X-rays in `samples/`.

Call it from Python while it runs:

```python
from gradio_client import Client, handle_file
client = Client("http://127.0.0.1:7860/")
boxes_image, heatmap_image, summary = client.predict(
    handle_file("samples/fracatlas_IMG0002591_fracture.png"), "pyramid", 0.2, api_name="/demo_fn")   # 0.2 = confidence filter
print(summary)
```

Functional tests: start the app, then run `python tests/test_api.py`.

## Train it again

Open `notebooks/SecondLook_Final.ipynb` in Google Colab, choose **Runtime > Change runtime type > T4 GPU**, and run all cells.
The notebook downloads the datasets itself (MURA needs Stanford's research-use registration or the Kaggle copy named in section 2).
Training needs about 6 GPU hours, more than one free Colab day: the notebook saves `SecondLook_models.zip` every 20 minutes,
and uploading the newest zip in a new session carries on where it stopped.

## Datasets and licences

| Dataset | Licence |
|---|---|
| [MURA v1.1](https://stanfordmlgroup.github.io/competitions/mura/) (Rajpurkar et al., 2017) | Stanford research-use agreement (non-commercial) |
| [FracAtlas](https://doi.org/10.1038/s41597-023-02432-4) (Abedeen et al., 2023) | CC BY 4.0 |
| [Bone Fracture Detection, Kaggle](https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project) (Roboflow export) | as listed on its Kaggle page |
| [BoneFract](https://doi.org/10.17632/4cr7f2359x.1) (Noor and Ali, 2026) | CC BY 4.0 |
| [HBFMID](https://doi.org/10.17632/xwfs6xbk47.1) (Parvin, 2024) | CC BY 4.0 |
| [Human Bone Fractures](https://doi.org/10.17632/r7jpwjd34n.1) (Sinha and Swain, 2026) | CC BY 4.0 |

The two images in `samples/` and the seven in `docs/samples/` come from FracAtlas (CC BY 4.0). The fonts in
`docs/assets/fonts/` (Inter, Libre Baskerville) are under the SIL Open Font License. Because MURA is research-only, the trained models are for
research and teaching use.

## Licence

- **Code** (`app/`, `notebooks/`, `tests/`, `tools/`, `huggingface_space/`, `docs/` except its data and sample X-rays): [GNU AGPL-3.0](LICENSE), the licence of the Ultralytics YOLO
  library the detector is built on.
- **Trained models, report, presentation, figures and results** (`models/`, `report/`, `presentation/`, `figures/`, `results/`):
  [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) (non-commercial), see [LICENSE-MODELS.md](LICENSE-MODELS.md).
