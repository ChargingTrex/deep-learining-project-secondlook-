# SecondLook: AI Detection of Limb Fractures in Road-Crash X-rays

SecondLook is a deep learning second reader for arm, leg and shoulder X-rays. It marks every possible fracture with a box,
including hairline cracks and a second or third fracture in the same X-ray, shows a fracture heatmap, and gives a
plain-language verdict.

**Deep Learning (CDS301) project** · School of Computing and Data Science, Sai University · Semester V, 2026–27  
**Team:** Arun Balaji S (240200057), Jeffrey Harris (240200068) · **Faculty:** Dr Krishna Kant Singh

**Live demo:** https://huggingface.co/spaces/ChargingTREX/SecondLook · **Report:** [report/SecondLook_Project_Report.pdf](report/SecondLook_Project_Report.pdf) · **Final notebook:** [notebooks/SecondLook_Final.ipynb](notebooks/SecondLook_Final.ipynb)

> Research prototype. Not a medical device. Not for diagnosis.

![SecondLook web app](figures/ui_result.png)

## What is in this repository

| Path | Contents |
|---|---|
| `notebooks/SecondLook_Final.ipynb` | **Final notebook**: all 17 steps, from downloading the data to the web demo, with the outputs of our final Colab run (T4 GPU), plus a results summary (section 18) |
| `report/SecondLook_Project_Report.docx` / `.pdf` | Project report (course template) |
| `app/app.py` | Web app (Gradio), built from notebook sections 1, 2, 6, 6b, 14 and 15 |
| `models/` | Trained models: `router.pt`, `classifier.pt` (EfficientNet-B0), `detector.pt` (YOLO11s), `unet.pt` (U-Net, ResNet34 encoder), `thresholds.json` (cut-offs chosen on validation data) |
| `results/` | `manifest.csv` (split of all 44,422 images), detector training curves and metrics, CPU re-run on FracAtlas test X-rays, functional test results, timings |
| `figures/` | Pipeline and architecture diagrams, training curves, example predictions, app screenshot |
| `tests/test_api.py` | Functional tests against the running app |
| `samples/` | Two FracAtlas test X-rays to try the app (CC BY 4.0) |
| `huggingface_space/` | Files of the [Hugging Face Space](https://huggingface.co/spaces/ChargingTREX/SecondLook) (it downloads `app/app.py` and `models/` from this repository at start-up) |

## How it works

![Pipeline](figures/pipeline.png)

1. **Region router** (EfficientNet-B0): arm, leg or shoulder.
2. **Abnormality classifier** (EfficientNet-B0) with a multi-layer LayerCAM heatmap.
3. **Fracture detector** (YOLO11s, 1024 px): a box per fracture.
4. **U-Net** (ResNet34 encoder): a fracture score for every pixel, so each fracture gets its own hot spot.
5. **Second look**: the detector re-checks 2×2 and 3×3 zoomed tiles and a zoomed crop around every U-Net hot spot without a box;
   the boxes are merged.

Data: six public datasets (MURA, FracAtlas, a Kaggle fracture-box set, BoneFract, HBFMID, Human Bone Fractures). A duplicate check
found 6,883 copy pairs between and within the datasets; after removing repeats, 44,422 X-rays were split by patient into
train / validation / test, and 98 FracAtlas shoulder X-rays were held out as an unseen-hospital test.

## Results (test set, cut-offs chosen on validation data)

| Model / search | Result |
|---|---|
| Region router | accuracy 0.980 on 4,232 X-rays |
| Abnormality classifier | AUC 0.933, sensitivity 0.809, specificity 0.916 |
| Fracture detector | mAP50 0.270, mAP50-95 0.082 |
| Detector alone | 66.7% of fractures found, 3.3% of normal X-rays flagged |
| **Full search (detector + pyramid + U-Net search)** | **77.8% of fractures found**, all found in 61.5% of X-rays with 2+ fractures, 13.7% of normal X-rays flagged |
| Unseen hospital (98 shoulder X-rays) | router 0.010 (calls them "arm"), classifier AUC 0.636, full search found 6 of 10 fractures |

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
    handle_file("samples/fracatlas_IMG0002591_fracture.png"), "pyramid", api_name="/demo_fn")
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

The two images in `samples/` come from FracAtlas (CC BY 4.0). Because MURA is research-only, the trained models are for
research and teaching use.

## Licence

- **Code** (`app/`, `notebooks/`, `tests/`, `huggingface_space/`): [GNU AGPL-3.0](LICENSE), the licence of the Ultralytics YOLO
  library the detector is built on.
- **Trained models, report, figures and results** (`models/`, `report/`, `figures/`, `results/`):
  [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) (non-commercial), see [LICENSE-MODELS.md](LICENSE-MODELS.md).
