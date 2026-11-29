---
title: SecondLook
emoji: 🦴
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: agpl-3.0
short_description: AI second reader that marks limb fractures in X-rays
---

# SecondLook: limb fracture detection in X-rays

Upload an X-ray of an arm, leg or shoulder. SecondLook marks each possible fracture with a box, shows a fracture heatmap
with one hot spot per fracture, and gives a short verdict. It is built to catch the fractures that are easy to miss:
hairline cracks, and a second or third fracture in the same X-ray.

Four networks work together: an EfficientNet-B0 region router, an EfficientNet-B0 abnormality classifier with LayerCAM
heatmaps, a YOLO11s fracture detector and a ResNet34 U-Net. A "second look" re-checks zoomed tiles and every U-Net hot spot.
On the test set the full search found 77.8% of individual fractures (detector alone: 66.7%) and flagged 13.7% of normal X-rays.

Deep Learning (CDS301) project, Sai University, by Arun Balaji S and Jeffrey Harris (faculty: Dr Krishna Kant Singh).
Code, notebook, models and report: https://github.com/ChargingTrex/deep-learining-project-secondlook-
Web workstation (same models, with doctors' boxes on sample X-rays and a pipeline trace): https://chargingtrex.github.io/deep-learining-project-secondlook-/
Licence: code AGPL-3.0; trained models CC BY-NC 3.0 (non-commercial).

The Space takes about 2 seconds per X-ray. **Research prototype. Not a medical device. Not for diagnosis.**
Do not upload X-rays that show a patient's name or other identifying details.
