# SecondLook web workstation

A static web front end (no build step) that sends an X-ray to the SecondLook models and draws the result: boxes,
U-Net heatmap, zoomed crops, the doctors' boxes for the sample X-rays, the classifier score and a pipeline trace with
timings. Based on the OrthoVision workstation design.

- `index.html`, `assets/` : the page (fonts bundled, no external requests except to the model server)
- `data/` : sample results, detector training log and the 44,422-row split, built by `tools/build_web_data.py`
- `samples/` : seven FracAtlas X-rays held out of training (CC BY 4.0)

The models run on the Hugging Face Space (https://chargingtrex-secondlook.hf.space) through its JSON API
`/analyse_json` (see `app/app.py`). Use `?server=http://127.0.0.1:7860` to point the page at your own
`python app/app.py` when the page itself is served from your computer (`python -m http.server` in this folder).

Research prototype. Not a medical device. Not for diagnosis.
