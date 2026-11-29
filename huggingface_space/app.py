"""Hugging Face Space entry point for SecondLook.
Downloads the web app and the trained models from the project's GitHub repository, then starts the app."""
import os, runpy, urllib.request
from pathlib import Path

RAW = 'https://raw.githubusercontent.com/ChargingTrex/deep-learining-project-secondlook-/main/'
FILES = ['app/app.py', 'models/router.pt', 'models/classifier.pt', 'models/detector.pt', 'models/unet.pt',
         'models/thresholds.json']
HOME = Path(__file__).resolve().parent / 'secondlook'
for name in FILES:
    dst = HOME / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        print('downloading', name)
        urllib.request.urlretrieve(RAW + name, dst)
os.environ['SECONDLOOK_HOME'] = str(HOME)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')   # run on CPU (ZeroGPU hardware gives no GPU without @spaces.GPU)
runpy.run_path(str(HOME / 'app/app.py'), run_name='__main__')
