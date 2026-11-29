"""Hugging Face Space entry point for SecondLook.
Downloads the web app and the trained models from the project's GitHub repository, then starts the app."""
import os
os.environ.setdefault('SECONDLOOK_DEVICE', 'cpu')   # the app runs on the CPU (about 10 s per X-ray)

import spaces   # this Space runs on ZeroGPU hardware, which needs at least one @spaces.GPU function


@spaces.GPU
def gpu_available():
    """Not used by the app; ZeroGPU only starts a Space that declares a GPU function."""
    import torch
    return torch.cuda.is_available()


import runpy, urllib.request
from pathlib import Path

COMMIT = '7b66c963d5e20e77e12fe6d2492e745f7b13e084'   # the GitHub version this Space runs
RAW = f'https://raw.githubusercontent.com/ChargingTrex/deep-learining-project-secondlook-/{COMMIT}/'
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
runpy.run_path(str(HOME / 'app/app.py'), run_name='__main__')
