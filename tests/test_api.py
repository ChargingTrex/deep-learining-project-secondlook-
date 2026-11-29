"""Functional tests for the running SecondLook app (start it first: python app/app.py).

    python tests/test_api.py [http://127.0.0.1:7860/]

Checks valid X-rays, an RGBA image, an empty submit and three invalid inputs, and prints pass/fail for each.
The two 'refuse' cases are known failures of the prototype: it has no check that the upload is an X-ray.
"""
import sys, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from gradio_client import Client, handle_file

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:7860/'
HERE = Path(__file__).resolve().parents[1]
FRACTURE = HERE / 'samples/fracatlas_IMG0002591_fracture.png'
NORMAL = HERE / 'samples/fracatlas_IMG0003037_normal.png'
tmp = Path(tempfile.mkdtemp())

g = np.array(Image.open(FRACTURE).convert('L'))
Image.fromarray(np.dstack([g, g, g, np.full_like(g, 255)]), 'RGBA').save(tmp / 'rgba.png')
Image.fromarray(g).resize((32, 32)).save(tmp / 'tiny.png')
pic = Image.new('RGB', (640, 480), (235, 200, 120)); d = ImageDraw.Draw(pic)
d.ellipse((60, 60, 300, 300), fill=(200, 40, 40)); d.rectangle((340, 120, 600, 400), fill=(40, 90, 200))
pic.save(tmp / 'not_xray.png')
(tmp / 'not_an_image.png').write_text('this is text, not an image')

client = Client(URL, verbose=False)
API = next(iter(client.view_api(return_format='dict', print_info=False)['named_endpoints']))

cases = [  # name, file, check on the Markdown summary (None = expect an error)
    ('valid fracture X-ray (4 doctor-marked fractures)', FRACTURE, lambda md: 'possible fractures' in md or 'Fracture likely' in md),
    ('valid normal X-ray', NORMAL, lambda md: 'No fracture found' in md),
    ('same fracture X-ray as RGBA PNG', tmp / 'rgba.png', lambda md: 'possible fractures' in md or 'Fracture likely' in md),
    ('submit with no image', None, lambda md: md.startswith('Upload an X-ray first')),
    ('text file named .png', tmp / 'not_an_image.png', None),
    ('picture that is not an X-ray (should be refused)', tmp / 'not_xray.png', lambda md: 'not an X-ray' in md),
    ('32 x 32 image (should be refused)', tmp / 'tiny.png', lambda md: 'too small' in md),
]
for name, path, check in cases:
    t = time.time()
    try:
        out = client.predict(handle_file(str(path)) if path else None, 'pyramid', api_name=API)
        md = out[2] if isinstance(out[2], str) else str(out[2])
        ok = check is not None and check(md)
        first = md.splitlines()[0].lstrip('# ') if md else ''
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {first} ({time.time() - t:.1f} s)")
    except Exception as e:
        print(f"{'PASS' if check is None else 'FAIL'}  {name}: rejected ({type(e).__name__})")
