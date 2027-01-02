# CubicalRipser website

[Interactive demo](https://shizuo-kaji.github.io/CubicalRipser/) ·
[Online manual](https://shizuo-kaji.github.io/CubicalRipser/manual.html)

The [project README](../README.md) supplies the NumPy and PyTorch examples
and the BibTeX entry. The site also renders the [manual](../docs/README.md)
and [reproduction guide](../demo/benchmarks/README.md). Edit them at the source.
The homepage, chapter layout, search and interactive figures live here.

## Local preview

From the repository root, use a separate Python environment.

```bash
python -m pip install -r pages/requirements.txt
python pages/build.py
python -m http.server 8000 --bind 127.0.0.1 --directory dist/pages
```

Visit [the preview](http://127.0.0.1:8000/) or open `dist/pages/index.html`
directly. Search and all three interactive figures work offline. The build checks
local links, heading anchors and both layouts of each README figure.
Only `dist/pages/` belongs in a Pages deployment. Use a clean output
directory to avoid including files from an earlier build.

## Reproduce the figures

Run `python pages/figure.py` to regenerate the wide and narrow SVGs in
`docs/images/` with the Python standard library. Then rebuild the site.

- The pipeline uses the 9 × 9 image in [pipeline.py](pipeline.py). Its three
  sublevel sets contain all pixels of value at most 18, 39 and 75. The
  diagram shows the 11 H₁ intervals of the T-construction.
- The first Python block in the root README generates the separate 11 × 11
  Quickstart image used by [figure.py](figure.py) and the interactive page.
  Confirm the T-construction gives one H₁ interval `[2, 9)` with pixels
  `(5, 9)` and `(5, 5)`. The slider shows all pixels of value at most
  *t*. The point belongs to the shaded region exactly when birth ≤ *t* < death.
- [bonsai.json](bonsai.json) contains the distinct H₁ birth/death pairs
  and their multiplicities. The CT scan comes from volvis.org and
  S. Roettger, University of Stuttgart, via [Open SciVis Datasets](../docs/python-api.md#downloaded-volumes).
  Filtering uses the same minimum lifetime for V and T. Each count includes
  repeated pairs. The [benchmarks](../docs/benchmarks.md#development-comparison)
  cover all three degrees.

### Segmentation example

With NumPy and CubicalRipser installed, run `python -I -X utf8 demo/dice.py`.
The build embeds [this script](../demo/dice.py) in the
[Dice demo](https://shizuo-kaji.github.io/CubicalRipser/#dice).
At *t* = 0.50 the three scores should be 0.9796. The edge error creates no
hole. The two center errors give H₁ intervals [0.05, 0.51) and [0.05, 0.95).
At *t* = 0.51 only the last hole is open. The slider in
[dice.js](dice.js) uses integer hundredths to match the interval endpoints.
The second Python example in the project README checks the gradient of
a smaller ring. The derivative of the count loss with respect to the
center probability is −1.5.

### Pipeline example

To check the overview against the installed package, run this from the
repository root with `cripser` and PyTorch installed. The heatmap uses birth
and lifetime. Summing each column gives one feature per birth bin. A small
network illustrates how gradients from a differentiable loss reach the
original pixels.

```bash
python -I -X utf8 - <<'PY'
from runpy import run_path

import numpy as np
import torch
import cripser

sample = run_path("pages/pipeline.py")
x = torch.tensor(sample["IMAGE"], dtype=torch.float64, requires_grad=True)
ph = cripser.compute_ph_torch(x, filtration="T", maxdim=1)
loops = ph[ph[:, 0] == 1, 1:3]
assert sorted(map(tuple, loops.tolist())) == sorted(sample["PAIRS"])
image = cripser.persistence_image(
    ph, homology_dims=(1,), n_birth_bins=12, n_life_bins=12,
    birth_range=(0, 88), life_range=(0, 55), sigma=5, dtype=torch.float64,
)[0]
np.testing.assert_allclose(image.detach().numpy(), sample["persistence_image"]())
features = image.sum(dim=0)
torch.manual_seed(22)
model = torch.nn.Sequential(
    torch.nn.Linear(12, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2)
).double()
loss = model(features / 200).square().sum()
loss.backward()
print(features.shape, x.grad.shape)
PY
```

### CT volume

To regenerate the CT data, install `cripser` and run the following from the
repository root. Isolated mode selects the installed package. The first fetch
downloads the original 256³ scan.

```bash
python -I -X utf8 - <<'PY'
import json
from pathlib import Path

import numpy as np
import cripser
from cripser import datasets

volume = datasets.fetch("bonsai")[::2, ::2, ::2]
data = {}
for construction, total in [("V", 25117), ("T", 21220)]:
    ph = cripser.compute_ph(volume, filtration=construction, maxdim=2)
    pairs = ph[ph[:, 0] == 1, 1:3]
    assert len(pairs) == total and np.array_equal(pairs, pairs.astype(int))
    unique, counts = np.unique(pairs.astype(int), axis=0, return_counts=True)
    data[construction] = np.column_stack((unique, counts)).tolist()
Path("pages/bonsai.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
PY
```

## Publish

The publishing source in **Settings → Pages** is **GitHub Actions**.
To publish an update, open [Build and publish GitHub Pages](https://github.com/shizuo-kaji/CubicalRipser/actions/workflows/pages.yml)
and choose **Run workflow** on `main`. The [workflow](../.github/workflows/pages.yml)
deploys only on a manual run from that branch. Pull requests affecting
the site run the build checks. The Pages workflow has no PyPI publishing step.

After deployment, visit the public URL and move the threshold slider,
try 0.51 in the Dice example and switch the Bonsai diagram between V and T.
At a minimum lifetime of 105 only V has a loop. Search for `compute_ph`
and `offline checks` to verify the manual and the reproduction guide.

See GitHub's instructions for [choosing a publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
and [deploying with Actions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
