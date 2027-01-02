# CubicalRipser

Compute persistent homology on 1D–4D grids. Find when components, loops
and voids appear and disappear, and locate the pixels or voxels responsible.
Use the same intervals to build feature vectors or differentiate a loss in
PyTorch. The C++ core runs on the CPU.

**[Interactive demo](https://shizuo-kaji.github.io/CubicalRipser/)** ·
[Read the manual](https://shizuo-kaji.github.io/CubicalRipser/manual.html) ·
[Try in Google Colab](https://colab.research.google.com/github/shizuo-kaji/CubicalRipser/blob/main/demo/cubicalripser.ipynb) ·
[Benchmarks](docs/benchmarks.md) ·
[Release notes](docs/release-notes.md)

<picture>
  <source media="(max-width: 740px)" srcset="docs/images/pipeline-mobile.svg">
  <img src="docs/images/pipeline.svg" alt="1D time series, 2D images, 3D volumes or 4D time-varying volumes pass through a cubical filtration. Persistent homology produces a persistence diagram. Vectorization yields features for statistics or machine learning. PyTorch backpropagates loss gradients to the input.">
</picture>

In the [worked example](pages/README.md#pipeline-example), each point in the
H₁ diagram represents a loop. Summing each column of the
[persistence image](docs/analysis.md#persistence-images) gives 12 features.
The orange arrow traces [PyTorch gradients](docs/torch.md#how-gradients-work)
from the loss back to the input pixels that create and fill the loops.

## Quickstart

Install the [PyPI release](https://pypi.org/project/cripser/) with Python 3.9
or later. NumPy is the only required runtime dependency.

```bash
python -m pip install cripser
```

[Version 0.2.0](docs/release-notes.md#v020) adds NumPy array views for
representative cycles. To reproduce the benchmarks, [build from source](docs/installation.md#build-from-source)
using the matching tag.

Find the two pixels that create and fill a single loop in an 11 × 11 image.

```python
import numpy as np
import cripser

i, j = np.ogrid[-5:6, -5:6]
r = np.hypot(i, j)
inside = np.maximum(1, 9 - np.ceil(2 * r))
image = np.where(r < 5, inside, 10)
image[5, 9] = 2  # Close the gap at t = 2

ph = cripser.compute_ph(image, filtration="T", maxdim=1)
loop = ph[ph[:, 0] == 1][0]
print(loop[:3])       # [1. 2. 9.]  dimension, birth, death
print(loop[3:5])      # [5. 9.]     creator pixel
print(loop[6:8])      # [5. 5.]     destroyer pixel
```

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/loop-mobile.svg">
  <img src="docs/images/loop.svg" alt="At threshold 2, pixel (5, 9) closes a ring. At 9, pixel (5, 5) fills it. This gives the point (2, 9) in the H1 persistence diagram.">
</picture>

**One loop, two pixels.** As the threshold *t* rises, each pixel enters at
its value. The orange pixels close the ring at 2 and fill its center at 9.
CubicalRipser returns the interval `[2, 9)` and both pixel locations.

Here `"T"` treats pixels as squares. The default `"V"` treats them as
vertices. Coordinates follow NumPy axis order, starting at zero.
The table also contains a connected component with `death=np.inf`.
See the [Python API](docs/python-api.md) and [output semantics](docs/concepts.md).

[`cripser.plot_features(image, ph)`](docs/analysis.md#features-on-the-image) marks the
longest intervals on the image, and [`compute_ph_batch`](docs/python-api.md#several-arrays)
computes several arrays at once.
[Move the threshold](https://shizuo-kaji.github.io/CubicalRipser/) to see the loop appear and disappear,
or [explore the loops in a 3D CT scan](https://shizuo-kaji.github.io/CubicalRipser/#bonsai).

For segmentation, [compare three predictions with the same Dice score](https://shizuo-kaji.github.io/CubicalRipser/#dice).
Two give identical binary masks at 0.50, yet their holes persist for
different ranges of thresholds. [Run the example in Python](demo/dice.py).

Already using `computePH` or `computePH_T`?
[Switch to `compute_ph` while preserving the output table](docs/python-api.md#migrating-from-computeph-to-compute_ph).

### PyTorch

Which pixel should change to fill a hole? In this prediction the eight
outer pixels have probability 1 and the center has probability 0.25.
The target is a solid square. Install `torch` to try the example.

```python
import torch
from cripser.torch import TopologicalLoss, betti_numbers

mask = torch.ones(1, 1, 3, 3)
counts = betti_numbers(mask, spatial_dims=2, filtration="T")
p = mask.clone()
p[0, 0, 1, 1] = 0.25
p.requires_grad_()
topo = TopologicalLoss(spatial_dims=2, filtration="T")
loss = topo(p, target_betti=counts)
loss.backward()
print(loss.item(), p.grad[0, 0, 1, 1].item())  # 0.5625 -1.5
```

The negative gradient at the center tells gradient descent to raise its
probability. Use the [count loss](docs/torch.md#topological-loss-for-segmentation)
alongside a pixelwise loss. Reuse the counts while the target topology
stays fixed. At ties, the same intervals can give
[different gradients](docs/torch.md#how-gradients-work).

### Command line

[Build both programs](docs/installation.md#build-the-command-line-programs)
with CMake and a C++17 compiler. To try the two constructions without Python,
save a tiny image with two diagonally touching minima and run both programs
from the repository root.

```bash
printf '0,1\n1,0\n' > diagonal.csv
./build/cubicalripser --maxdim 0 --location none --output v.csv diagonal.csv
./build/tcubicalripser --maxdim 0 --location none --output t.csv diagonal.csv
```

In V, two components appear at 0 and merge at 1. In T, the two squares
already share a corner at 0. Only `v.csv` contains the interval `0,0,1`.

### C API

The [C API](docs/c-api.md) takes contiguous float32 and float64 arrays. Build the shared
library and both programs, without Python, from a source checkout.

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=OFF -DBUILD_C_API=ON
cmake --build build-native --config Release --parallel
```

## Performance and reproducibility

On the full 256³ Bonsai CT volume, CubicalRipser and both GUDHI interfaces
agreed on all **92,828 intervals in V** and **109,008 in T**, including
repetitions and infinite deaths. The [benchmarks](docs/benchmarks.md#performance-comparison)
compare time and peak memory, show where specialized algorithms are faster
and measure the cost of a training step with precomputed targets.

[Regenerate the figures and tables](demo/benchmarks/README.md#using-the-recorded-measurements)
from the individual measurements or run the [offline checks](demo/benchmarks/README.md#offline-checks)
for intervals, losses and gradients. The larger experiments use synthetic
arrays, the [Bonsai CT volume](docs/python-api.md#downloaded-volumes) and
public [spleen CT data](demo/benchmarks/README.md#learning-experiments).
The repository contains no patient images or model weights.

## Applications

- The [topological-losses package](https://github.com/nick-byrne/topological-losses)
  uses CubicalRipser to locate endpoints in 2D and 3D predictions.
- [DRUID](https://github.com/RhysAlfShaw/DRUID) finds sources and nested
  components in optical and radio images.
- [TopoSemiSeg](https://github.com/Melon-Xu/TopoSemiSeg) uses topological
  features in semi-supervised segmentation of histopathology images.
- [MedTDA](https://medtda.readthedocs.io/en/latest/installation.html)
  lists CubicalRipser as a dependency for medical image analysis.

For R, the independently maintained [ripserr](https://cran.r-project.org/package=ripserr)
package provides `cubical()`. Its bundled C++ version and output columns can
differ from the Python package.

## Documentation

CubicalRipser adapts [Ripser](http://ripser.org) by Ulrich Bauer to cubical
complexes. It provides C++ command-line programs and a Python package, with
V- and T-constructions, coefficients in F₂ or F_p, creator/destroyer locations,
periodic boundaries, optional representative cycles, zigzag persistence of
time-varying binary masks, plots, vectorizations, and losses for PyTorch.

| Task | Guide |
| --- | --- |
| Install Python or build from source | [Installation](docs/installation.md) |
| Compute PH in Python or from the terminal | [Python API](docs/python-api.md) · [CLI](docs/cli.md) |
| Call the shared library from C or another language | [C API](docs/c-api.md) |
| Load images, volumes, and slice stacks | [Input and output](docs/io.md) |
| Understand V/T constructions and coordinates | [Constructions and output semantics](docs/concepts.md) |
| Extract and visualize cycles | [Representative cycles](docs/cycles.md) |
| Track features through videos and time-lapse masks | [Zigzag persistence](docs/zigzag.md) |
| Plot diagrams or create feature arrays | [Plotting and vectorization](docs/analysis.md) |
| Use topology in differentiable workflows | [PyTorch and distances](docs/torch.md) |
| Check time and memory | [Benchmarks](docs/benchmarks.md) |
| Compare other implementations | [Related software](docs/related-software.md) |
| Build, test, and contribute | [Contributing](CONTRIBUTING.md) |

More tutorials and application examples are listed in the
[manual](docs/README.md#tutorials-and-applications).

## Citation

CubicalRipser was developed by Takeki Sudo, Kazushi Ahara (Meiji University),
and Shizuo Kaji (Kyoto University).

If you use this software in research, please cite the [original preprint](https://arxiv.org/abs/2005.12692)
and report the installed version or Git commit. See [CITATION.cff](CITATION.cff).

```bibtex
@misc{2005.12692,
  author = {Shizuo Kaji and Takeki Sudo and Kazushi Ahara},
  title = {{Cubical Ripser}: Software for computing persistent homology of image and volume data},
  year = {2020},
  eprint = {2005.12692},
  archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2005.12692}
}
```

## License

Distributed under the GNU Lesser General Public License v3.0 or later.
See [LICENSE](LICENSE) for the LGPL terms and [COPYING](COPYING) for the GPL terms they incorporate.
The Python extension uses [nanobind](LICENSES/nanobind.txt), and the
command-line programs use [npy.hpp](LICENSES/npy.txt).
