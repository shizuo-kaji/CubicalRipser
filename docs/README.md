# CubicalRipser manual

CubicalRipser computes persistent homology of scalar arrays in one to four
spatial dimensions, with coefficients in F₂ or F_p. This manual describes the Python
package, command-line programs, C interface, and tools shipped in this repository.

This manual follows `main` as CubicalRipser 0.2.0 is developed.
[Build from source](installation.md#build-from-source) to use the
[unreleased features](release-notes.md#unreleased). To look up an installed
release, open `docs/` at the [matching tag](https://github.com/shizuo-kaji/CubicalRipser/tags).

## Start here

1. [Install CubicalRipser](installation.md).
2. [Compute your first persistence diagram](python-api.md#first-computation).
3. [Interpret birth, death, and coordinates](concepts.md).
4. [Plot or turn the result into features](analysis.md).
5. [Differentiate a loss with respect to the input pixels](torch.md#topological-loss-for-segmentation).

The examples use synthetic arrays, built inline or with
[`cripser.datasets`](python-api.md#synthetic-arrays). Commands using `demo/` or
`build/` assume the repository root as the working directory; these
directories are not provided by a normal wheel installation.

## Workflow overview

![CubicalRipser workflows from scalar arrays to persistence tables, plots, features and PyTorch gradients.](images/overview.svg)

## Chapters

| Chapter | What you will find |
| --- | --- |
| [Installation](installation.md) | Python requirements, optional dependencies, source and CLI builds |
| [Python API](python-api.md) | Computation parameters, output tables, array layouts, threading, example data |
| [Command-line usage](cli.md) | V/T binaries, options, output files, `demo/cr.py` |
| [C API](c-api.md) | Building and calling the shared library, buffer layout, ownership, error handling |
| [Input and output](io.md) | NumPy, CSV, Perseus, DIPHA, images, slice stacks, preprocessing |
| [Constructions and output semantics](concepts.md) | V/T connectivity, sublevel filtrations, duality, periodic boundaries, creator/destroyer locations |
| [Representative cycles](cycles.md) | Cycle encoding, selection, plotting, computational cost |
| [Zigzag persistence](zigzag.md) | Time-varying masks, interval ends, relation to ordinary persistence |
| [Plotting and vectorization](analysis.md) | Persistence diagrams, features on the image, selection of intervals, GUDHI conversion, vectorizations |
| [PyTorch and diagram distances](torch.md) | Gradients, losses, Wasserstein distance, limitations |
| [Benchmarks](benchmarks.md) | CPU time and memory, training steps and comparisons with other implementations |
| [Reproducing the experiments](../demo/benchmarks/README.md) | Offline checks, dependencies, public datasets and commands to regenerate figures |
| [Related software](related-software.md) | Other cubical persistent homology implementations |
| [Release notes](release-notes.md) | Changes and compatibility history |

## Common tasks

- [Migrate from `computePH` or `computePH_T` to `compute_ph`](python-api.md#migrating-from-computeph-to-compute_ph).
- [Compare hole lifetimes in segmentations with the same Dice score](analysis.md#same-dice-different-hole-lifetimes).
- **Analyze dark or bright structures:** read [filtration direction](concepts.md#filtration-direction).
- **Choose pixel connectivity:** compare [V and T constructions](concepts.md#v-and-t-constructions).
- **Analyze data on a torus, such as periodic simulations:** use [periodic boundaries](concepts.md#periodic-boundaries).
- **Find a feature in the original image:** inspect [coordinates](concepts.md#creator-and-destroyer-cells), or obtain a [representative cycle](cycles.md).
- **Process many images:** use [`compute_ph_batch`](python-api.md#several-arrays).
- **Load a medical volume or a stack of slices:** see [image loading](io.md#images-and-slice-stacks).
- **Track features through a video or time-lapse masks:** use [zigzag persistence](zigzag.md).
- [Precompute target counts for segmentation](torch.md#a-target-for-each-image) or [choose a worker setting](torch.md#choosing-the-number-of-workers).
- [Check intervals and gradients offline](../demo/benchmarks/README.md#offline-checks) using small synthetic inputs.

## Tutorials and applications

- [Main notebook](../demo/cubicalripser.ipynb): short examples by theme, each of which runs on its own after the setup cell. Also available in [Google Colab](https://colab.research.google.com/github/shizuo-kaji/CubicalRipser/blob/main/demo/cubicalripser.ipynb).
- [Segmentation experiments](../demo/benchmarks/README.md#learning-experiments) include synthetic images, volumes and replay of predictions on held-out CT scans.
- [Hands-on TDA tutorial](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/TopologicalDataAnalysisWithPython.ipynb), including a time-series frequency-regression example.

[Project overview, citation, and license](../README.md) · [Contributing](../CONTRIBUTING.md)
