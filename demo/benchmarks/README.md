# Reproducing the persistence and learning experiments

[Benchmark results](../../docs/benchmarks.md#performance-comparison) ·
[Installation](../../docs/installation.md#build-from-source) ·
[PyTorch losses](../../docs/torch.md)

Check out the [0.2.0 sources](https://github.com/shizuo-kaji/CubicalRipser/tree/v0.2.0) and run the commands from
the repository root with a Release build. Record `git rev-parse HEAD`
alongside the results to identify the checkout.

```bash
python -m pip install -e .
python -m pip install gudhi scikit-learn torch POT scipy matplotlib
```

## Offline checks

After installing dependencies, neither command needs network access or the
Bonsai files. The first checks all four grid dimensions. The second checks
the differentiable losses, including cached targets and tied predictions.
The quick timings are for smoke testing only.

```bash
python -X utf8 -m demo.benchmarks.run_core_benchmarks --quick --out results/quick-core.json
python -X utf8 -m demo.benchmarks.run_ml_benchmarks --quick --out results/quick-ml.json
```

Both commands stop on a failed check. In the second file, look under
`verification` for the finite-difference checks and `tied_3x3_constant`.
On the constant map both losses are 0.25. The gradient can depend on
which pixel each implementation selects at a tie.

The JSON files include dependency versions, random seeds, a native source
digest and, in a checkout, the Git revision. The native digest includes
the source line endings. Use the same build for all experiments. Leave
`CRIPSER_NUM_THREADS`, `CRIPSER_CRITICAL` and `CRIPSER_4D_SPLIT` unset
for the default comparisons. Keep the CPU and GPU otherwise idle when
measuring times. Ratios depend on hardware, input structure and software versions.

## Intervals and memory

For the additional 3D V comparison, build
[Flash Cubical](https://github.com/T-prog123/FlashCubical/tree/eaff91f54a126eed48170cdf1d92fef20537bec9)
using the instructions at that revision. Check that `import flash_cubical` works.
Omit `--flash` to compare only the two GUDHI interfaces. If the sample files
are missing, the script obtains Bonsai using [the dataset loader](../../docs/python-api.md#downloaded-volumes).
Use `--sample-dir` to point to a directory containing both arrays.

```bash
python -X utf8 -m demo.benchmarks.run_core_benchmarks --flash --out results/core.json
python -X utf8 -m demo.benchmarks.run_core_benchmarks --flash --large --out results/large.json
```

The first command uses seeded binary64 noise and every second voxel of
Bonsai on each axis. All comparisons use open boundaries and the field
with two elements. They check the multiset of all positive-length and
essential intervals by degree. They also check the raw CubicalRipser output
including locations across worker settings and against the full reduction
where applicable. `0` selects automatic scheduling, `1` requests one worker
and `full` requests one worker with `critical=False`. In 2D the component
and hole sweeps may run concurrently even with one requested worker.

* The timing loop uses native outputs, warms each method once and rotates
  the order over five rounds in the same process. Imports, input generation,
  diagram normalization and verification are excluded.
* Each peak is the high-water mark of a fresh process after its first call.
  The interpreter, imports, input and output contribute to it. Sorting and
  reference computations follow the measurement.
* `--large` checks the full 256³ volume and measures peaks only. This
  comparison requires substantial memory, especially in GUDHI. Check
  [the measurements](../../docs/benchmarks.md) before running.

For the [options](../../docs/benchmarks.md#options), representative cycles,
Euler curves, zigzag and coefficient checks, run the extended comparison.
It repeats the base cases and also measures scaling across worker settings.

```bash
python -X utf8 -m demo.benchmarks.run_core_benchmarks --extras --out results/extras.json
```

The file records peak memory in `options_matrix`, cell counts in
`representatives`, interval counts in `zigzag` and unmatched intervals
in `coeff_diff_64_cubed`.

## Learning experiments

The reference layer in `run_ml_benchmarks.py` is a PyTorch wrapper in this
repository around GUDHI's top-cell pair indices. It implements the same
count loss as `TopologicalLoss`. A matching scalar loss can have different
input gradients at ties. See [the conventions](../../docs/torch.md).
The learning scripts select CUDA if available and otherwise run on CPU.

```bash
python -X utf8 -m demo.benchmarks.run_ml_benchmarks --section verify --out results/verify.json
python -X utf8 -m demo.benchmarks.run_ml_benchmarks --section step --out results/step.json
python -X utf8 -m demo.benchmarks.run_ml_benchmarks --section segmentation --out results/segmentation.json
```

* **Step** measures synchronized training updates on fixed inputs. Before
  each round, all methods receive the weights and buffers of the pixel-only
  model. Each method has its own Adam state. The state copy is excluded.
  Two warm-ups precede ten interleaved measurements per method. The pool
  handles whole map losses in CubicalRipser and the PH calls in the GUDHI
  wrapper. The latter scores maps sequentially. Compare cached counts with
  online processing and automatic per-batch worker allocation with one
  native worker per map.
* **Segmentation** compares separate fine-tuning trajectories starting
  from a common checkpoint per seed. Splits, batch orders, loss curves,
  gradient norms and the fraction with all Betti numbers correct are
  recorded. Each of five seeds generates a new training and test set.
  `--seeds 0` restricts this exploratory comparison to one seed.
* **Replay** uses the 41 labeled training cases of the
  [Medical Segmentation Decathlon](https://medicaldecathlon.com/),
  [Task09 Spleen archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar)
  (Memorial Sloan Kettering Cancer Center, CC BY-SA 4.0). Supply the
  original unmodified archive. The script verifies its SHA-256, reads it
  without extraction and partitions cases into 29 training, six validation
  and six internal test cases. It resizes whole images to 48³. Both losses
  run on the same predictions with cached counts, including device
  transfers and the input gradient. No patient images or weights are saved.
  Keep the downloaded archive outside the checkout or in `sample/`.

```bash
python -m pip install nibabel
python -X utf8 -m demo.benchmarks.run_spleen --archive sample/Task09_Spleen.tar --out results/spleen.json
```

## Comparison with an existing layer

Use a separate Python 3.12 environment with the same native extension
and the following dependencies. The upstream `torch-topological` layer
passes a tensor to GUDHI. This comparison uses the compatible GUDHI 3.11.0
interface. For both environments, use compatible interpreters and the same ABI3 build.

```bash
python -m pip install torch-topological==0.1.9 gudhi==3.11.0 giotto-ph==0.2.4
python -X utf8 -m demo.benchmarks.run_layer --out results/layer.json
```

This compares finite top-cell diagrams over the field with 11 elements
on a square and cube of distinct values. The script checks the appended
essential component before removing it in the upstream layer, then compares
the squared-lifetime sum and its gradient. Each timed call includes both
passes and interface conversions.

## Figures and tables

Return to the first environment. Use the complete runs with Flash Cubical
and all five training seeds. The script writes two vector PDFs and
`measurements.tex` containing the numerical table rows and inline estimates.

```bash
python -X utf8 -m demo.benchmarks.make_figures --core-json results/core.json --large-json results/large.json --ml-json results/step.json --spleen-json results/spleen.json --segmentation-json results/segmentation.json --layer-json results/layer.json --out-dir results/figures
```
