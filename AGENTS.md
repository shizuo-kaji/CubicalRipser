# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, etc.) working in this repository.
Read this before making any change, and re-check the **Non-negotiables** section before
touching anything under `src/`, `cripser/`, or `demo/compare/`.

## What this project is

CubicalRipser computes persistent homology of 1D/2D/3D/4D cubical complexes (time series,
images, volumes). The core is C++ (`src/`), exposed to Python via nanobind
(`src/cubicalripser_pybind.cpp` → `cripser/_cripser*.abi3.so`, both constructions),
plus a pure-Python layer (`cripser/*.py`) for I/O, vectorization, plotting, and a
differentiable PyTorch wrapper. Two CLI binaries (`cubicalripser`, `tcubicalripser`) are
built from the same C++ core via CMake. The construction is a run-time flag
(`Config::tconstruction`), set by the caller before a `DenseCubicalGrids` is constructed;
`tcubicalripser` is `src/cubicalripser.cpp` compiled with `CRIPSER_TCONSTRUCTION`.

This is numerical/algorithmic infrastructure, not application code: it is used inside
research pipelines and downstream libraries (see [PyTorch integration](docs/torch.md)),
often on large volumes (hundreds of MB+ arrays). **Correctness of the persistence
computation and its performance characteristics are the product.**

### Where the computation happens

`compute_persistence` (`src/persistence.cpp`), called by the CLI (`src/cubicalripser.cpp`)
and the binding, picks one path per input. The computation from critical cells and the
reduction of every cell give the same pairs, values, locations and order; the `top_dim`
shortcut gives the same pairs as the full computation, with locations that may differ under
ties.

| Input | Path | Files |
| --- | --- | --- |
| 1D and 2D (not periodic 1D) | Local pairing, then union-find sweeps, H₀ and H₁ on two threads, or both in tiles on `n_threads` workers where that is faster (`tiled_sweeps_pay`); scans and sorts on `n_threads` workers | `ph_2d.cpp` |
| 3D and 4D, default (`critical=True`) | From critical cells: parallel apparent-pair scan, union-find for H₀ and the top dimension, lock-free reduction of the dimensions between, over F₂ or F_p (`coeff`) | `critical_pairs.cpp`, `lazy_column.h` |
| `critical=False`, periodic 1D, past the 32-bit cell limits | Union-find for H₀, its edges listed and sorted on `n_threads` workers, then a cohomology reduction of every cell on one thread; the loop is one template over the field (`reduce_columns.h`), compiled for F₂ and for F_p (`coeff`) in separate files | `joint_pairs.cpp`, `compute_pairs.cpp`, `compute_pairs_modp.cpp`, `reduce_columns.h`, `coboundary_enumerator*.cpp` |
| `top_dim=True` on 2D–4D input, every axis longer than 1, no value at `-inf` or `-DBL_MAX` after the embedding's sign | Union-find on the dual grid (Alexander duality), for 3D/4D from its critical cells with four or more workers; otherwise the full computation, top dimension kept | `persistence.cpp` (`top_dimension`), `critical_pairs.cpp`, `joint_pairs.cpp` |
| `representatives=True` | After the pairs: cycles from the minimum spanning tree (H₁) and the dual spanning tree (top dimension), by a reduction only for H₂ in 4D; their pairs in between from `critical_pairs.cpp` with ties in the opposite order | `representatives.cpp` |

The input is copied once into the grid (`fillValues` in `dense_cubical_grids.h`, on
`n_threads` workers), which also rejects NaN. Worker threads come from
`parallel.h` (`worker_count`, `parallel_blocks`). Long loops call `check_interrupt`
(`interrupt.h`), so that Ctrl-C in Python stops them; add it to a new one, and give the
interrupt to its `parallel_blocks` too. The Euler characteristic curve of
an image (`euler_curve.cpp`, `cripser/curves.py`) needs neither the grid nor the pairs.
Zigzag persistence (`zigzag*.cpp`, `cripser/zigzag.py`) is separate;
its reduction (`zigzag_reduction.cpp`) is one template over F₂ and F_p (`coeff`), with
the arithmetic of `prime_field.h`, which `lazy_column.h` shares.

## Non-negotiables when modifying code

These apply to any change touching the C++ core (`src/`), the pybind/nanobind glue
(`src/cubicalripser_pybind.*`), or hot paths in `cripser/*.py`:

1. **Do not silently change numerical/algorithmic behavior.** Persistence pairs, birth/death
   values, creator/destroyer coordinates, and cycle representatives have a precise, documented
   meaning (see [output semantics](docs/concepts.md)). If a change
   alters any output for existing tests or sample data, that is a regression unless it is the
   explicit goal of the task — flag it explicitly, don't let it pass quietly.
2. **Never regress speed or memory usage.** This library exists because it is faster and
   leaner than the general-purpose alternatives it's benchmarked against
   (see [related software](docs/related-software.md)). Before proposing or landing a change to hot code:
   - Understand the current complexity/allocation pattern of the path you touch (see the
     table above: apparent pairs and the lock-free reduction in `critical_pairs.cpp`, local
     pairing and the radix/counting sorts in `ph_2d.cpp`, caching in `reduce_columns.h`,
     union-find in `union_find.h`, the grid copy in `dense_cubical_grids*`) before changing it.
   - Prefer changes that avoid new heap allocations, extra passes over the grid, or extra
     copies of the (potentially huge) input array in hot loops.
   - When a change plausibly affects performance, run a timing comparison
     (`python -m demo.compare gudhi`, see below) before/after on at least one non-trivial sample
     (e.g. `sample/bonsai128.npy` or `sample/bonsai256.npy`) and report the numbers. Don't
     assert "this should be faster/should not matter" without measuring — surprising
     regressions in this codebase have historically come from innocuous-looking changes
     (allocation patterns, cache thresholds, sort algorithm choice).
   - If a genuine speed/memory tradeoff is unavoidable, surface it explicitly to the user
     with numbers; do not decide unilaterally that it's acceptable.
3. **Never assume array memory layout.** CubicalRipser supports both C- and Fortran-contiguous
   NumPy arrays; v0.0.15 fixed a real correctness bug from assuming `C_CONTIGUOUS`. Any code
   touching raw buffers must handle both layouts (or explicitly and visibly reject one).
4. **Preserve the V/T-construction and Alexander-duality relationships.** `cubicalripser` vs
   `tcubicalripser`, and `--embedded`, encode specific mathematical dualities
   ([V and T constructions](docs/concepts.md#v-and-t-constructions)). Do not "simplify" or
   unify code paths in ways that break this correspondence
   without discussing it first.
5. **Representative-cycle computation (`representatives.cpp`) is opt-in and must stay
   zero-cost when disabled.** It intentionally trades speed for extra bookkeeping only when
   `representatives=True` is requested, and is incompatible with `top_dim=True`. Don't let
   changes here leak cost into the default (no-representatives) path.
6. **Output must not depend on threads.** Every worker count (`n_threads`, default 0 = every
   core) and every schedule gives the same output, byte for byte; for 3D/4D input it is also
   the output of `critical=False`. Start threads only through `parallel_blocks`: it runs a
   block on the calling thread when its thread cannot be started and rethrows a worker's
   exception there. A bare `std::thread` would end the host Python process on either.

## Before you start

- Skim `README.md` first, then consult the [manual](docs/README.md) for behavior, CLI
  flags, output format, and terminology (creator/destroyer, V/T-construction,
  embedded/Alexander duality). Don't guess at semantics; if something is ambiguous, check
  the relevant manual chapter and test file before changing behavior.
- If available, check `internal_notes/improvements.md` for planned work and open issues.
- For anything beyond a trivial fix, state your plan (what you intend to change, and how you
  will verify correctness *and* performance) before editing C++ hot paths.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Produces `build/cubicalripser` (V-construction) and `build/tcubicalripser` (T-construction).
**Always build `Release`** (`-O3`/`-O2`) when measuring performance — a debug build's timings
are meaningless for regression checks.

Rebuild the Python extension after any change under `src/`:

```bash
pip install -e . --no-build-isolation
```

Every binary holds a digest of `src/`, `include/` and `CMakeLists.txt` (`cmake/source_digest.cmake`,
`src/build_info.h`). `import cripser` in a checkout refuses an extension built from other
sources, and the tests rebuild it and refuse such CLI programs and C libraries
(`cripser/_build_check.py`, `tests/conftest.py`). Do not work around the error: rebuild. In a
checkout synced between machines, build outside it (`cmake -S . -B <dir elsewhere>`).

(Legacy path: `cd src && make all` — keep in sync with CMake if you touch build config, but
CMake is the canonical build.)

## Test

```bash
pytest
```

`tests/` covers correctness (dimension-by-dimension checks against known topology in
`test_datasets.py`, and the duality in `test_alexander.py`), the computation from critical
cells against the reduction of every cell (`test_critical_cells.py`), `top_dim` against the
full computation (`test_top_dim.py`), Fortran/C layout handling, memory
behavior (`test_cripser_memory.py`), representative cycles against a reduction of the whole
boundary matrix (`test_representatives.py`), Ctrl-C (`test_interrupt.py`), vectorization, and
comparison against GUDHI (`test_compare_gudhi.py`). **Run the full suite after any change to `src/` or
`cripser/`, not just tests that look related** — the C++ core is shared across every binding
and CLI entry point, so a change can break something non-obviously.

Run it twice, since most tests take the default path: `pytest`, then
`CRIPSER_CRITICAL=0 pytest` for the reduction of every cell. The variable is read once per
process, so set it before Python starts. The CLI tests use the programs in `build/`, or in
`CRIPSER_CLI_DIR`. The tests always import this checkout, also when another cripser is
installed. `.github/workflows/tests.yml` runs both on Linux, macOS and Windows for every
push to `main`, pull request and release, and runs the CLI programs under ThreadSanitizer
(`test_data_races.py`). That job does not reach `representatives.cpp` and
`euler_curve.cpp`, which only Python calls: after a change to their threads, run them
under ThreadSanitizer yourself.

Keep the suite small. Extend the test that already covers the behavior before adding
another, compare with a definition or an independent computation instead of listing
examples, and loop over inputs inside a test (name them in the assertion message):
parametrize only what helps to locate a failure. Shared helpers are in `tests/helpers.py`.

Run experiments with new kinds of input (NaN, extreme values, large volumes, many ties)
under a memory limit (`ulimit -v`, or a job object on Windows): a NaN input once made a 3D
computation grow past 100 GB.

For any change that touches performance-sensitive code, additionally run a timing comparison:

```bash
python -m demo.compare gudhi \
  --methods cli \
  --sample-datasets sample/bonsai128.npy \
  --cubicalripser-bin build/cubicalripser \
  --tcubicalripser-bin build/tcubicalripser \
  --runs 5 --warmup 1 \
  --csv-out demo/logs/timing_check.csv
```

Compare against `demo/logs/reference_timing.csv` with `--reference-csv ... --max-slowdown 1.10
--fail-on-regression` when one exists; it predates the computation from critical cells, so
also time the build before your change. If available, consult the timing guides in
`internal_notes/development.md` and `internal_notes/COMPARE.md`. Report the actual
before/after numbers to the user.

- Run the two builds alternately on the same machine, and say how busy it was.
- The default uses every core: time one thread as well, and the reduction of every cell if
  you touched it. `demo.compare` has no options for these: set `CRIPSER_NUM_THREADS=1` or
  `CRIPSER_CRITICAL=0` in its environment, or run the programs with `--threads 1` or
  `--no-critical`.
- bonsai is 3D: for a change to `ph_2d.cpp`, time a 2D input too (e.g. 4096 × 4096 noise).

## Code conventions

- C++17 (CMake enforces this for nanobind compatibility); keep new code compiling cleanly
  under both GCC/Clang and MSVC (see `if(MSVC)` branch in `CMakeLists.txt`) — no
  compiler-specific extensions without a guarded fallback.
- Match existing naming/style in the file you're editing rather than introducing a new
  convention; this codebase mixes an older C++ style (raw arrays, manual memory management
  in places) with newer nanobind/Python-facing code — don't "modernize" style incidentally
  while fixing something unrelated.
- Python: follow the conventions already in `cripser/*.py` (type hints where present, numpy
  docstring style). Run `pytest` as the correctness gate; there is no enforced linter/formatter
  configured in this repo — don't introduce one without asking.
- Don't add abstractions, config options, or generality the task doesn't need. Three similar
  lines of numerical code is better than a premature template/abstraction in a hot loop.

## Scope discipline

- Don't refactor unrelated code, rename things, or "clean up" style while doing a bug fix or
  feature addition — each of those is a separate reviewable change in a codebase where subtle
  correctness and performance properties are easy to break invisibly.
- Don't add error handling/validation for inputs that can't occur (e.g. internal buffers whose
  size invariants are established elsewhere) — validate only at real boundaries (Python-facing
  API surface, CLI argument parsing, file I/O).
- If you find a genuine bug or risk outside the current task's scope, report it instead of
  fixing it inline.

## Commit / PR practices

- Follow the existing log style (`git log`): short imperative prefix + summary, e.g.
  `fix: 1d tcripser`, `change: sorting`, `add: cycle representative`.
- In the PR/commit description, state explicitly: what correctness property was preserved
  (which tests confirm it), and what the performance impact is (numbers, or "no
  performance-sensitive path touched" if genuinely true).
- Keep `docs/release-notes.md` simple: one short item for each change a user notices,
  under New, Changed, Fixed or Faster, with a link to the manual instead of details.
  Measurements belong only in `docs/benchmarks.md`: the release notes and the other
  chapters link to it.
- Never publish personal information: no machine configuration (CPU, number of cores,
  memory, operating system, host name), user names or local paths in the documents,
  outputs of the notebook, commits, pull requests or releases. For timings write "one
  thread" and "every core".
- Never commit build artifacts (`build/`, `*.so`, `*.egg-info`, sample data you generated for
  local testing) — check `git status` before staging.

## Releasing a version

Pushing a tag publishes a release: `.github/workflows/build.yml` builds the sdist and the
wheels (cibuildwheel on Linux, macOS, Windows) and uploads them to PyPI (`cripser`) through
the `pypi` environment, which has no approval step, once the wheels, the sdist and the full
test suite (`tests.yml`) have passed. Pull requests and manual runs
(`workflow_dispatch`) build without uploading. PyPI never accepts a version number twice.

**Do not bump the version, tag, or push without the user's explicit go-ahead for that
release in the current conversation.** Prepare steps 1–4 locally, show the user the release
commit and the planned tag, and wait.

1. Start from `main`, up to date with `origin/main` (`git fetch`, `git status`), with
   nothing unintended staged.
2. Verify: run the full `pytest` with `CRIPSER_CLI_DIR` pointing at a fresh Release build so
   the CLI tests run, and the timing check above if `src/` or hot paths in `cripser/` changed
   since the last tag (`git diff --stat <last tag> -- src cripser`).
3. Bump `version` in `pyproject.toml` — the only place it is set (`setup.py` passes it to
   CMake, which compiles it into `cripser.__version__`). Use the next patch version
   (`0.0.N` → `0.0.N+1`) unless the user says otherwise; check the latest with
   `pip index versions cripser`. Rename `Unreleased` to `vX.Y.Z` in
   `docs/release-notes.md`, update the version in `docs/README.md`, and measure
   `docs/benchmarks.md` again if the times have changed: it shows the released version
   only. The README and the web page repeat two of its times.
   Run the notebook again, since its output shows the version.
4. Commit as `release: vX.Y.Z - <summary>`, with the correctness and performance statement
   required above.
5. After the go-ahead, push `main` (`git push origin main`), then check the wheel build
   before tagging: `gh workflow run build.yml --ref main` and `gh run watch`. This catches
   platform-specific failures (v0.0.36 failed on MSVC after it was tagged) without publishing.
6. Tag the release commit and push the tag; tags use the `v` prefix:
   `git tag -a vX.Y.Z -m "Release vX.Y.Z"` and `git push origin vX.Y.Z`.
7. Watch the tag run (`gh run list --workflow build.yml --limit 1`, then `gh run watch <id>`)
   and confirm the upload: `pip index versions cripser` lists `X.Y.Z`, and in a fresh
   environment `pip install cripser==X.Y.Z` gives `cripser.__version__ == "X.Y.Z"`.
8. If the tag run fails before the upload job, fix the problem on `main`; then, with the
   user's go-ahead, move the tag (`git push origin :refs/tags/vX.Y.Z`, `git tag -d vX.Y.Z`,
   re-tag the fixed commit, push). If any file of `X.Y.Z` reached PyPI, do not reuse the
   number: release the fix as the next version.

## Data & platform notes

- `sample/` holds only the large benchmark volumes (`bonsai128.npy`, `bonsai256.npy`; not
  tracked). `python -m demo.compare gudhi` creates them when missing from
  `cripser.datasets.fetch("bonsai")`, which downloads and caches real 3D/4D volumes
  (SHA-512 checked). Don't add binary fixtures; generate test and example inputs on the
  fly with `cripser.datasets` (noise, Gaussian random fields, and sphere / torus /
  point-set distance fields with known topology — see `tests/test_datasets.py`). Tests
  must not need the network; the download test runs only with `CRIPSER_TEST_DOWNLOADS=1`.
- Wheel builds target multiple Python versions and OSes (`pyproject.toml`
  `[tool.cibuildwheel]`) with an `abi3` extension (nanobind, Python ≥ 3.9) — avoid
  version-specific or platform-specific C API usage in the pybind layer.
