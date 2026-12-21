# Benchmarks

Each page here is rendered from a JSONL file in `benchmarks/results/`. The
scripts that write those files live in `benchmarks/`; regenerate a page by
rerunning its script and then the renderer.

| Page | Script | Results |
| --- | --- | --- |
| [File readers](io.md) | `benchmarks/io.py` | `benchmarks/results/io.jsonl` |
| [Nearest neighbours](knn.md) | `benchmarks/knn.py`, `run_benchmarks.py` | `benchmarks/results/knn-new.jsonl` |
| [UMAP and t-SNE](embeddings.md) | `benchmarks/embeddings.py` | `benchmarks/results/embeddings.jsonl` |

## Reproduce

From the repository root, with the extension built in release mode:

```sh
uv sync --python 3.13 --extra knn --group dev --group bench
uv run --no-sync maturin develop --release
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
```

Run the scripts as modules (`python -m benchmarks.io`), not as
`python benchmarks/io.py`: the latter puts `benchmarks/` on `sys.path`, where
`io.py` shadows the standard library module.

```sh
# File readers: generate a synthetic dataset, time, then check equality
uv run --no-sync python -m benchmarks.io generate /data/scbix-io/synthetic
uv run --no-sync python -m benchmarks.io run /data/scbix-io/synthetic --repeat 3
uv run --no-sync python -m benchmarks.io check /data/scbix-io/synthetic

# UMAP and t-SNE
uv run --no-sync python -m benchmarks.embeddings run --cells 2700 --repeat 3

# Nearest neighbours
uv run --no-sync python run_benchmarks.py

# Regenerate the tables on these pages (and the figures)
uv run --no-sync python -m benchmarks.render --figures
```

## Protocol

- Use a quiet machine. Close other builds, benchmarks and GPU jobs; timings
  from a shared machine are not comparable.
- Pin the thread count with the environment variables above and record it
  with `--threads` where a script takes it. Results store the variables they
  ran under.
- Every measured run is a fresh process, repeated three times by default. The
  pages report medians. Peak RSS is the process high-water mark, so it includes
  imports; the JSONL also stores the incremental figure.
- Read timings are warm-cache: the files are in the page cache after the
  first repeat. Only the first repeat of each reader and dataset sees a cold
  cache, and the median hides it.
- Different hardware gives different numbers. Do not compare records from
  different hosts.
