# File readers

`scbix.io` readers against the readers they replace: load time, peak RSS and
whether the result is the same AnnData.

| scbix | Baseline |
| --- | --- |
| `scbix.io.read_h5ad` | `anndata.read_h5ad` |
| `scbix.io.read_zarr` | `anndata.read_zarr` |
| `scbix.io.read_mtx` | `scanpy.read_mtx` |
| `scbix.io.read_10x_mtx` | `scanpy.read_10x_mtx` |

The mtx cases run on plain and gzipped files.

## Reproduce

```sh
uv run --no-sync python -m benchmarks.io generate /data/scbix-io/synthetic \
    --n-cells 100000 --n-genes 30000 --density 0.05 --seed 42
uv run --no-sync python -m benchmarks.io run /data/scbix-io/synthetic --repeat 3
uv run --no-sync python -m benchmarks.io check /data/scbix-io/synthetic
uv run --no-sync python -m benchmarks.render --figures
```

`generate` writes `data.h5ad` (gzip by default, `--compression` to change),
`data.zarr`, `mtx/` and `mtx_gz/` (genes by cells, with `barcodes.tsv` and
`features.tsv`) from one seeded count matrix. To benchmark your own data, put
files with the same names in a directory and pass it to `run`; cases whose
file is missing are skipped.

## Measurement

- One fresh process per read. Peak RSS is `ru_maxrss` of that process, which
  includes imports; the baseline after imports is stored next to it.
- The h5ad and zarr stage split times `anndata.io.read_elem` on each
  top-level element of the store (X, obs, var, the rest) in a separate process.
- `check` runs apart from the timings. It compares the sorted CSR arrays of
  X (`nnz`, `indptr`, `indices`, `data` with `allclose`) and the obs and var
  frames against the baseline.

## Results

Results are pending. No benchmark has been run for this page yet.

<!-- BEGIN results -->

| Dataset | Case | Baseline (s) | scbix (s) | Ratio | Baseline RSS (MiB) | scbix RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pending | | | | | | |

<!-- END results -->
