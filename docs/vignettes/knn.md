# Benchmarking nearest neighbours

Scanpy builds a distance graph and then computes connectivities for methods
such as UMAP. This benchmark uses one fixed dense PCA embedding for every
backend and measures the Scanpy graph workflow plus standalone index fit and
query time. Accuracy uses identical seeded query cells and exact neighbors
against the full selected reference; no dense all-pairs matrix is allocated.

## Run the benchmark

From the repository root, install the locked environment with CPython 3.13.

```sh
uv sync --locked --python 3.13 --extra knn --group dev --group vignettes
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
uv run --no-sync python benchmarks/knn.py HnswIndex --metric euclidean
uv run --no-sync ty check benchmarks/knn.py
uv run --no-sync pytest tests/test_benchmark_knn.py benchmarks/test_knn_vram.py
```

## Data and scale

With no input, the script uses Scanpy's raw PBMC 3k dataset. The existing
10k and 50k results use PBMC 10k v3 and PBMC 68k, respectively; those
independently processed datasets remain useful biological examples but are
not a nested scaling comparison.

To reproduce the PBMC embeddings, download [10x PBMC 10k v3][pbmc10k] or
[PBMC 68k][pbmc68k] and prepare one 30-component PCA embedding per dataset:

```python
import anndata as ad
import scanpy as sc

adata = sc.io.read_10x_h5("pbmc_10k_v3_filtered_feature_bc_matrix.h5")
# For PBMC 68k use sc.io.read_10x_mtx() on the extracted matrix directory.
adata.var_names_make_unique()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, 30, rng=42)
ad.AnnData(shape=(adata.n_obs, 0), obsm={"X_pca": adata.obsm["X_pca"]}).write_h5ad(
    "pbmc10k-pca.h5ad"
)
```

For larger nested subsets, the 10x [1.3 million E18 mouse brain cells][brain13]
dataset reports 1,306,127 filtered cells and is licensed CC BY 4.0. It is a
scale benchmark, not a PBMC comparison. It is not downloaded or included here.
Prepare the fixed embedding once; preprocessing is excluded from kNN timing:

```python
import anndata as ad
import numpy as np
import scanpy as sc

adata = sc.read_10x_h5("1M_neurons_filtered_gene_bc_matrices_h5.h5")
adata.var_names_make_unique()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, 30, rng=42)
ad.AnnData(
    shape=(adata.n_obs, 0),
    obsm={"X_pca": np.asarray(adata.obsm["X_pca"], dtype=np.float32)},
).write_h5ad("brain-1.3m-pca.h5ad")
```

Every size below is selected from that same stored embedding using
`--seed 42`; the deterministic permutation makes smaller references nested
within larger ones. All methods at a given size receive the same sampled
queries and reference rows. At 10,000 cells, evaluate every cell as a query;
from 50,000 cells upward, sample 1,000 queries against the full reference.

```sh
mkdir -p benchmarks/results
for cells in 10000 50000 100000 250000 500000 1000000; do
  if [ "$cells" -eq 10000 ]; then queries="$cells"; else queries=1000; fi
  for metric in euclidean cosine; do
    for method in pynndescent HnswIndex KmknnIndex IvfIndex PipnnIndex NNDescentIndex; do
      for repeat in 1 2 3; do
        uv run --no-sync python benchmarks/knn.py "$method" --metric "$metric" \
          --input brain-1.3m-pca.h5ad --cells "$cells" --queries "$queries" \
          --threads 4 --seed 42 \
          >> "benchmarks/results/${cells}-${metric}-${method}.jsonl"
      done
    done
  done
done
```

For WGPU, use `CagraGpuIndex`, `ExhaustiveGpuIndex`, `IvfGpuIndex` or
`PipnnGpuIndex` on a machine with an available adapter. Exact full-graph
baselines (`sklearn` and `ExhaustiveIndex`) are useful at smaller sizes;
exclude sizes that exceed available time or memory. Sampled exact ground truth
is still computed against the complete selected reference for every method.
At 1,000,000 cells the default exact evaluation is 1,000 queries, not an
all-cell exact graph. Use `--queries` to set the evaluation count.

`--input` expects an H5AD with a dense embedding in `obsm`; `--use-rep`
selects its key. `--synthetic` instead creates a seeded Gaussian matrix and
does not represent biological data. The CLI accepts `--cells`/`--n-cells`
and `--k`/`--n-neighbors`.

## Metrics and measurement

Each invocation emits one JSON record. Run each backend in a fresh process,
repeat three times on an idle machine, and report median runtime with its
range or interquartile range. The embedding hash verifies methods used the
same coordinates. `query_count` and `query_seed` record the exact-evaluation
sample; every estimator at a given size uses those same query cells.

- Graph time includes a fresh fit, queries for all cells and Scanpy
  connectivity construction. Standalone fit and sampled-query times are
  reported separately. Preprocessing and H5AD loading are excluded from
  phase timers but included in `total_wall_s`.
  `exact_ground_truth_s` times the sampled brute-force evaluation.
  GPU host/device transfers are not separated; WGPU fit time includes one
  blocking query to drain pending device work.
- For each query, `R_i = sum(d_est) / sum(d_exact)` over the `k` returned
  non-self neighbours and the exact `k` nearest non-self neighbours.
  Distances are recomputed from the original embedding for both sets, so
  squared or backend-transformed distances cannot alter the metric. Report
  the mean and median of `R_i`; do not clip values to one. If both sums are
  zero, `R_i = 1`; a positive estimated sum over a zero exact sum is
  infinite. Non-finite summaries are JSON `null` and the record counts
  infinite queries. Rank-wise ratios are omitted.
- Recall@k counts returned neighbours whose recomputed distance is at most
  the exact kth distance plus `max(1e-7, 1e-6 * abs(cutoff))`. Thus equally
  distant ties and duplicate observations are valid, independent of index
  ordering; self-neighbours are excluded. Missing neighbours count as misses.
- Exact query search uses sklearn brute force in query batches sized to keep
  the query-reference distance workspace near 128 MiB. It compares sampled
  queries against the full selected reference; it does not allocate an
  `N x N` matrix and does not validate an exhaustive all-cell graph.
- Peak process RSS is a high-water mark including imports, data and warm-up.
  The baseline is captured after embedding preparation; the incremental
  value is the difference of high-water marks, not per-call attribution.
  Sampled GPU VRAM is device-wide, includes other users, and may miss short
  allocations. NVIDIA model, driver and total VRAM are queried when
  `--gpu-memory` receives a device index; use `--device` and `--gpu-driver`
  for other hardware.
  `threadpools` records the active BLAS/OpenMP libraries and thread counts.
- The warm-up graph call runs before measured work. Default search settings
  are not accuracy-tuned; use documented `--params` for a small, meaningful
  set of configurations and compare at matched accuracy.

No 100k–1M run was executed for this change. Do not compare future AMD,
NVIDIA or Apple Silicon timings as equivalent hardware results.

## Linux measurements

The table below preserves earlier single-run measurements on Linux 7.0.0-44
(x86-64), AMD Ryzen AI 7 450 and Radeon 860M. Python 3.13.17, Scanpy 1.13.0,
ann-search 0.8.0, scikit-learn 1.9.1 and PyNNDescent 0.7.0; 30 PCs, four
threads, seed 42, 512 sampled queries and default search settings. The 10k
and 50k values came from different PBMC datasets, not nested subsets.

Entries show graph time in seconds / the original recall@15 in percent.
These records predate tie-aware recall and distance-ratio calculation.

| Backend | 10k Euclidean | 10k cosine | 50k Euclidean | 50k cosine |
| --- | ---: | ---: | ---: | ---: |
| scikit-learn exact | 0.095 / 100.00 | 0.527 / 100.00 | 1.673 / 100.00 | 10.144 / 100.00 |
| Scanpy / PyNNDescent | 0.590 / 99.52 | 0.300 / 99.43 | 0.592 / 96.46 | 0.559 / 96.82 |
| HNSW | 0.273 / 99.91 | 0.179 / 99.92 | 1.378 / 99.45 | 1.399 / 99.61 |
| IVF | 0.107 / 99.65 | 0.056 / 99.52 | 0.262 / 95.18 | 0.251 / 95.46 |
| PiPNN | 0.134 / 99.92 | 0.109 / 99.93 | 0.612 / 99.75 | 0.583 / 99.66 |
| NNDescent | 0.146 / 99.88 | 0.098 / 99.80 | 0.492 / 99.17 | 0.561 / 99.23 |
| ann-search exhaustive | 0.169 / 100.00 | 0.201 / 100.00 | 1.944 / 100.00 | 4.528 / 100.00 |
| WGPU CAGRA | 0.133 / 100.00 | 0.131 / 99.99 | 0.745 / 99.95 | 0.755 / 99.92 |
| WGPU exhaustive | 0.042 / 100.00 | 0.044 / 100.00 | 0.944 / 100.00 | 0.613 / 100.00 |
| WGPU IVF | 0.040 / 99.51 | 0.077 / 99.23 | 0.375 / 95.31 | 0.221 / 96.33 |
| WGPU PiPNN | 0.116 / 99.19 | 0.202 / 99.17 | 0.605 / 98.16 | 0.672 / 98.46 |

The exhaustive methods recovered all sampled exact neighbours in those
historical runs. CPU PiPNN and WGPU CAGRA exceeded 99.5% recall at 50,000
cells. Default IVF was faster on that host and recovered fewer neighbours.
Different datasets, single runs and the old recall definition limit
cross-size comparisons; the table has no distance-ratio measurements.

The original raw record is retained at
`benchmarks/results/knn-linux.json`. It contains fit, sampled-query and
warm-up times, process RSS, sampled device VRAM, dependency versions,
embedding hashes, stored graph degree and self edges. The scikit-learn
and PyNNDescent transformers stored 17 edges per row. ann-search
transformers stored 16, with some approximate searches omitting self.
Recall used the same 15 non-self neighbour target throughout.

## Scanpy V2 preview

In [Scanpy PR #4578][preview], `search` builds distances and `refine` builds
connectivities. The preview at `319ce1ea6` accepted the five CPU estimators
available then directly as `search=` with `refine="binary"` on 128 dense
rows. `KmknnIndex` was added later and was not tested against this preview.
The prototype used an isolated Scanpy 1.13 environment and installed the
preview checkout without dependency resolution because its development
version conflicts with the plotting package's Scanpy constraint. Retest
neighbour counts, diagonal handling and refiners as the preview evolves.
The examples on this site use the Scanpy 1.13 transformer interface.

[pbmc10k]: https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_filtered_feature_bc_matrix.h5
[pbmc68k]: https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz
[preview]: https://github.com/scverse/scanpy/pull/4578

[brain13]: https://www.10xgenomics.com/datasets/1-3-million-brain-cells-from-e-18-mice-2-standard-1-2-0
