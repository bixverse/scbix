# Benchmarking nearest neighbours

Scanpy builds a distance graph and then computes connectivities for methods
such as UMAP. This benchmark uses the same dense PCA coordinates for every
backend and measures the time to build both graphs. It also times standalone
index fitting and a batch of queries, and checks how many exact neighbours
each graph recovers.

## Run the benchmark

From the repository root, install the locked environment with CPython 3.13.

```sh
uv sync --locked --python 3.13 --extra knn --group vignettes
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
uv run --no-sync python benchmarks/knn.py HnswIndex --metric euclidean
```

With no input file, the script uses Scanpy's raw PBMC 3k dataset. To reproduce
the larger runs, download the filtered feature-barcode matrix from [10x PBMC
10k v3][pbmc10k] or the filtered gene-barcode matrix from [10x PBMC
68k][pbmc68k]. Build a 30-component PCA embedding once per dataset:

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

```sh
mkdir -p knn-results
for metric in euclidean cosine; do
  for method in sklearn pynndescent HnswIndex IvfIndex PipnnIndex NNDescentIndex ExhaustiveIndex; do
    uv run --no-sync python benchmarks/knn.py "$method" --metric "$metric" \
      --input pbmc10k-pca.h5ad --cells 10000 --threads 4 \
      > "knn-results/${metric}-${method}.json"
  done
done
```

For WGPU, repeat with `CagraGpuIndex`, `ExhaustiveGpuIndex`, `IvfGpuIndex` and
`PipnnGpuIndex`. The WGPU wheel needs an adapter available to the process.
Pass `--device` with its model and, if available, `--gpu-memory` with the AMD
Linux `mem_info_vram_used` path or the NVIDIA device index for
`nvidia-smi`. To compare with RAPIDS-singlecell, install it in a separate
compatible NVIDIA environment and run `rapids-brute`. That option times
its public graph call and synchronises CUDA afterward.

For a larger dataset, save a dense representation under `obsm["X_pca"]` or
point `--use-rep` to another key. Set `--cells` to 50,000, 100,000, 250,000,
500,000 or 1,000,000 as the input and hardware allow. Exact reference search
uses 512 sampled queries by default, even at large sizes. Running an exact
*graph* backend still queries every row and may be expensive. Use
`--synthetic` for a controlled Gaussian input of the requested size.

## Compare runs

Each invocation returns one JSON record. The embedding hash verifies that
methods used the same rows and coordinates. Run each backend in a fresh
process and repeat measurements on an idle machine for comparisons that
depend on small timing differences.

- A small graph call warms up libraries before the measured fit, query and
  full graph calls. WGPU availability probing is included in warm-up. WGPU
  queries return host arrays after GPU readback. WGPU fit time includes one blocking
  query to finish pending device work before the separate timed batch.
- Standalone query time covers the sampled batch. Graph time includes
  a fresh fit, queries for all cells and connectivity construction.
- The script requests 16 neighbours for the 15-neighbour comparison so
  the query cell can occupy a slot. Recall compares the first 15 non-self
  edges in each sampled distance-graph row against exact search. It counts
  a missing neighbour as a miss. Equal-distance ties can differ between
  implementations. Raw stored degree and stored self edges are reported
  separately.
- Peak process RSS includes imports, data preparation and warm-up. Sampled
  device VRAM is device-wide and includes other users of that device.
  Short allocations between samples can be missed.

Tune approximate methods with `--params`, providing a JSON object of
ann-search constructor arguments. For example, increase HNSW's
`ef_search` or IVF's `nprobe`, then compare graph time at a shared recall
target.

## Linux measurements

Single warm runs on Linux 7.0.0-44 (x86-64), AMD Ryzen AI 7 450 and Radeon
860M. Python 3.13.17, Scanpy 1.13.0, ann-search 0.8.0, scikit-learn 1.9.1
and PyNNDescent 0.7.0. Each run used 30 PCs, four threads, seed 42, 512
sampled queries and the default search settings. We sampled 10,000 rows
from PBMC 10k v3 and 50,000 rows from PBMC 68k.

Entries show graph time in seconds / recall@15 in percent.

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

The exhaustive methods recovered all sampled exact neighbours on both
datasets. At 50,000 cells, CPU PiPNN and WGPU CAGRA exceeded 99.5% recall
for both metrics. Default IVF was faster on this host and recovered fewer
neighbours. The different datasets and single runs limit comparisons
across cell counts.

The [measurement records](knn-linux.json) include fit, sampled query and
warm-up times, process RSS, sampled device VRAM, dependency versions,
embedding hashes, stored graph degree and self edges. The scikit-learn
and PyNNDescent transformers stored 17 edges per row. The ann-search
transformers stored 16, with some approximate searches omitting the self
edge. Recall uses the same 15 non-self neighbour target throughout.

## Scanpy V2 preview

In [Scanpy PR #4578][preview], `search` builds distances and `refine` builds
connectivities. The preview at `319ce1ea6` accepted all five CPU estimators
directly as `search=` with `refine="binary"` on 128 dense rows. The
prototype used an isolated environment with Scanpy 1.13 dependencies
and installed the preview checkout without dependency resolution because
its development version conflicts with the plotting package's Scanpy
constraint. Retest neighbour counts, diagonal handling and refiners as
the preview evolves. The examples on this site use the Scanpy 1.13
transformer interface.

[pbmc10k]: https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_filtered_feature_bc_matrix.h5
[pbmc68k]: https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz
[preview]: https://github.com/scverse/scanpy/pull/4578
