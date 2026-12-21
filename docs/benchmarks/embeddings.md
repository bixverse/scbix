# UMAP and t-SNE

`scbix.tl.umap` and `scbix.tl.tsne` against `scanpy.tl.umap` and
`scanpy.tl.tsne`, on the same PCA embedding. UMAP reads the same
`sc.pp.neighbors` graph (built before timing); t-SNE searches its own
neighbours in both tools.

## Reproduce

```sh
uv run --no-sync python -m benchmarks.embeddings run --cells 2700 --repeat 3
uv run --no-sync python -m benchmarks.embeddings run --synthetic \
    --cells 10000 --cells 50000 --repeat 3
uv run --no-sync python -m benchmarks.render --figures
```

Without `--input` or `--synthetic` the script uses scanpy's PBMC 3k, as
`benchmarks/knn.py` does. `--input` takes an H5AD with a dense representation
in `obsm` (`--use-rep`). Synthetic embeddings are unstructured Gaussians:
they are for timing only, so read their quality columns with care.

## Measurement

- Wall time of the single `umap` or `tsne` call after a warm-up on 512
  cells, so JIT compilation is not timed. The neighbour graph is excluded.
- Peak RSS is the process high-water mark, taken before the quality scoring.
- Trustworthiness is `sklearn.manifold.trustworthiness` on a seeded
  subsample (5,000 cells by default). kNN preserved is the fraction of the
  `k` nearest neighbours in the PCA space that are also among the `k` nearest
  in 2D, on the same subsample.
- Seeds and thread counts are recorded in every record. The two tools do not
  share an initialisation or an RNG, so quality differs by seed as well as by
  implementation.

## Results

Results are pending. No benchmark has been run for this page yet.

<!-- BEGIN results -->

| Dataset | Cells | Algorithm | Tool | Time (s) | Peak RSS (MiB) | Trustworthiness | kNN preserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pending | | | | | | | |

<!-- END results -->
