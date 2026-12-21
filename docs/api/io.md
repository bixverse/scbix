# File readers

Drop-in for `anndata.read_h5ad`, `anndata.read_zarr`, `scanpy.read_mtx` and
`scanpy.read_10x_mtx`. Sparse matrices are decoded in Rust, chunks in
parallel, straight into the buffers scipy wraps.

::: scbix.io
    options:
      show_root_heading: false
      members:
        - read_h5ad
        - read_zarr
        - read_mtx
        - read_10x_mtx
