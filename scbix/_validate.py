"""AnnData input checks shared by the analysis entry points."""

from __future__ import annotations

import numpy as np
from anndata import AnnData
from scipy import sparse
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from . import _scbix

try:
    from anndata.acc import LayerAcc, MultiAcc
except ImportError:
    LayerRef = str | None
    RepRef = str
else:
    LayerRef = str | None | LayerAcc
    RepRef = str | MultiAcc


CountMatrix = csr_matrix | csc_matrix | csr_array | csc_array

_INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))
_RUST_COUNT_DTYPES = (np.float32, np.float64, np.int32, np.int64)
_NOT_COUNTS = (
    "counts must be finite, non-negative integers; normalised or scaled data is "
    "not counts, select the raw counts layer"
)


def _layer_key(layer: LayerRef) -> str | None:
    """Normalise an AnnData layer reference to its key."""
    return layer if isinstance(layer, str) or layer is None else layer.k


def _rep_key(use_rep: RepRef) -> str:
    """Normalise an `obsm` reference to its key, rejecting other accessors."""
    if isinstance(use_rep, str):
        return use_rep
    if use_rep.dim != "obs":
        raise ValueError("use_rep must be an obsm accessor")
    return use_rep.k


def _counts(
    adata: AnnData, layer: str | None, *, cast: bool = True
) -> tuple[CountMatrix, tuple[str, ...]]:
    """Resolve AnnData counts to canonical uint32 CSR or CSC.

    The input is never changed. Canonical uint32 input comes back with its
    buffers shared; anything else is copied once. With ``cast=False`` canonical
    input of any dtype Rust reads is checked and comes back as it is.
    """
    if adata.isbacked:
        raise ValueError("counts require an in-memory AnnData object")

    if layer is not None and layer not in adata.layers:
        available = ", ".join(map(str, adata.layers)) or "none"
        raise ValueError(f"layer {layer!r} not found; available layers: {available}")
    matrix = adata.X if layer is None else adata.layers[layer]
    genes = tuple(map(str, adata.var_names))

    if matrix is None:
        raise ValueError(f"the selected matrix for layer={layer!r} is empty")
    if not sparse.issparse(matrix):
        matrix = np.asarray(matrix)
    if len(matrix.shape) != 2:
        raise ValueError("the selected count matrix must be two-dimensional")

    n_obs, n_vars = matrix.shape
    if n_obs == 0 or n_vars == 0:
        raise ValueError("the selected count matrix must have cells and genes")
    if len(genes) != n_vars:
        raise ValueError("the selected count matrix does not match its var names")
    if isinstance(matrix, np.ndarray):
        counts = _checked_counts(matrix.ravel()).reshape(matrix.shape)
        return sparse.csr_matrix(counts), genes
    if not isinstance(
        matrix,
        (sparse.csr_matrix, sparse.csr_array, sparse.csc_matrix, sparse.csc_array),
    ):
        entries = sparse.coo_matrix(matrix, copy=False)
        matrix = sparse.csr_matrix(
            (_wide_counts(entries.data), (entries.row, entries.col)),
            shape=entries.shape,
        )
    else:
        major, minor = (n_obs, n_vars) if matrix.format == "csr" else (n_vars, n_obs)
        offsets, indices = matrix.indptr, matrix.indices
        # SciPy's sparse kernels assume valid offsets, including when checking order.
        if (
            matrix.data.ndim != 1
            or offsets.ndim != 1
            or indices.ndim != 1
            or offsets.dtype not in _INDEX_DTYPES
            or indices.dtype not in _INDEX_DTYPES
            or offsets.size != major + 1
            or offsets[0] != 0
            or offsets[-1] != indices.size
            or indices.size != matrix.data.size
            or np.any(offsets[1:] < offsets[:-1])
            or (indices.size and (indices.min() < 0 or indices.max() >= minor))
        ):
            raise ValueError("invalid compressed sparse count buffers")
        constructor = sparse.csr_matrix if matrix.format == "csr" else sparse.csc_matrix
        if matrix.has_canonical_format:
            # Rust borrows the buffers, so they must be contiguous.
            data, indices, offsets = map(
                np.ascontiguousarray, (matrix.data, indices, offsets)
            )
            if any(
                new is not old
                for new, old in zip(
                    (data, indices, offsets),
                    (matrix.data, matrix.indices, matrix.indptr),
                    strict=True,
                )
            ):
                matrix = constructor((data, indices, offsets), shape=matrix.shape)
            if not cast and matrix.data.dtype in _RUST_COUNT_DTYPES:
                _scbix.check_counts(matrix.data)
                return matrix, genes
            data = _checked_counts(matrix.data)
            if data is matrix.data:
                return matrix, genes
            return constructor((data, indices, offsets), shape=matrix.shape), genes
        matrix = constructor(
            (_wide_counts(matrix.data), indices.copy(), offsets.copy()),
            shape=matrix.shape,
        )
        matrix.sum_duplicates()

    if matrix.data.max(initial=0) >= 2**32:
        raise ValueError("counts must fit in uint32")
    matrix.data = matrix.data.astype(np.uint32)
    return matrix, genes


def _wide_counts(values: np.ndarray) -> np.ndarray:
    """Check counts and widen them so summing duplicates cannot wrap."""
    if values.size >= 2**32:
        raise ValueError("the count matrix has too many stored entries")
    return _checked_counts(values).astype(np.uint64)


def _checked_counts(values: np.ndarray) -> np.ndarray:
    """Cast to uint32, rejecting all-zero values and any the cast would change."""
    if values.dtype.kind not in "iuf":
        raise TypeError("the selected count matrix must contain real numeric values")
    if values.dtype == np.uint32:
        if not values.any():
            raise ValueError("the selected count matrix is all zero")
        return values
    if values.dtype in _RUST_COUNT_DTYPES:
        return _scbix.counts_to_u32(np.ascontiguousarray(values))
    # No float64 detour: it would round fractional np.longdouble counts first.
    _validate_count_values(values)
    return values.astype(np.uint32)


def _validate_count_values(values: np.ndarray) -> None:
    """Reject anything that does not cast losslessly to uint32, or is all zero."""
    # An all-zero matrix sends scDblFinder into an endless loop (0/0 library
    # ratio) and panics Hotspot.
    if not values.any():
        raise ValueError("the selected count matrix is all zero")
    if np.any(values < 0) or (
        values.dtype.kind == "f"
        and (not np.all(np.isfinite(values)) or np.any(values != np.floor(values)))
    ):
        raise ValueError(_NOT_COUNTS)
    if np.any(values >= 2**32):
        raise ValueError("counts must fit in uint32")
