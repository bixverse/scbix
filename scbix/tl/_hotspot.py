"""Hotspot gene autocorrelation, pair correlation and modules for AnnData."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from anndata import AnnData
from beartype import beartype
from scipy import sparse

from .. import _scbix
from .._validate import LayerRef, _counts, _layer_key
from ._params import CONF, check_ranges

###########
# Globals #
###########

# name -> (low, high, low_open, high_open); `None` values are skipped.
_HOTSPOT_RANGES = {"neighborhood_factor": (0, None, True, True)}

# Result key from the Rust engine -> `var` column suffix.
_AUTOCOR_FIELDS = {
    "gearys_c": "_c",
    "z_score": "_z",
    "pval": "_pval",
    "fdr": "_fdr",
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class HotspotParams:
    """Hotspot parameters with bixverse defaults.

    Defaults match ``bixverse.params.HotspotParams``. Its neighbour search
    fields are absent: the graph comes from ``sc.pp.neighbors``.

    Attributes:
        model: Null model for the counts.
        normalise: Centre the counts under the model before scoring.
        weighted_graph: Gaussian kernel on the neighbour distances. ``False``
            gives every edge a weight of one, as the reference implementation.
        neighborhood_factor: Kernel width is the ``ceil(k / neighborhood_factor)``-th
            neighbour distance. Only read when ``weighted_graph`` is ``True``.
    """

    model: Literal["danb", "normal", "bernoulli"] = "danb"
    normalise: bool = True
    weighted_graph: bool = False
    neighborhood_factor: float = 3.0

    def __post_init__(self) -> None:
        check_ranges(self, _HOTSPOT_RANGES)

    def to_rust(self) -> dict[str, Any]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        return asdict(self)


def _check_target(adata: AnnData, key_added: str, copy: bool) -> None:
    """Reject output keys H5AD cannot store and views that cannot be written."""
    if key_added in {"", ".", "_index"} or "/" in key_added or "\0" in key_added:
        raise ValueError("key_added must be a valid H5AD column name")
    if adata.is_view and not copy:
        raise ValueError("Hotspot cannot annotate an AnnData view; use copy=True")


def _hotspot_graph(adata: AnnData, neighbors_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour graph as ``(cells, k)`` indices and ascending distances."""
    info = adata.uns.get(neighbors_key)
    if not isinstance(info, dict) or info.get("distances_key") not in adata.obsp:
        raise ValueError(
            f"no neighbour graph under uns[{neighbors_key!r}]; "
            "run sc.pp.neighbors first"
        )
    dist = sparse.csr_matrix(adata.obsp[info["distances_key"]])
    k = np.diff(dist.indptr)
    if k[0] == 0 or np.any(k != k[0]):
        raise ValueError("every cell needs the same number of neighbours, at least one")
    values = dist.data.reshape(-1, k[0])
    order = np.argsort(values, axis=1, kind="stable")
    idx = np.take_along_axis(dist.indices.reshape(-1, k[0]), order, axis=1)
    return (
        np.ascontiguousarray(idx, dtype=np.uint32),
        np.ascontiguousarray(
            np.take_along_axis(values, order, axis=1), dtype=np.float32
        ),
    )


def _kernel_args(
    adata: AnnData, layer: str | None, neighbors_key: str
) -> tuple[Any, ...]:
    """Counts and graph in the argument order of the Rust Hotspot bindings."""
    counts, _ = _counts(adata, layer)
    idx, dist = _hotspot_graph(adata, neighbors_key)
    return (
        counts.data,
        counts.indices.astype(np.int32, copy=False),
        counts.indptr.astype(np.int64, copy=False),
        counts.shape,
        counts.format == "csr",
        idx,
        dist,
    )


@beartype
def hotspot_autocor(
    adata: AnnData,
    *,
    layer: LayerRef = "counts",
    neighbors_key: str = "neighbors",
    hotspot_params: HotspotParams | None = None,
    key_added: str = "hotspot",
    copy: bool = False,
    verbose: bool = True,
) -> AnnData | None:
    """Score every gene for autocorrelation over the neighbour graph (Hotspot).

    Counts are borrowed when they are already canonical uint32: do not mutate
    them during the call.

    Args:
        adata: AnnData with raw integer counts and an ``sc.pp.neighbors`` graph.
        layer: Layer name or AnnData accessor holding the raw counts. Use
            ``None`` or ``A.X`` for X.
        neighbors_key: The ``uns`` key ``sc.pp.neighbors`` wrote.
        hotspot_params: Model and graph settings. ``None`` uses the defaults.
        key_added: Prefix for the ``var`` columns and the ``uns`` entry.
            Existing outputs are replaced.
        copy: Return an annotated copy instead of mutating ``adata``.
        verbose: Print progress.

    Returns:
        The annotated copy when ``copy=True``, otherwise ``None``. Writes
        Geary's C, Z-score, p-value and FDR to ``var[f"{key_added}_c"]``,
        ``_z``, ``_pval`` and ``_fdr``, and the run settings to
        ``uns[key_added]["params"]``.

    Raises:
        ValueError: If the counts are not non-negative integers, or the
            neighbour graph is missing or has unequal neighbours per cell.

    References:
        DeTomaso and Yosef, Cell Systems, 2021.
    """
    _check_target(adata, key_added, copy)
    params = (hotspot_params or HotspotParams()).to_rust()
    layer = _layer_key(layer)
    args = _kernel_args(adata, layer, neighbors_key)
    genes = np.arange(adata.n_vars, dtype=np.uint32)
    result = _scbix.hotspot_autocor(*args, params, genes, int(verbose))

    target = adata.copy() if copy else adata
    order = np.asarray(result["gene_idx"], dtype=np.intp)
    for name, suffix in _AUTOCOR_FIELDS.items():
        column = np.full(adata.n_vars, np.nan)
        column[order] = np.asarray(result[name], dtype=np.float64)
        target.var[f"{key_added}{suffix}"] = column
    target.uns[key_added] = {
        "params": {**params, "layer": layer, "neighbors_key": neighbors_key}
    }
    return target if copy else None
