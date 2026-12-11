"""Hotspot gene autocorrelation, pair correlation and modules on AnnData."""

import numpy as np
import pytest
from scipy import sparse

from scbix import _scbix

pytestmark = pytest.mark.native


def _binding_inputs(n_cells=60, n_genes=8, k=5):
    rng = np.random.default_rng(3)
    counts = sparse.csr_matrix(
        rng.poisson(2.0, size=(n_cells, n_genes)), dtype=np.uint32
    )
    idx = np.stack([(np.arange(1, k + 1) + i) % n_cells for i in range(n_cells)])
    dist = np.tile(np.arange(1, k + 1, dtype=np.float32), (n_cells, 1))
    return (
        counts.data,
        counts.indices.astype(np.int32),
        counts.indptr.astype(np.int64),
        counts.shape,
        True,
        idx.astype(np.uint32),
        dist,
    )


def test_bindings_return_documented_outputs():
    args = _binding_inputs()
    params: dict[str, object] = {"model": "danb", "normalise": True}
    genes = np.arange(8, dtype=np.uint32)

    autocor = _scbix.hotspot_autocor(*args, params, genes, 0)
    assert set(autocor) == {"gene_idx", "gearys_c", "z_score", "pval", "fdr"}
    assert autocor["z_score"].shape == (8,)

    pairs = _scbix.hotspot_gene_cor(*args, params, genes[:4], 0)
    assert pairs["z"].shape == pairs["cor"].shape == (4, 4)

    labels = _scbix.hotspot_modules(pairs["z"], 0.05, 2)
    assert labels.shape == (4,)
    assert labels.dtype == np.float64


def test_gene_cor_follows_requested_gene_order():
    args = _binding_inputs()
    params: dict[str, object] = {"model": "danb", "normalise": True}
    order = np.array([3, 0, 2, 1], dtype=np.uint32)

    ref = _scbix.hotspot_gene_cor(*args, params, np.sort(order), 0)["z"]
    got = _scbix.hotspot_gene_cor(*args, params, order, 0)["z"]

    np.testing.assert_allclose(got, ref[np.ix_(order, order)], rtol=1e-6)
