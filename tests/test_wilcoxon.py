"""Wilcoxon DGE: Scanpy and illico parity, Scanpy compatibility and validation."""

import os
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scbix

pytestmark = pytest.mark.native

# The engine ranks ln1p(count / lib * 1e4) in f32 and Scanpy in f64, so scores
# agree to single precision rather than machine epsilon.
SCORE_ATOL = 5e-3
P_ATOL = 5e-3
# Both sides store float32, so the fold change agrees to ~5e-7.
LFC_ATOL = 1e-5


@pytest.fixture
def adata() -> ad.AnnData:
    """900 cells, three unbalanced groups, ties, a marker block and zero genes."""
    rng = np.random.default_rng(0)
    n, g = 900, 120
    labels = rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1])
    rate = rng.gamma(1.0, 0.5, g) * (rng.random(g) < 0.7)
    rate = np.tile(rate, (n, 1))
    rate[np.ix_(labels == "b", np.arange(20))] *= 4
    counts = rng.poisson(rate).astype(np.float32)
    counts[:, -5:] = 0
    a = ad.AnnData(sparse.csr_matrix(counts))
    a.obs["grp"] = pd.Categorical(labels)
    a.var_names = [f"G{i}" for i in range(g)]
    a.layers["counts"] = sparse.csr_matrix(counts)
    return a


def _scanpy_reference(adata, *, tie_correct=True, **kwargs):
    sc = pytest.importorskip("scanpy")
    ref = adata.copy()
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    sc.tl.rank_genes_groups(
        ref, "grp", method="wilcoxon", tie_correct=tie_correct, use_raw=False, **kwargs
    )
    return sc, ref


@pytest.mark.parametrize("fmt", [sparse.csr_matrix, sparse.csc_matrix, np.asarray])
@pytest.mark.parametrize("reference", ["rest", "a"])
@pytest.mark.parametrize("tie_correct", [True, False])
def test_matches_scanpy(adata, fmt, reference, tie_correct):
    """Scores, p-values and rankings agree for sparse and dense input."""
    sc, ref = _scanpy_reference(adata, reference=reference, tie_correct=tie_correct)
    adata.layers["counts"] = fmt(adata.layers["counts"].toarray())
    scbix.tl.rank_genes_groups(
        adata, "grp", reference=reference, tie_correct=tie_correct
    )
    for group in ref.uns["rank_genes_groups"]["names"].dtype.names:
        want = sc.get.rank_genes_groups_df(ref, group).set_index("names")
        got = sc.get.rank_genes_groups_df(adata, group).set_index("names")
        got = got.loc[want.index]
        tested = want["scores"].ne(0) | want["pvals"].lt(1)
        for col, atol in [
            ("scores", SCORE_ATOL),
            ("pvals", P_ATOL),
            ("pvals_adj", P_ATOL),
        ]:
            np.testing.assert_allclose(got[col][tested], want[col][tested], atol=atol)
        # Scanpy's log2 fold change, over every gene (all-zero ones give 0).
        np.testing.assert_allclose(
            got["logfoldchanges"], want["logfoldchanges"], atol=LFC_ATOL
        )
        # Tied scores can swap, so compare the non-tied head of the ranking.
        head = want.index[:10]
        assert set(got.sort_values("scores", ascending=False).index[:10]) == set(head)


@pytest.mark.parametrize("reference", ["rest", "a"])
def test_matches_scipy_on_engine_layer(adata, reference):
    """On the layer the engine ranks, scipy agrees to numerical precision.

    The ~1e-3 gap to Scanpy is f32 rounding of log1p CP10k creating or breaking
    ties, not the test: ranking the identical f32 layer closes it.
    """
    stats = pytest.importorskip("scipy.stats")
    counts = adata.layers["counts"].toarray().astype(np.float64)
    lognorm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    # Round to f32 as the engine does, then widen: scipy computes in the input dtype.
    lognorm = lognorm.astype(np.float32).astype(np.float64)
    labels = adata.obs["grp"].to_numpy()
    scbix.tl.rank_genes_groups(adata, "grp", reference=reference)
    res = adata.uns["rank_genes_groups"]
    expressed = np.flatnonzero(counts.sum(axis=0) > 0)
    for group in res["names"].dtype.names:
        in_group = labels == group
        other = ~in_group if reference == "rest" else labels == reference
        got = pd.Series(res["pvals"][group], index=res["names"][group])
        want = stats.mannwhitneyu(
            lognorm[in_group][:, expressed],
            lognorm[other][:, expressed],
            method="asymptotic",
            use_continuity=False,
        ).pvalue
        got = got.loc[[f"G{i}" for i in expressed]].to_numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5)


def test_matches_illico(adata):
    """illico, without continuity correction, is the same test."""
    illico = pytest.importorskip("illico")
    sc = pytest.importorskip("scanpy")
    ref = adata.copy()
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    theirs = illico.asymptotic_wilcoxon(
        ref, is_log1p=True, group_keys="grp", use_continuity=False
    )
    scbix.tl.rank_genes_groups(adata, "grp")
    for group in ["a", "b", "c"]:
        ours = sc.get.rank_genes_groups_df(adata, group).set_index("names")
        want = theirs.loc[group]
        want.index = want.index.astype(str)
        want = want.loc[ours.index]
        ok = want["p_value"].notna() & ours["pvals"].notna()
        np.testing.assert_allclose(ours["pvals"][ok], want["p_value"][ok], atol=P_ATOL)


def test_scanpy_downstream(adata):
    """Scanpy's extraction and plotting functions read the result."""
    sc = pytest.importorskip("scanpy")
    pytest.importorskip("matplotlib").use("Agg")
    scbix.tl.rank_genes_groups(adata, "grp", n_genes=15, pts=True)
    frame = sc.get.rank_genes_groups_df(adata, "b", pval_cutoff=0.05, log2fc_min=0)
    assert {"names", "scores", "pvals", "pvals_adj", "logfoldchanges"} <= set(frame)
    assert adata.uns["rank_genes_groups"]["names"].shape == (15,)
    sc.pl.rank_genes_groups(adata, show=False)
    sc.pl.rank_genes_groups_dotplot(adata, n_genes=3, show=False, standard_scale="var")


def test_unselected_groups_stay_in_rest(adata):
    """`groups` subsets the output, not the "rest" comparison cells."""
    scbix.tl.rank_genes_groups(adata, "grp", key_added="all")
    scbix.tl.rank_genes_groups(adata, "grp", groups=["b"], key_added="sub")
    full, sub = adata.uns["all"], adata.uns["sub"]
    assert sub["names"].dtype.names == ("b",)
    np.testing.assert_array_equal(sub["names"]["b"], full["names"]["b"])
    np.testing.assert_allclose(sub["scores"]["b"], full["scores"]["b"])


def test_unlabelled_cells_stay_in_rest(adata):
    """As in Scanpy, cells without a label are never tested but remain in "rest"."""
    sc = pytest.importorskip("scanpy")
    labels = adata.obs["grp"].astype(object)
    labels.iloc[:30] = np.nan
    adata.obs["grp"] = labels.astype("category")
    _, ref = _scanpy_reference(adata)
    scbix.tl.rank_genes_groups(adata, "grp")
    want = sc.get.rank_genes_groups_df(ref, "b").set_index("names")
    got = sc.get.rank_genes_groups_df(adata, "b").set_index("names").loc[want.index]
    np.testing.assert_allclose(got["scores"], want["scores"], atol=SCORE_ATOL)


def test_unsorted_csc_matches_sorted(adata):
    """Unsorted CSC indices give the same bits as sorted ones, and stay untouched.

    `_counts` returns a sorted copy; the fold-change sums follow index order,
    so this guards that the binding never sees unsorted buffers.
    """
    csc = adata.layers["counts"].tocsc()
    rng = np.random.default_rng(0)
    data, indices = csc.data.copy(), csc.indices.copy()
    for lo, hi in zip(csc.indptr[:-1], csc.indptr[1:], strict=True):
        perm = rng.permutation(hi - lo)
        data[lo:hi], indices[lo:hi] = data[lo:hi][perm], indices[lo:hi][perm]
    shuffled = sparse.csc_matrix((data, indices, csc.indptr.copy()), shape=csc.shape)
    assert not shuffled.has_sorted_indices

    adata.layers["counts"] = csc
    scbix.tl.rank_genes_groups(adata, "grp", key_added="sorted")
    adata.layers["counts"] = shuffled
    scbix.tl.rank_genes_groups(adata, "grp", key_added="shuffled")
    np.testing.assert_array_equal(shuffled.indices, indices)
    for field in ("names", "scores", "pvals", "pvals_adj", "logfoldchanges"):
        want, got = adata.uns["sorted"][field], adata.uns["shuffled"][field]
        for group in want.dtype.names:
            assert want[group].tobytes() == got[group].tobytes(), (field, group)


def test_zero_genes_and_copy(adata):
    """All-zero genes are kept with score 0 and p = 1; `copy` leaves the input alone."""
    out = scbix.tl.rank_genes_groups(adata, "grp", copy=True)
    assert out is not None
    assert "rank_genes_groups" not in adata.uns
    res = out.uns["rank_genes_groups"]
    zero = np.isin(res["names"]["a"], [f"G{i}" for i in range(115, 120)])
    assert zero.sum() == 5
    for field, value in [("scores", 0.0), ("pvals", 1.0), ("pvals_adj", 1.0)]:
        np.testing.assert_array_equal(res[field]["a"][zero], value)


def test_min_proportion_masks_genes(adata):
    """Filtered genes lose their test but keep their expression fractions."""
    scbix.tl.rank_genes_groups(adata, "grp", min_proportion=0.5, pts=True)
    res = adata.uns["rank_genes_groups"]
    assert np.isnan(res["pvals"]["a"]).any()
    full = scbix.tl.rank_genes_groups(adata, "grp", pts=True, copy=True)
    assert full is not None
    for name in ("pts", "pts_rest"):
        pd.testing.assert_frame_equal(res[name], full.uns["rank_genes_groups"][name])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"groupby": "missing"}, "not found"),
        ({"groups": ["zzz"]}, "not categories"),
        ({"reference": "zzz"}, "not categories"),
        ({"n_genes": 0}, "n_genes"),
        ({"min_proportion": 2.0}, "min_proportion"),
    ],
)
def test_invalid_arguments(adata, kwargs, message):
    kwargs = {"groupby": "grp", **kwargs}
    with pytest.raises(ValueError, match=message):
        scbix.tl.rank_genes_groups(adata, **kwargs)  # ty: ignore[invalid-argument-type]


def test_singleton_rest_rejected(adata):
    """A group of all cells but one has no rest to test against."""
    adata.obs["grp"] = pd.Categorical(
        ["solo"] + ["x"] * (adata.n_obs - 1), categories=["solo", "x"]
    )
    with pytest.raises(ValueError, match="rest of x"):
        scbix.tl.rank_genes_groups(adata, "grp", groups=["x"])


def test_non_contiguous_buffers(adata):
    """Strided canonical buffers are copied, not rejected."""
    source = adata.layers["counts"]
    strided = sparse.csr_matrix(
        (
            np.repeat(source.data, 2)[::2],
            np.repeat(source.indices, 2)[::2],
            np.repeat(source.indptr, 2)[::2],
        ),
        shape=source.shape,
    )
    assert strided.has_canonical_format
    assert not strided.data.flags.c_contiguous
    adata.layers["strided"] = strided
    scbix.tl.rank_genes_groups(adata, "grp", key_added="contiguous")
    scbix.tl.rank_genes_groups(adata, "grp", layer="strided", key_added="strided")
    for field in ("names", "scores", "pvals", "logfoldchanges"):
        np.testing.assert_array_equal(
            adata.uns["strided"][field], adata.uns["contiguous"][field]
        )
    scbix.tl.find_specific_markers(adata, "grp", layer="strided")


def test_singleton_group_rejected(adata):
    adata.obs["grp"] = pd.Categorical(
        ["solo"] + ["x"] * (adata.n_obs - 1), categories=["solo", "x"]
    )
    with pytest.raises(ValueError, match="at least 2 cells"):
        scbix.tl.rank_genes_groups(adata, "grp")


@pytest.mark.parametrize("fmt", [sparse.csr_matrix, np.asarray])
def test_rejects_log_normalised_input(adata, fmt):
    """Non-integer values are rejected, on sparse and dense input alike."""
    lognorm = np.log1p(adata.layers["counts"].toarray() / 3.0)
    adata.layers["counts"] = fmt(lognorm)
    with pytest.raises(ValueError, match="select the raw counts layer"):
        scbix.tl.rank_genes_groups(adata, "grp")


@pytest.mark.parametrize("reference", ["rest", "a"])
@pytest.mark.parametrize("min_proportion", [0.0, 0.3])
def test_layouts_give_identical_results(adata, reference, min_proportion):
    """CSR and CSC counts give the same value in every stored field."""
    out = {}
    for fmt in ("csr", "csc"):
        adata.layers["counts"] = adata.layers["counts"].asformat(fmt)
        scbix.tl.rank_genes_groups(
            adata, "grp", reference=reference, min_proportion=min_proportion, pts=True
        )
        out[fmt] = adata.uns["rank_genes_groups"]
    for field in ("names", "scores", "pvals", "pvals_adj", "logfoldchanges"):
        for group in out["csr"][field].dtype.names:
            np.testing.assert_array_equal(
                out["csr"][field][group], out["csc"][field][group]
            )
    for field in ("pts", "pts_rest"):
        pd.testing.assert_frame_equal(out["csr"][field], out["csc"][field])


def test_stored_zeros_do_not_count_as_expressed(adata):
    """An explicitly stored zero gives what an implicit one gives."""
    plain = scbix.tl.rank_genes_groups(adata, "grp", pts=True, copy=True)
    for fmt in ("csr", "csc"):
        dense = adata.layers["counts"].toarray()
        stored = sparse.csr_matrix(dense + 1.0)
        stored.data -= 1.0
        adata.layers["counts"] = stored.asformat(fmt)
        scbix.tl.rank_genes_groups(adata, "grp", pts=True)
        want, got = plain.uns["rank_genes_groups"], adata.uns["rank_genes_groups"]
        for group in want["scores"].dtype.names:
            np.testing.assert_array_equal(got["pvals"][group], want["pvals"][group])
        pd.testing.assert_frame_equal(got["pts"], want["pts"])


_LFC_SCRIPT = """
import sys

import os
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scbix

out = sys.argv[1]
rng = np.random.default_rng(1)
n, g = 9000, 200
labels = rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2])
counts = rng.poisson(rng.gamma(1.0, 0.7, g)[None, :] * np.ones((n, 1)))
counts[:, -5:] = 0
variants = {
    "csr": sparse.csr_matrix(counts),
    "csc": sparse.csc_matrix(counts),
}
for reference in ("rest", "a"):
    for name, matrix in variants.items():
        a = ad.AnnData(sparse.csr_matrix(counts))
        a.obs["grp"] = pd.Categorical(labels)
        a.var_names = [f"G{i}" for i in range(g)]
        a.layers["counts"] = matrix
        scbix.tl.rank_genes_groups(a, "grp", reference=reference)
        res = a.uns["rank_genes_groups"]["logfoldchanges"]
        table = np.stack([res[k] for k in res.dtype.names])
        np.save(f"{out}_{reference}_{name}.npy", table)
"""


def test_logfoldchanges_bit_identical_across_threads_and_layouts(tmp_path):
    """The fold change does not depend on the thread count or the sparse layout."""
    for threads in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": threads}
        subprocess.run(
            [sys.executable, "-c", _LFC_SCRIPT, str(tmp_path / f"t{threads}")],
            env=env,
            check=True,
            timeout=600,
        )
    for reference in ("rest", "a"):
        base = (tmp_path / f"t1_{reference}_csr.npy").read_bytes()
        for threads in ("1", "4"):
            for name in ("csr", "csc"):
                path = tmp_path / f"t{threads}_{reference}_{name}.npy"
                assert path.read_bytes() == base, (threads, reference, name)


#########################
# find_specific_markers #
#########################


@pytest.mark.parametrize("tie_correct", [True, False])
def test_specific_markers_match_rank_genes_groups(adata, tie_correct):
    """Each pair of groups gives what `rank_genes_groups` gives for that pair."""
    sc = pytest.importorskip("scanpy")
    scbix.tl.find_specific_markers(
        adata,
        "grp",
        alternative="twosided",
        tie_correct=tie_correct,
        min_proportion=0.0,
        per_comparison=True,
    )
    pairs = adata.uns["specific_markers"]["per_comparison"]
    assert len(pairs) == 6 * adata.n_vars
    for rival in ["a", "b", "c"]:
        scbix.tl.rank_genes_groups(
            adata, "grp", reference=rival, tie_correct=tie_correct, pts=True
        )
        for group in {"a", "b", "c"} - {rival}:
            want = sc.get.rank_genes_groups_df(adata, group).set_index("names")
            got = pairs[(pairs["group"] == group) & (pairs["rival"] == rival)]
            got = got.set_index("names").loc[want.index]
            for col in ["scores", "pvals", "pvals_adj", "logfoldchanges"]:
                np.testing.assert_allclose(got[col], want[col], rtol=1e-6, atol=1e-12)
            pts = adata.uns["rank_genes_groups"]["pts"].loc[want.index]
            np.testing.assert_array_equal(got["pts"], pts[group])


@pytest.mark.parametrize("alternative", ["greater", "less", "twosided"])
def test_specific_markers_match_scipy(adata, alternative):
    """AUROC and p-values agree with scipy on the layer the engine ranks."""
    stats = pytest.importorskip("scipy.stats")
    counts = adata.layers["counts"].toarray().astype(np.float64)
    lognorm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    lognorm = lognorm.astype(np.float32).astype(np.float64)
    labels = adata.obs["grp"].to_numpy()
    scbix.tl.find_specific_markers(
        adata, "grp", alternative=alternative, per_comparison=True
    )
    pairs = adata.uns["specific_markers"]["per_comparison"]
    for (group, rival), got in pairs.groupby(["group", "rival"], observed=True):
        genes = adata.var_names.get_indexer(got["names"])
        x, y = lognorm[labels == group][:, genes], lognorm[labels == rival][:, genes]
        want = stats.mannwhitneyu(
            x,
            y,
            method="asymptotic",
            use_continuity=False,
            alternative="two-sided" if alternative == "twosided" else alternative,
        )
        auroc = want.statistic / (len(x) * len(y))
        np.testing.assert_allclose(got["auroc"], auroc, atol=1e-6)
        np.testing.assert_allclose(got["pvals"], want.pvalue, rtol=1e-5)


def test_specific_markers_summary(adata):
    """The summary reduces the per-comparison table over the rivals."""
    scbix.tl.find_specific_markers(adata, "grp", per_comparison=True)
    res = adata.uns["specific_markers"]
    pairs = res["per_comparison"]
    for group, got in res["summary"].groupby("group", observed=True):
        got = got.set_index("names")
        own = pairs[pairs["group"] == group]
        auroc = own.pivot(index="names", columns="rival", values="auroc")
        auroc = auroc.dropna(axis=1, how="all").loc[got.index]
        pvals = own.pivot(index="names", columns="rival", values="pvals")
        pvals = pvals.dropna(axis=1, how="all").loc[got.index]
        assert auroc.shape[1] == 2
        for stat in ["median", "min", "mean", "max"]:
            np.testing.assert_allclose(
                got[f"{stat}_auroc"], auroc.agg(stat, axis=1), atol=1e-6
            )
        assert (got["worst_rival"].astype(str) == auroc.idxmin(axis=1)).all()
        ranks = auroc.rank(ascending=False, method="min")
        np.testing.assert_array_equal(got["min_rank"], ranks.min(axis=1))
        np.testing.assert_array_equal(got["max_p"], pvals.max(axis=1))
        simes = np.minimum(2 * pvals.min(axis=1), pvals.max(axis=1))
        np.testing.assert_allclose(got["simes_p"], simes)


def test_specific_markers_find_the_planted_block(adata):
    scbix.tl.find_specific_markers(adata, "grp")
    res = adata.uns["specific_markers"]
    assert "per_comparison" not in res
    b = res["summary"][res["summary"]["group"] == "b"]
    top = b.nlargest(5, "min_auroc")["names"].astype(str)
    assert set(top) <= {f"G{i}" for i in range(20)}


@pytest.mark.parametrize("fmt", [sparse.csc_matrix, np.asarray, None])
def test_specific_markers_do_not_depend_on_layout(adata, fmt):
    """CSC, dense and `low_memory` CSR give the CSR result."""
    scbix.tl.find_specific_markers(adata, "grp", per_comparison=True, key_added="csr")
    if fmt is not None:
        adata.layers["counts"] = fmt(adata.layers["counts"].toarray())
    scbix.tl.find_specific_markers(
        adata, "grp", per_comparison=True, low_memory=fmt is None
    )
    for table in ["summary", "per_comparison"]:
        pd.testing.assert_frame_equal(
            adata.uns["csr"][table], adata.uns["specific_markers"][table]
        )


def test_specific_markers_groups_and_missing_labels(adata):
    """`groups` only subsets the output; unlabelled cells and categories drop out."""
    labels = adata.obs["grp"].astype(object)
    labels.iloc[:30] = np.nan
    adata.obs["grp"] = pd.Categorical(labels, categories=["a", "b", "c", "unused"])
    labelled = adata[30:].copy()
    scbix.tl.find_specific_markers(labelled, "grp")
    full = labelled.uns["specific_markers"]["summary"]
    scbix.tl.find_specific_markers(adata, "grp", groups=["c"])
    got = adata.uns["specific_markers"]["summary"]
    pd.testing.assert_frame_equal(
        got, full[full["group"] == "c"].reset_index(drop=True)
    )


def test_specific_markers_copy_and_h5ad(adata, tmp_path):
    out = scbix.tl.find_specific_markers(adata, "grp", per_comparison=True, copy=True)
    assert out is not None
    assert "specific_markers" not in adata.uns
    out.write_h5ad(tmp_path / "a.h5ad")
    back = ad.read_h5ad(tmp_path / "a.h5ad").uns["specific_markers"]
    for table in ["summary", "per_comparison"]:
        pd.testing.assert_frame_equal(
            back[table], out.uns["specific_markers"][table], check_index_type=False
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"groupby": "missing"}, "not found"),
        ({"groupby": "one"}, "two categories"),
        ({"groupby": "solo"}, "at least 2 cells"),
        ({"groups": ["zzz"]}, "not categories"),
        ({"groups": []}, "at least one group"),
        ({"min_proportion": 2.0}, "min_proportion"),
        ({"layer": "spread", "min_proportion": 1.0}, "no gene passes"),
    ],
)
def test_specific_markers_invalid_arguments(adata, kwargs, message):
    adata.obs["one"] = "x"
    adata.obs["solo"] = ["s"] + ["x", "y"] * 449 + ["x"]
    # One count per cell, spread over the genes: none is in every cell of a group.
    adata.layers["spread"] = sparse.csr_matrix(
        (np.ones(900), np.arange(900) % adata.n_vars, np.arange(901)), adata.shape
    )
    kwargs = {"groupby": "grp", **kwargs}
    with pytest.raises(ValueError, match=message):
        scbix.tl.find_specific_markers(adata, **kwargs)
    assert "specific_markers" not in adata.uns
