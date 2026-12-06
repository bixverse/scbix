import sys

import numpy as np
import pytest

import scbix as sb

CPU_ESTIMATORS = (
    "HnswIndex",
    "IvfIndex",
    "PipnnIndex",
    "NNDescentIndex",
    "ExhaustiveIndex",
)


@pytest.mark.parametrize("name", CPU_ESTIMATORS)
def test_knn_exports_the_ann_search_estimators(name: str) -> None:
    ann_search = pytest.importorskip("ann_search")
    index_type = getattr(sb.knn, name)
    assert index_type is getattr(ann_search, name)

    embedding = np.random.default_rng(42).normal(size=(30, 8)).astype(np.float32)
    index = index_type(n_neighbors=5).fit(embedding)
    distances, indices = index.kneighbors(embedding[:3])
    assert distances.shape == indices.shape == (3, 5)
    assert np.isfinite(distances).all()
    np.testing.assert_array_equal(indices[:, 0], np.arange(3))


def test_knn_missing_extra_has_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ann_search", None)

    with pytest.raises(ImportError, match=r"scbix\[knn\]"):
        _ = sb.knn.HnswIndex


@pytest.mark.parametrize("name", CPU_ESTIMATORS)
def test_index_is_a_scanpy_neighbors_transformer(name: str) -> None:
    pytest.importorskip("ann_search")
    sc = pytest.importorskip("scanpy")
    index_type = getattr(sb.knn, name)
    adata = sc.AnnData(np.random.default_rng(42).normal(size=(30, 8)))

    sc.pp.neighbors(adata, n_neighbors=5, transformer=index_type(n_neighbors=5))

    assert adata.obsp["distances"].shape == (30, 30)
    assert adata.obsp["connectivities"].shape == (30, 30)
