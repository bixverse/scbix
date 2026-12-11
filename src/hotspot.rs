//! Python entry points for Bixverse Hotspot.
//!
//! Borrows the compressed sparse counts Python hands over; `InMemoryCounts`
//! validates them. The neighbour graph arrives as dense `(cells, k)` arrays and
//! is split into the per-cell lists `Hotspot::new` takes.

use bixverse_sc::sc_analysis::hotspot::{HotSpotParams, Hotspot, hotspot_gene_clusters};
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use faer::{Mat, MatRef};
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Library size the derived norm layer scales to. Hotspot models raw counts and
/// reads only library sizes, so this matches the Bixverse ingest default and
/// does not affect the results.
const STORE_TARGET: f32 = 10_000.0;

/// Per-cell neighbour indices and their distances.
type Graph = (Vec<Vec<usize>>, Vec<Vec<f32>>);

/////////////
// Helpers //
/////////////

/// Neighbour graph as per-cell lists.
///
/// ### Params
///
/// * `indices` - `(cells, k)` neighbour indices, self excluded
/// * `distances` - `(cells, k)` matching distances, ascending per row
///
/// ### Returns
///
/// `(neighbours, distances)`, one list per cell.
fn graph_lists(
    indices: &PyReadonlyArray2<'_, u32>,
    distances: &PyReadonlyArray2<'_, f32>,
) -> PyResult<Graph> {
    let k = indices.shape()[1];
    let idx = indices
        .as_slice()?
        .chunks(k)
        .map(|row| row.iter().map(|&i| i as usize).collect())
        .collect();
    let dist = distances
        .as_slice()?
        .chunks(k)
        .map(<[f32]>::to_vec)
        .collect();
    Ok((idx, dist))
}

/// Offsets along the compressed axis as `usize`.
///
/// ### Params
///
/// * `indptr` - Run offsets
///
/// ### Returns
///
/// The offsets, or an error for a negative one.
fn offsets(indptr: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    indptr
        .as_slice()?
        .iter()
        .map(|&p| usize::try_from(p))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PyValueError::new_err("invalid sparse offset"))
}

/// Gene by gene matrix as a NumPy-ready array.
///
/// ### Params
///
/// * `mat` - Square upstream matrix
///
/// ### Returns
///
/// The matrix widened to `f64`.
fn wide(mat: &Mat<f32>) -> Array2<f64> {
    Array2::from_shape_fn((mat.nrows(), mat.ncols()), |(i, j)| f64::from(mat[(i, j)]))
}

//////////////
// Bindings //
//////////////

/// Hotspot autocorrelation per gene.
///
/// ### Params
///
/// * `data` - Stored raw counts
/// * `indices` - Minor-axis index of each stored count
/// * `indptr` - Run offsets along the compressed axis
/// * `shape` - `(cells, genes)`
/// * `is_csr` - `true` for CSR (one run per cell), `false` for CSC
/// * `knn_indices` - C-contiguous `(cells, k)` neighbours, self excluded
/// * `knn_dist` - C-contiguous `(cells, k)` distances, ascending per row
/// * `params` - Flat `HotSpotParams` mapping
/// * `genes` - Genes to analyse
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// Dict with `gene_idx`, `gearys_c`, `z_score`, `pval` and `fdr`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hotspot_autocor<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    knn_indices: PyReadonlyArray2<'py, u32>,
    knn_dist: PyReadonlyArray2<'py, f32>,
    params: &Bound<'py, PyDict>,
    genes: PyReadonlyArray1<'py, u32>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: HotSpotParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid Hotspot parameters: {err}")))?;
    let (neighbours, distances) = graph_lists(&knn_indices, &knn_dist)?;
    let indptr = offsets(&indptr)?;
    let genes: Vec<usize> = genes.as_slice()?.iter().map(|&g| g as usize).collect();
    let values = data.as_slice()?;
    let indices = indices.as_slice()?;
    let res = py
        .detach(|| {
            let matrix = InMemoryCounts::new(
                values,
                indices,
                indptr,
                is_csr,
                shape,
                NormLayer::Derived {
                    target_size: STORE_TARGET,
                },
                None,
            )
            .map_err(|err| err.to_string())?;
            let (gene_reader, cell_reader) = (matrix.genes(), matrix.cells());
            let cells: Vec<usize> = (0..shape.0).collect();
            let mut hs = Hotspot::new(
                &gene_reader,
                &cell_reader,
                &cells,
                &neighbours,
                &distances,
                Some(params.graph_params),
            )
            .map_err(|err| err.to_string())?;
            hs.compute_all_genes(&genes, &params.model, params.normalise, verbose)
                .map_err(|err| err.to_string())
        })
        .map_err(PyValueError::new_err)?;

    let gene_idx: Vec<u32> = res.gene_idx.iter().map(|&g| g as u32).collect();
    let out = PyDict::new(py);
    out.set_item("gene_idx", gene_idx.into_pyarray(py))?;
    out.set_item("gearys_c", res.c.into_pyarray(py))?;
    out.set_item("z_score", res.z.into_pyarray(py))?;
    out.set_item("pval", res.pval.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    Ok(out)
}

/// Hotspot pairwise local correlations between genes.
///
/// ### Params
///
/// As [hotspot_autocor]; `genes` sets the row and column order of the output.
///
/// ### Returns
///
/// Dict with `cor` and `z`, `(genes, genes)` `float64`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hotspot_gene_cor<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    knn_indices: PyReadonlyArray2<'py, u32>,
    knn_dist: PyReadonlyArray2<'py, f32>,
    params: &Bound<'py, PyDict>,
    genes: PyReadonlyArray1<'py, u32>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: HotSpotParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid Hotspot parameters: {err}")))?;
    let (neighbours, distances) = graph_lists(&knn_indices, &knn_dist)?;
    let indptr = offsets(&indptr)?;
    let genes: Vec<usize> = genes.as_slice()?.iter().map(|&g| g as usize).collect();
    let values = data.as_slice()?;
    let indices = indices.as_slice()?;
    let res = py
        .detach(|| {
            let matrix = InMemoryCounts::new(
                values,
                indices,
                indptr,
                is_csr,
                shape,
                NormLayer::Derived {
                    target_size: STORE_TARGET,
                },
                None,
            )
            .map_err(|err| err.to_string())?;
            let (gene_reader, cell_reader) = (matrix.genes(), matrix.cells());
            let cells: Vec<usize> = (0..shape.0).collect();
            let mut hs = Hotspot::new(
                &gene_reader,
                &cell_reader,
                &cells,
                &neighbours,
                &distances,
                Some(params.graph_params),
            )
            .map_err(|err| err.to_string())?;
            hs.compute_gene_cor(&genes, &params.model, verbose)
                .map_err(|err| err.to_string())
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("cor", wide(&res.cor).into_pyarray(py))?;
    out.set_item("z", wide(&res.z_scores).into_pyarray(py))?;
    Ok(out)
}

/// Hotspot gene modules from the pair Z-scores.
///
/// ### Params
///
/// * `z` - C-contiguous square `(genes, genes)` Z-scores
/// * `fdr_threshold` - BH level at which a pair counts as significant
/// * `min_size` - Minimum genes per module
///
/// ### Returns
///
/// One `float64` module label per gene, `NaN` for an unassigned gene.
#[pyfunction]
pub(crate) fn hotspot_modules<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    fdr_threshold: f64,
    min_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let n = z.shape()[0];
    if z.shape()[1] != n {
        return Err(PyValueError::new_err("z must be square"));
    }
    let mat = MatRef::from_row_major_slice(z.as_slice()?, n, n);
    let labels = py.detach(|| hotspot_gene_clusters(mat, fdr_threshold, min_size));
    Ok(labels.into_pyarray(py).into_any())
}
