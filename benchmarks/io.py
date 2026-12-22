"""Compare scbix readers with the anndata and scanpy ones. See docs/benchmarks/io.md.

Run as a module from the repository root (`python -m benchmarks.io`): this file
would shadow the standard library `io` if its directory were on `sys.path`.
Each timed read runs in a fresh process.
"""

import gzip
import json
import shutil
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import anndata as ad
import click
import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse

from benchmarks._common import RESULTS, append, machine_info, worker
from benchmarks.knn import peak_process_rss_mib

OUTPUT = RESULTS / "io.jsonl"

# case -> (path in the dataset directory, scbix reader, baseline module and reader)
CASES = {
    "h5ad": ("data.h5ad", "read_h5ad", "anndata", "read_h5ad"),
    "zarr": ("data.zarr", "read_zarr", "anndata", "read_zarr"),
    "mtx": ("mtx/matrix.mtx", "read_mtx", "scanpy", "read_mtx"),
    "mtx_gz": ("mtx_gz/matrix.mtx.gz", "read_mtx", "scanpy", "read_mtx"),
    "10x_mtx": ("mtx", "read_10x_mtx", "scanpy", "read_10x_mtx"),
    "10x_mtx_gz": ("mtx_gz", "read_10x_mtx", "scanpy", "read_10x_mtx"),
}
IMPLEMENTATIONS = ("baseline", "scbix")
STAGED = ("h5ad", "zarr")


def reader(implementation: str, case: str) -> Any:
    """Import and return one reader function."""
    _, scbix_name, module, baseline_name = CASES[case]
    if implementation == "scbix":
        read = getattr(import_module("scbix.io"), scbix_name)
    else:
        read = getattr(import_module(module), baseline_name)
    # Both 10x readers expect gzipped files unless told otherwise.
    return partial(read, compressed=False) if case == "10x_mtx" else read


def timed_read(implementation: str, case: str, path: Path) -> dict[str, Any]:
    """Read once and report wall time and process high-water RSS."""
    read = reader(implementation, case)
    rss_baseline = peak_process_rss_mib()
    started = perf_counter()
    adata = read(path)
    seconds = perf_counter() - started
    peak = peak_process_rss_mib()
    return {
        "load_s": seconds,
        "peak_rss_mib": peak,
        "peak_rss_baseline_mib": rss_baseline,
        "peak_rss_incremental_mib": peak - rss_baseline,
        "shape": list(adata.shape),
        "nnz": int(adata.X.nnz) if sparse.issparse(adata.X) else None,
    }


def staged_read(path: Path) -> dict[str, float]:
    """Time `anndata.io.read_elem` per top-level element of an h5ad or zarr store."""
    from anndata.io import read_elem

    if path.suffix == ".zarr":
        import zarr

        handle = zarr.open(path, mode="r")
    else:
        import h5py

        handle = h5py.File(path, "r")
    seconds = dict.fromkeys(("X", "obs", "var", "rest"), 0.0)
    for key in list(handle.keys()):
        started = perf_counter()
        read_elem(handle[key])
        seconds[key if key in seconds else "rest"] += perf_counter() - started
    return {f"{key}_s": value for key, value in seconds.items()}


def compare(left: ad.AnnData, right: ad.AnnData) -> list[str]:
    """List the differences between two AnnData objects that matter for a reader."""
    if left.shape != right.shape:
        return [f"shape {left.shape} != {right.shape}"]
    problems = []
    x, y = (sparse.csr_matrix(a.X) for a in (left, right))
    x.sort_indices()
    y.sort_indices()
    if x.nnz != y.nnz:
        problems.append(f"nnz {x.nnz} != {y.nnz}")
    elif not (
        np.array_equal(x.indptr, y.indptr)
        and np.array_equal(x.indices, y.indices)
        and np.allclose(x.data, y.data)
    ):
        problems.append("X differs")
    for axis in ("obs", "var"):
        a, b = getattr(left, axis), getattr(right, axis)
        try:
            pd.testing.assert_frame_equal(
                a, b, check_dtype=False, check_categorical=False
            )
        except AssertionError as error:
            problems.append(f"{axis}: {str(error).splitlines()[0]}")
    return problems


def synthetic_counts(
    n_cells: int, n_genes: int, density: float, seed: int
) -> sparse.csr_matrix:
    """Draw a sparse int32 count matrix with about `density` non-zeros."""
    rng = np.random.default_rng(seed)
    flat = np.unique(
        rng.integers(0, n_cells * n_genes, size=round(n_cells * n_genes * density))
    )
    indptr = np.concatenate(
        ([0], np.cumsum(np.bincount(flat // n_genes, minlength=n_cells)))
    )
    data = rng.geometric(0.4, size=len(flat)).astype(np.int32)
    return sparse.csr_matrix(
        (data, (flat % n_genes).astype(np.int32), indptr), shape=(n_cells, n_genes)
    )


def write_mtx(directory: Path, adata: ad.AnnData, counts: sparse.csr_matrix) -> None:
    """Write a 10x style directory, genes x cells, plain and gzipped."""
    directory.mkdir(parents=True)
    sio.mmwrite(directory / "matrix.mtx", counts.T.tocoo(), field="integer")
    adata.obs_names.to_series().to_csv(
        directory / "barcodes.tsv", index=False, header=False
    )
    features = pd.DataFrame(
        {
            "id": adata.var["gene_ids"],
            "name": adata.var_names,
            "type": adata.var["feature_types"],
        }
    )
    features.to_csv(directory / "features.tsv", sep="\t", index=False, header=False)
    gz = directory.with_name(directory.name + "_gz")
    gz.mkdir()
    for source in directory.iterdir():
        with (
            source.open("rb") as handle,
            gzip.open(gz / f"{source.name}.gz", "wb") as out,
        ):
            shutil.copyfileobj(handle, out)


@click.group()
def main() -> None:
    """Load time, peak RSS and equality of the scbix readers."""


@main.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option(
    "--n-cells", type=click.IntRange(min=1), default=100_000, show_default=True
)
@click.option(
    "--n-genes", type=click.IntRange(min=1), default=30_000, show_default=True
)
@click.option("--density", type=click.FloatRange(0, 1), default=0.05, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--compression",
    type=click.Choice(("gzip", "lzf", "none")),
    default="gzip",
    show_default=True,
    help="h5ad compression",
)
def generate(
    directory: Path,
    n_cells: int,
    n_genes: int,
    density: float,
    seed: int,
    compression: str,
) -> None:
    """Write a synthetic count dataset (h5ad, zarr, plain and gzipped mtx)."""
    if directory.exists():
        raise click.UsageError(f"{directory} exists")
    counts = synthetic_counts(n_cells, n_genes, density, seed)
    obs = pd.DataFrame(
        {"batch": pd.Categorical(np.arange(n_cells) % 4)},
        index=[f"CELL{i:08d}-1" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "gene_ids": [f"ENSG{i:011d}" for i in range(n_genes)],
            "feature_types": "Gene Expression",
        },
        index=[f"GENE{i}" for i in range(n_genes)],
    )
    adata = ad.AnnData(counts.astype(np.float32), obs=obs, var=var)
    directory.mkdir(parents=True)
    adata.write_h5ad(
        directory / "data.h5ad",
        compression=None if compression == "none" else compression,
    )
    adata.write_zarr(directory / "data.zarr")
    write_mtx(directory / "mtx", adata, counts)
    click.echo(f"wrote {directory}: {adata.shape}, nnz {counts.nnz}")


@main.command("worker", hidden=True)
@click.argument("task", type=click.Choice(("time", "stages")))
@click.argument("implementation")
@click.argument("case")
@click.argument("path", type=click.Path(path_type=Path))
def measure(task: str, implementation: str, case: str, path: Path) -> None:
    """Measure one read in this process and print a JSON line."""
    if task == "time":
        result = timed_read(implementation, case, path)
    else:
        result = staged_read(path)
    click.echo(json.dumps(result))


def selected(data: tuple[Path, ...], cases: tuple[str, ...]) -> list[tuple[Path, str]]:
    """Pair every dataset directory with the requested cases that exist in it."""
    return [
        (directory, case)
        for directory in data
        for case in cases
        if (directory / CASES[case][0]).exists()
    ]


def common_options(function: Any) -> Any:
    """Options shared by `run` and `check`."""
    function = click.option(
        "--case",
        "cases",
        type=click.Choice(tuple(CASES)),
        multiple=True,
        default=tuple(CASES),
        help="Reader cases to run, default all",
    )(function)
    return click.argument(
        "data", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
    )(function)


@main.command()
@common_options
@click.option("--repeat", type=click.IntRange(min=1), default=3, show_default=True)
@click.option(
    "--output", type=click.Path(path_type=Path), default=OUTPUT, show_default=True
)
def run(
    data: tuple[Path, ...], cases: tuple[str, ...], repeat: int, output: Path
) -> None:
    """Time every reader on each dataset directory, one fresh process per read."""
    machine = machine_info()
    for directory, case in selected(data, cases):
        path = directory / CASES[case][0]
        times: dict[str, list[float]] = {name: [] for name in IMPLEMENTATIONS}
        for repetition in range(repeat):
            for implementation in IMPLEMENTATIONS:
                record: dict[str, Any] = {
                    "kind": "timing",
                    "dataset": directory.name,
                    "case": case,
                    "implementation": implementation,
                    "reader": f"{CASES[case][2]}.{CASES[case][3]}"
                    if implementation == "baseline"
                    else f"scbix.io.{CASES[case][1]}",
                    "repeat": repetition,
                    "path": str(path),
                    "machine": machine,
                }
                try:
                    record |= worker(
                        "benchmarks.io", ["time", implementation, case, str(path)]
                    )
                    times[implementation].append(record["load_s"])
                except RuntimeError as error:
                    record["error"] = str(error)
                append(output, record)
        summary = ", ".join(
            f"{name} {median(values):.3f} s" for name, values in times.items() if values
        )
        click.echo(f"{directory.name} {case}: median {summary}")
        if case in STAGED:
            stages = worker("benchmarks.io", ["stages", "scbix", case, str(path)])
            append(
                output,
                {
                    "kind": "stages",
                    "dataset": directory.name,
                    "case": case,
                    **stages,
                    "machine": machine,
                },
            )


@main.command()
@common_options
@click.option(
    "--output", type=click.Path(path_type=Path), default=OUTPUT, show_default=True
)
def check(data: tuple[Path, ...], cases: tuple[str, ...], output: Path) -> None:
    """Compare each scbix reader with its baseline. Not a timing run."""
    machine = machine_info()
    failed = False
    for directory, case in selected(data, cases):
        path = directory / CASES[case][0]
        problems = compare(reader("baseline", case)(path), reader("scbix", case)(path))
        failed |= bool(problems)
        click.echo(f"{directory.name} {case}: {problems or 'ok'}")
        append(
            output,
            {
                "kind": "equality",
                "dataset": directory.name,
                "case": case,
                "equal": not problems,
                "problems": problems,
                "machine": machine,
            },
        )
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
