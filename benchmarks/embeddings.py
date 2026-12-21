"""Compare scanpy and scbix UMAP and t-SNE. See docs/benchmarks/embeddings.md.

Run as a module from the repository root (`python -m benchmarks.embeddings`).
Every method runs on the same dense embedding and, for UMAP, the same
`sc.pp.neighbors` graph. Each timed run is a fresh process.
"""

import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import click
import numpy as np
from anndata import AnnData
from numpy.typing import NDArray
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

from benchmarks._common import RESULTS, append, machine_info, worker
from benchmarks.knn import embedding, peak_process_rss_mib

OUTPUT = RESULTS / "embeddings.jsonl"
METHODS = ("scanpy_umap", "scbix_umap", "scanpy_tsne", "scbix_tsne")
WARMUP_CELLS = 512


def prepare(x: NDArray[np.float32], method: str, k: int, seed: int) -> AnnData:
    """Wrap the embedding as `obsm["X_pca"]`, with a kNN graph for UMAP."""
    import scanpy as sc

    adata = AnnData(shape=(len(x), 0), obsm={"X_pca": x})
    if method.endswith("umap"):
        sc.pp.neighbors(adata, n_neighbors=k, use_rep="X_pca", rng=seed)  # ty: ignore[unknown-argument]
    return adata


def embed(adata: AnnData, method: str, seed: int, threads: int) -> str:
    """Run one method in place and return the `obsm` key it wrote."""
    import scanpy as sc

    import scbix as sb

    match method:
        case "scanpy_umap":
            sc.tl.umap(adata, rng=seed)
        case "scbix_umap":
            sb.tl.umap(adata, seed=seed)
        case "scanpy_tsne":
            sc.tl.tsne(adata, n_jobs=threads, rng=seed)
        case "scbix_tsne":
            sb.tl.tsne(adata, seed=seed)
        case _:
            raise ValueError(method)
    return "X_umap" if method.endswith("umap") else "X_tsne"


def quality(
    x: NDArray[np.float32], y: NDArray[np.float32], k: int, sample: int, seed: int
) -> dict[str, Any]:
    """Trustworthiness and kNN preservation on a seeded subsample of cells."""
    rows = np.sort(
        np.random.default_rng(seed).choice(len(x), min(sample, len(x)), replace=False)
    )
    high, low = x[rows], y[rows]

    def neighbours(values: NDArray[np.float32]) -> NDArray[np.intp]:
        index = NearestNeighbors(n_neighbors=k + 1).fit(values)
        return index.kneighbors(return_distance=False)[:, 1:]

    kept = (neighbours(high)[:, :, None] == neighbours(low)[:, None, :]).any(axis=2)
    return {
        "quality_sample": len(rows),
        "quality_k": k,
        "trustworthiness": float(trustworthiness(high, low, n_neighbors=k)),
        "knn_preservation": float(kept.mean()),
    }


def measure(args: SimpleNamespace) -> dict[str, Any]:
    """Warm up, time one embedding, then score it."""
    x = embedding(args)
    started = perf_counter()
    warmup = prepare(x[:WARMUP_CELLS], args.method, args.k, args.seed)
    embed(warmup, args.method, args.seed, args.threads)
    warmup_seconds = perf_counter() - started
    adata = prepare(x, args.method, args.k, args.seed)
    rss_baseline = peak_process_rss_mib()
    started = perf_counter()
    key = embed(adata, args.method, args.seed, args.threads)
    seconds = perf_counter() - started
    peak = peak_process_rss_mib()
    return {
        "time_s": seconds,
        "warmup_s": warmup_seconds,
        "peak_rss_mib": peak,
        "peak_rss_baseline_mib": rss_baseline,
        "peak_rss_incremental_mib": peak - rss_baseline,
        "dimensions": x.shape[1],
        "embedding_sha256": hashlib.sha256(memoryview(x)).hexdigest(),
        **quality(x, np.asarray(adata.obsm[key]), args.k, args.sample, args.seed),
    }


def data_options(function: Any) -> Any:
    """Options that define the input embedding, shared by `run` and the worker."""
    for option in (
        click.option("--k", type=click.IntRange(min=2), default=15, show_default=True),
        click.option("--seed", type=int, default=42, show_default=True),
        click.option("--use-rep", default="X_pca", show_default=True),
        click.option("--input", "input_path", type=click.Path(path_type=Path)),
        click.option("--synthetic", is_flag=True),
    ):
        function = option(function)
    return function


@click.group()
def main() -> None:
    """Embedding time, peak RSS and quality for scanpy versus scbix."""


@main.command("worker", hidden=True)
@click.argument("method", type=click.Choice(METHODS))
@click.argument("cells", type=int)
@click.option("--threads", type=int, required=True)
@click.option("--sample", type=int, required=True)
@data_options
def worker_task(
    method: str,
    cells: int,
    threads: int,
    sample: int,
    k: int,
    seed: int,
    use_rep: str,
    input_path: Path | None,
    synthetic: bool,
) -> None:
    """Measure one run in this process and print a JSON line."""
    args = SimpleNamespace(
        method=method,
        cells=cells,
        threads=threads,
        sample=sample,
        k=k,
        seed=seed,
        use_rep=use_rep,
        input=input_path,
        synthetic=synthetic,
    )
    click.echo(json.dumps(measure(args)))


@main.command()
@click.option(
    "--method",
    "methods",
    type=click.Choice(METHODS),
    multiple=True,
    default=METHODS,
    help="Methods to run, default all",
)
@click.option(
    "--cells",
    "sizes",
    type=click.IntRange(min=WARMUP_CELLS),
    multiple=True,
    default=(2700,),
    show_default=True,
    help="Cells per run, repeat for a series",
)
@click.option("--threads", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--repeat", type=click.IntRange(min=1), default=3, show_default=True)
@click.option("--sample", type=click.IntRange(min=100), default=5000, show_default=True)
@click.option(
    "--output", type=click.Path(path_type=Path), default=OUTPUT, show_default=True
)
@data_options
def run(
    methods: tuple[str, ...],
    sizes: tuple[int, ...],
    threads: int,
    repeat: int,
    sample: int,
    output: Path,
    k: int,
    seed: int,
    use_rep: str,
    input_path: Path | None,
    synthetic: bool,
) -> None:
    """Run every method at every size, one fresh process per run."""
    if input_path is not None and synthetic:
        raise click.UsageError("Choose either --input or --synthetic")
    machine = machine_info()
    env = {name: str(threads) for name in machine["threads_env"]}
    dataset = "synthetic" if synthetic else input_path.stem if input_path else "pbmc3k"
    for cells in sizes:
        timings: dict[str, list[float]] = {method: [] for method in methods}
        for repetition in range(repeat):
            for method in methods:
                args = [method, str(cells), "--threads", str(threads)]
                args += ["--sample", str(sample), "--k", str(k), "--seed", str(seed)]
                args += ["--use-rep", use_rep]
                if input_path is not None:
                    args += ["--input", str(input_path)]
                if synthetic:
                    args.append("--synthetic")
                record: dict[str, Any] = {
                    "dataset": dataset,
                    "method": method,
                    "tool": method.split("_")[0],
                    "algorithm": method.split("_")[1],
                    "cells": cells,
                    "k": k,
                    "threads": threads,
                    "seed": seed,
                    "repeat": repetition,
                    "machine": machine,
                }
                try:
                    record |= worker("benchmarks.embeddings", args, env)
                    timings[method].append(record["time_s"])
                except RuntimeError as error:
                    record["error"] = str(error)
                append(output, record)
        for method, values in timings.items():
            if values:
                click.echo(f"{dataset} {cells} {method}: median {median(values):.3f} s")


if __name__ == "__main__":
    main()
