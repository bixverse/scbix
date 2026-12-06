"""Measure one kNN backend per process. See the nearest-neighbour vignette."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Any

import ann_search
import numpy as np
import scanpy as sc
from anndata import AnnData, read_h5ad
from numba import set_num_threads
from numpy.typing import NDArray
from pynndescent import PyNNDescentTransformer
from sklearn.neighbors import KNeighborsTransformer
from threadpoolctl import threadpool_limits

import scbix as sb

METHODS = (
    "pynndescent",
    "sklearn",
    "HnswIndex",
    "IvfIndex",
    "PipnnIndex",
    "NNDescentIndex",
    "ExhaustiveIndex",
    "CagraGpuIndex",
    "ExhaustiveGpuIndex",
    "IvfGpuIndex",
    "PipnnGpuIndex",
    "rapids-brute",
)


def embedding(args: argparse.Namespace) -> NDArray[np.float32]:
    """Prepare a shared dense, row-major representation before timing."""
    if args.synthetic:
        values = np.random.default_rng(args.seed).normal(size=(args.cells, 30))
    elif args.input:
        values = read_h5ad(args.input).obsm[args.use_rep]
    else:
        adata = sc.datasets.pbmc3k()
        adata.var_names_make_unique()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=2000)
        sc.pp.pca(adata, 30, rng=args.seed)  # ty: ignore[too-many-positional-arguments]
        values = adata.obsm["X_pca"]
    if len(values) < args.cells:
        raise ValueError(f"Requested {args.cells} cells from {len(values)} available")
    if len(values) > args.cells:
        rows = np.random.default_rng(args.seed).choice(
            len(values), args.cells, replace=False
        )
        values = values[np.sort(rows)]
    return np.ascontiguousarray(values, dtype=np.float32)


def estimator(args: argparse.Namespace, k: int) -> Any:
    """Return a fresh transformer with the shared metric and neighbour budget."""
    if args.method == "pynndescent":
        return PyNNDescentTransformer(
            n_neighbors=k,
            metric=args.metric,
            random_state=args.seed,
            n_jobs=args.threads,
        )
    if args.method == "sklearn":
        return KNeighborsTransformer(
            n_neighbors=k, metric=args.metric, algorithm="brute", n_jobs=args.threads
        )
    cls = getattr(sb.knn, args.method)
    kwargs = json.loads(args.params)
    if args.method not in {"ExhaustiveIndex", "ExhaustiveGpuIndex"}:
        kwargs.setdefault("seed", args.seed)
    return cls(n_neighbors=k, metric=args.metric, **kwargs)


def run(args: argparse.Namespace, x: NDArray[np.float32]) -> dict[str, Any]:
    """Warm up, time the requested backend and check it against sampled exact kNN."""
    k = args.k
    rapids = args.method == "rapids-brute"
    wgpu = args.method.endswith("GpuIndex")
    started = perf_counter()
    if wgpu and not sb.knn.gpu_available():
        raise SystemExit("No WGPU adapter")
    if rapids:
        rsc = import_module("rapids_singlecell")
        cupy = import_module("cupy")

    def graph(values: NDArray[np.float32]) -> AnnData:
        adata = AnnData(values)
        if rapids:
            rsc.pp.neighbors(
                adata,
                n_neighbors=k + 1,
                use="X",
                algorithm="brute",
                metric=args.metric,
            )
            cupy.cuda.runtime.deviceSynchronize()
        else:
            sc.pp.neighbors(
                adata,  # ty: ignore[invalid-argument-type]
                n_neighbors=k + 1,  # ty: ignore[unknown-argument]
                use="X",
                transformer=estimator(args, k + 1),
                rng=args.seed,
            )
        return adata

    graph(x[: min(len(x), max(512, 2 * k + 2))])
    warmup_seconds = perf_counter() - started
    rows = np.sort(
        np.random.default_rng(args.seed).choice(
            len(x), min(args.queries, len(x)), False
        )
    )
    queries = x[rows]
    fit_seconds = query_seconds = None
    if not rapids:
        index = estimator(args, k + 1)
        started = perf_counter()
        index.fit(x)
        if wgpu:
            # There is no public WGPU sync call. Read back one query to drain the queue.
            index.kneighbors(queries[:1])
        fit_seconds = perf_counter() - started
        started = perf_counter()
        if args.method == "pynndescent":
            index.transform(queries)
        else:
            index.kneighbors(queries)
        # Native WGPU queries return host arrays after GPU readback.
        query_seconds = perf_counter() - started
        del index

    started = perf_counter()
    adata = graph(x)
    graph_seconds = perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    distances: Any = adata.obsp["distances"]
    if hasattr(distances, "get"):
        distances = distances.get()
    distances = distances.tocsr()
    exact = KNeighborsTransformer(
        n_neighbors=k + 1, metric=args.metric, algorithm="brute", n_jobs=args.threads
    ).fit(x)
    truth = exact.kneighbors(queries, return_distance=False)
    hits = 0
    for row, expected in zip(rows, truth, strict=True):
        start, stop = distances.indptr[row : row + 2]
        order = np.argsort(distances.data[start:stop], kind="stable")
        observed = distances.indices[start:stop][order]
        hits += len(
            set(observed[observed != row][:k]) & set(expected[expected != row][:k])
        )
    degrees = np.diff(distances.indptr)
    edges = distances.tocoo()
    self_edges = int(np.count_nonzero(edges.row == edges.col))
    return {
        "warmup_s": warmup_seconds,
        "fit_s": fit_seconds,
        "query_s": query_seconds,
        "fit_includes_gpu_readback": wgpu,
        "graph_s": graph_seconds,
        "peak_rss_mib": peak_rss / (1024**2 if sys.platform == "darwin" else 1024),
        "recall_at_k": hits / (len(rows) * k),
        "graph_degree_min_median_max": [
            int(degrees.min()),
            float(np.median(degrees)),
            int(degrees.max()),
        ],
        "stored_self_edges": self_edges,
    }


def gpu_memory(source: str) -> int:
    """Read device-wide VRAM from a Linux sysfs counter or an NVIDIA GPU index."""
    if source.isdecimal():
        return (
            int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        source,
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
            )
            * 1024**2
        )
    return int(Path(source).read_text())


def main() -> None:
    """Run one benchmark and emit a machine-readable record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument(
        "--metric", choices=("euclidean", "cosine"), default="euclidean"
    )
    parser.add_argument("--input", type=Path, help="H5AD with a dense embedding")
    parser.add_argument("--use-rep", default="X_pca")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cells", type=int, default=2700)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--queries", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--params", default="{}", help="JSON ann-search estimator options"
    )
    parser.add_argument(
        "--gpu-memory", help="AMD sysfs counter path or NVIDIA GPU index"
    )
    parser.add_argument("--device", help="GPU description for the result record")
    args = parser.parse_args()
    if args.k < 2 or args.k + 2 > args.cells or min(args.queries, args.threads) < 1:
        parser.error("Require 2 <= k <= cells - 2, and positive queries and threads")
    if args.input and args.synthetic:
        parser.error("Choose either --input or --synthetic")

    ann_search.set_num_threads(args.threads)
    set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        x = embedding(args)
    stop = Event()
    samples: list[int] = []

    def sample() -> None:
        while not stop.wait(0.05):
            samples.append(gpu_memory(args.gpu_memory))

    worker = None
    if args.gpu_memory:
        samples.append(gpu_memory(args.gpu_memory))
        worker = Thread(target=sample)
        worker.start()
    try:
        with threadpool_limits(limits=args.threads):
            results = run(args, x)
    finally:
        stop.set()
        if worker:
            worker.join()

    packages = ["ann-search", "numpy", "scanpy", "scikit-learn", "pynndescent", "scbix"]
    if args.method == "rapids-brute":
        packages.append("rapids-singlecell")
    print(
        json.dumps(
            {
                **vars(args),
                **results,
                "dimensions": x.shape[1],
                "embedding_sha256": hashlib.sha256(memoryview(x)).hexdigest(),
                "gpu_vram_baseline_mib": samples[0] / 1024**2 if samples else None,
                "gpu_vram_peak_mib": max(samples) / 1024**2 if samples else None,
                "python": platform.python_version(),
                "os": platform.platform(),
                "cpu": platform.processor(),
                "versions": {package: version(package) for package in packages},
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
