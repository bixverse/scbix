"""Render benchmarks/results/*.jsonl into the tables on docs/benchmarks/*.md.

Only the text between `<!-- BEGIN results -->` and `<!-- END results -->` in
each page is replaced. A page whose JSONL file is missing is left alone.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd

from benchmarks._common import RESULTS, ROOT

DOCS = ROOT / "docs" / "benchmarks"
BLOCK = re.compile(r"(<!-- BEGIN results -->).*?(<!-- END results -->)", re.DOTALL)


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format a markdown table, first column left aligned and the rest right."""
    lines = [
        "| " + " | ".join(header) + " |",
        "| --- | " + " | ".join("---:" for _ in header[1:]) + " |",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def number(value: Any, digits: int = 3) -> str:
    """Format a float, with a dash for missing values."""
    return "-" if pd.isna(value) else f"{value:.{digits}f}"


def machine_line(machine: dict[str, Any]) -> str:
    """One line naming the host and package versions."""
    versions = ", ".join(f"{k} {v}" for k, v in machine["versions"].items() if v)
    return (
        f"Host: {machine['platform']}, {machine['cpu']}, {machine['cpu_count']} "
        f"logical CPUs. Python {machine['python']}; {versions}."
    )


def io_block(frame: pd.DataFrame) -> str:
    """Load time, peak RSS, stage split and equality tables."""
    timing = frame[(frame["kind"] == "timing") & frame["load_s"].notna()]
    medians = timing.groupby(["dataset", "case", "implementation"])[
        ["load_s", "peak_rss_mib"]
    ].median()
    rows = []
    for (dataset, case), r in medians.unstack("implementation").iterrows():
        load, rss = r["load_s"], r["peak_rss_mib"]
        base, scbix = load.get("baseline", np.nan), load.get("scbix", np.nan)
        rows.append(
            [
                dataset,
                case,
                number(base),
                number(scbix),
                number(base / scbix, 2),
                number(rss.get("baseline", np.nan), 0),
                number(rss.get("scbix", np.nan), 0),
            ]
        )
    parts = [
        machine_line(frame["machine"].iloc[-1]),
        "Median over repeats. Ratio is baseline time over scbix time.",
        table(
            [
                "Dataset",
                "Case",
                "Baseline (s)",
                "scbix (s)",
                "Ratio",
                "Baseline RSS (MiB)",
                "scbix RSS (MiB)",
            ],
            rows,
        ),
    ]
    stages = frame[frame["kind"] == "stages"].drop_duplicates(
        ["dataset", "case"], keep="last"
    )
    if len(stages):
        parts += [
            "Time in `anndata.io.read_elem` per element of the store (s).",
            table(
                ["Dataset", "Case", "X", "obs", "var", "Rest"],
                [
                    [r.dataset, r.case]
                    + [
                        number(getattr(r, f"{c}_s"))
                        for c in ("X", "obs", "var", "rest")
                    ]
                    for r in stages.itertuples()
                ],
            ),
        ]
    equality = frame[frame["kind"] == "equality"].drop_duplicates(
        ["dataset", "case"], keep="last"
    )
    if len(equality):
        parts += [
            "Equality of X, obs and var against the baseline reader.",
            table(
                ["Dataset", "Case", "Equal", "Differences"],
                [
                    [r.dataset, r.case, r.equal, "; ".join(r.problems) or "-"]
                    for r in equality.itertuples()
                ],
            ),
        ]
    return "\n\n".join(parts)


def embeddings_block(frame: pd.DataFrame) -> str:
    """Time, peak RSS and quality per method and size."""
    frame = frame[frame["time_s"].notna()]
    columns = ["time_s", "peak_rss_mib", "trustworthiness", "knn_preservation"]
    medians = frame.groupby(["dataset", "cells", "algorithm", "tool"])[columns].median()
    rows = [
        [
            dataset,
            cells,
            algorithm,
            tool,
            number(r.time_s),
            number(r.peak_rss_mib, 0),
            number(r.trustworthiness),
            number(r.knn_preservation),
        ]
        for (dataset, cells, algorithm, tool), r in medians.iterrows()
    ]
    return "\n\n".join(
        [
            machine_line(frame["machine"].iloc[-1]),
            "Median over repeats. Quality is scored on a seeded subsample.",
            table(
                [
                    "Dataset",
                    "Cells",
                    "Algorithm",
                    "Tool",
                    "Time (s)",
                    "Peak RSS (MiB)",
                    "Trustworthiness",
                    "kNN preserved",
                ],
                rows,
            ),
        ]
    )


def knn_block(frame: pd.DataFrame) -> str:
    """Graph time in seconds and recall@k in percent, per backend, size and metric."""
    frame = frame[frame["graph_s"].notna()].copy()
    frame["column"] = (
        frame["cells"].map(lambda n: f"{n // 1000}k") + " " + frame["metric"]
    )
    frame = frame.sort_values(["cells", "metric"])
    columns = list(dict.fromkeys(frame["column"]))
    cells = {
        (r.method, r.column): f"{r.graph_s:.3f} / {100 * r.recall_at_k:.2f}"
        for r in frame.itertuples()
    }
    methods = list(dict.fromkeys(frame["method"]))
    return "\n\n".join(
        [
            machine_line(knn_machine(frame.iloc[-1])),
            "Graph time in seconds / recall@k in percent, from the last record of "
            "each configuration.",
            table(
                ["Backend", *columns],
                [[m, *(cells.get((m, c), "-") for c in columns)] for m in methods],
            ),
        ]
    )


def knn_machine(row: pd.Series) -> dict[str, Any]:
    """Adapt a knn.py record to the `machine` layout used by the other pages."""
    return {
        "platform": row["os"],
        "cpu": row["cpu"],
        "cpu_count": row["threads"],
        "python": row["python"],
        "versions": row["versions"],
    }


def io_figure(frame: pd.DataFrame, path: Path) -> None:
    """Grouped bars of median load time per dataset and case."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timing = frame[(frame["kind"] == "timing") & frame["load_s"].notna()]
    wide = (
        timing.groupby(["dataset", "case", "implementation"])["load_s"]
        .median()
        .unstack("implementation")
    )
    ax = wide.plot.bar(figsize=(8, 4))
    ax.set_ylabel("Load time (s)")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def embeddings_figure(frame: pd.DataFrame, path: Path) -> None:
    """Median time against cells, one line per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    medians = frame.groupby(["method", "cells"])["time_s"].median().reset_index()
    _, ax = plt.subplots(figsize=(6, 4))
    for method, group in medians.groupby("method"):
        ax.plot(group["cells"], group["time_s"], marker="o", label=method)
    ax.set(xscale="log", yscale="log", xlabel="Cells", ylabel="Time (s)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_block(page: Path, body: str) -> None:
    """Replace the marked block of a page."""
    text = page.read_text()
    if not BLOCK.search(text):
        raise click.ClickException(f"{page} has no results markers")
    page.write_text(BLOCK.sub(lambda m: f"{m[1]}\n\n{body}\n\n{m[2]}", text))


@click.command()
@click.option(
    "--figures", is_flag=True, help="Also save PNGs under docs/benchmarks/img"
)
def main(figures: bool) -> None:
    """Regenerate the results blocks of the benchmark pages."""
    pages = {
        "io": (io_block, io_figure),
        "embeddings": (embeddings_block, embeddings_figure),
        "knn-new": (knn_block, None),
    }
    for name, (block, figure) in pages.items():
        source = RESULTS / f"{name}.jsonl"
        if not source.exists():
            click.echo(f"skip {name}: no {source.name}")
            continue
        frame = pd.DataFrame(json.loads(line) for line in source.open())
        body = block(frame)
        if figures and figure is not None:
            image = DOCS / "img" / f"{name}.png"
            image.parent.mkdir(exist_ok=True)
            figure(frame, image)
            body += f"\n\n![{name}](img/{image.name})"
        write_block(DOCS / f"{name.removesuffix('-new')}.md", body)
        click.echo(f"wrote {name}")


if __name__ == "__main__":
    main()
