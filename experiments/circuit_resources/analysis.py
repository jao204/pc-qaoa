"""Summarize saved circuit-resource records.

    uv run python -m experiments.circuit_resources.analysis            # print summaries
    uv run python -m experiments.circuit_resources.analysis --verify   # rebuild CSVs and compare
    uv run python -m experiments.circuit_resources.analysis --write    # rebuild CSVs in place
    uv run python -m experiments.circuit_resources.analysis --figure DIR  # resource figure (Figure 3)

Per-COP records in ``logical/`` and ``routing/`` are combined into ``logical.csv`` (one row
per COP, method and p), ``resources.csv`` (one row per COP and method) and ``routing.csv``
(one row per COP, method and topology). Because all layers are identical, the initial
preparation is 2 G(1) - G(2) and each layer adds G(2) - G(1). Routed values are from
circuits routed directly at p = 1 through 5.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .circuits import METHODS, ROOT

PUBLISHED = ROOT / "experiments/results/circuit_resources"


def read_records(folder):
    rows = []
    for path in sorted(glob.glob(str(folder / "*.json"))):
        rows += json.loads(Path(path).read_text())
    return pd.DataFrame(rows)


def verify_records(results):
    from .circuits import load_manifest
    identifiers = [i["id"] for i in load_manifest()]
    for folder, levels in [("logical", [identifiers, METHODS, [1, 2, 3, 4, 5]]),
                           ("routing", [identifiers, METHODS, [1, 2, 3, 4, 5], ["line", "grid"]])]:
        keys = ["instance_id", "method", "p"] + (["topology"] if folder == "routing" else [])
        frame = read_records(results / folder)
        actual = pd.MultiIndex.from_frame(frame[keys])
        expected = pd.MultiIndex.from_product(levels, names=keys)
        if actual.has_duplicates or len(actual.difference(expected)) or len(expected.difference(actual)):
            raise ValueError(f"{folder}: missing, unexpected, or duplicate records")


def build_tables(results):
    logical = read_records(results / "logical").sort_values(["instance_id", "method", "p"], ignore_index=True)
    wide = logical.pivot_table(index=["instance_id", "method"], columns="p",
                               values=["total_gates", "cnot", "depth", "two_qubit_depth"]).reset_index()
    wide.columns = ["_".join(map(str, c)).strip("_") for c in wide.columns]
    wide["prep_total"] = 2 * wide.total_gates_1 - wide.total_gates_2
    wide["prep_cnot"] = 2 * wide.cnot_1 - wide.cnot_2
    wide["layer_total"] = wide.total_gates_2 - wide.total_gates_1
    for p in (1, 2, 5):
        if not (wide[f"total_gates_{p}"] == wide.prep_total + p * wide.layer_total).all():
            raise ValueError("Reference total-gate counts are not affine")
    layer_cnot = wide.cnot_2 - wide.cnot_1
    for p in sorted(logical.p.unique()):
        if not (wide[f"cnot_{p}"] == wide.prep_cnot + p * layer_cnot).all():
            raise ValueError("CNOT counts are not affine")
    routing = read_records(results / "routing")
    routing = routing.pivot_table(index=["instance_id", "method", "topology"], columns="p",
                                  values=["swaps", "routed_cnot", "routed_depth", "routed_two_qubit_depth",
                                          "logical_cnot", "logical_depth"]).reset_index()
    routing.columns = ["_".join(map(str, c)).strip("_") for c in routing.columns]
    routing["cnot_overhead_5"] = routing.routed_cnot_5 / routing.logical_cnot_5
    routing["depth_overhead_5"] = routing.routed_depth_5 / routing.logical_depth_5
    return logical, wide, routing


def interval(values):
    x = np.asarray(values, float)
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarize(logical, wide, routing):
    print(f"COPs: {wide.instance_id.nunique()}")
    rows = [("Qubits", None), ("Initial total gates", "prep_total"), ("Total gates p=1", "total_gates_1"),
            ("Total gates p=5", "total_gates_5"), ("CNOT p=5", "cnot_5"), ("Depth p=1", "depth_1"),
            ("Depth p=5", "depth_5"), ("Two-qubit depth p=1", "two_qubit_depth_1"),
            ("Two-qubit depth p=5", "two_qubit_depth_5")]
    print("\nLogical resources (mean ± 95% t half-width)")
    print(f"{'':22s}" + "".join(f"{m:>24s}" for m in METHODS))
    for label, column in rows:
        cells = []
        for method in METHODS:
            values = (logical[(logical.method == method) & (logical.p == 1)].qubits if column is None
                      else wide[wide.method == method][column])
            mean, half = interval(values)
            cells.append(f"{mean:>14.1f} ± {half:<7.1f}")
        print(f"{label:22s}" + "".join(cells))
    pc = wide[wide.method == "PC-QAOA"].set_index("instance_id")
    print("\nTotal gates relative to PC-QAOA (ratio of means, per-COP median)")
    for method in METHODS[1:]:
        other = wide[wide.method == method].set_index("instance_id")
        for column in ["prep_total", "total_gates_1", "total_gates_5"]:
            ratio = other[column] / pc[column]
            print(f"  {method:12s} {column:14s} {other[column].mean() / pc[column].mean():7.2f}  {ratio.median():7.2f}")
    for topology in ["line", "grid"]:
        print(f"\nRouted resources on the {topology} at p=5")
        pc_routed = routing[(routing.method == "PC-QAOA") & (routing.topology == topology)].set_index("instance_id")
        for method in METHODS:
            s = routing[(routing.method == method) & (routing.topology == topology)].set_index("instance_id")
            cnot, depth = interval(s.routed_cnot_5), interval(s.routed_depth_5)
            print(f"  {method:12s} routed CNOT {cnot[0]:10.1f} ± {cnot[1]:<8.1f} routed depth {depth[0]:10.1f} ± {depth[1]:<8.1f}"
                  f" CNOT overhead {s.cnot_overhead_5.median():.2f}x  depth overhead {s.depth_overhead_5.median():.2f}x (medians)"
                  + ("" if method == "PC-QAOA" else
                     f"  vs PC-QAOA {s.routed_cnot_5.mean() / pc_routed.routed_cnot_5.mean():.2f}x mean,"
                     f" {(s.routed_cnot_5 / pc_routed.routed_cnot_5).median():.2f}x median"))


def figure(wide, directory):
    """Draw the resource figure with the ancilla-free total-gate counts."""
    from experiments import paper_reproduction as reproduction
    data = reproduction.load_paper_data(ROOT)
    counts = wide.set_index(["instance_id", "method"])
    resources = data.resources
    for p in (1, 5):
        rows = resources.depth.eq(p)
        resources.loc[rows, "total_gates"] = [int(counts.loc[(i, m), f"total_gates_{p}"])
                                              for i, m in zip(resources.loc[rows, "instance_id"], resources.loc[rows, "method"])]
    preparation = counts["prep_total"]
    if not all(preparation[(i, m)] == t for i, m, t in
               zip(data.prep.instance_id, data.prep.method, data.prep.total_gates)):
        raise ValueError("Initial-preparation counts differ from the saved preparation analysis")
    reproduction.figure_3_resources(data, save_dir=Path(directory))
    print(f"Saved the resource figure to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=PUBLISHED)
    parser.add_argument("--verify", action="store_true", help="rebuild the CSVs and compare with the saved files")
    parser.add_argument("--write", action="store_true", help="rebuild the CSVs in --results")
    parser.add_argument("--figure", type=Path, help="directory for the resource figure")
    args = parser.parse_args()
    if args.verify:
        verify_records(args.results)
    logical, wide, routing = build_tables(args.results)
    tables = {"logical.csv": logical, "resources.csv": wide, "routing.csv": routing}
    if args.write:
        for name, table in tables.items():
            table.to_csv(args.results / name, index=False)
    if args.verify:
        for name, table in tables.items():
            saved = pd.read_csv(args.results / name)
            rebuilt = pd.read_csv(pd.io.common.StringIO(table.to_csv(index=False)))
            pd.testing.assert_frame_equal(saved, rebuilt, check_exact=False, rtol=1e-12)
            print(f"{name}: {len(saved)} rows match the per-COP records")
    summarize(logical, wide, routing)
    if args.figure:
        figure(wide, args.figure)


if __name__ == "__main__":
    main()
