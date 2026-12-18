#!/usr/bin/env python3
"""Summarize sensors, induced graph edges, and incidents for every city.

Each incident window is assigned to the city of its nearest valid sensor.  The
nearest sensor is selected with one column of ``incident_distances`` (column 0
by default).  This makes city incident counts mutually exclusive and ensures
that their sum equals the number of assignable county incident windows.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_COUNTIES = ("Alameda", "Contra_Costa", "Orange")
DEFAULT_UNKNOWN_CITY = "Unincorporated / Unknown"


def numpy_pickle_compatibility() -> None:
    """Load NumPy-2 object pickles in an environment using NumPy 1.x."""
    try:
        importlib.import_module("numpy._core")
    except ModuleNotFoundError:
        core = importlib.import_module("numpy.core")
        sys.modules.setdefault("numpy._core", core)
        for name in ("multiarray", "numeric", "_multiarray_umath", "umath"):
            sys.modules.setdefault(
                f"numpy._core.{name}", importlib.import_module(f"numpy.core.{name}")
            )


def normalized_column(columns: list[str], wanted: str) -> str:
    normalized = {
        "".join(character for character in str(column).casefold()
                if character.isalnum()): column
        for column in columns
    }
    key = "".join(character for character in wanted.casefold()
                  if character.isalnum())
    if key not in normalized:
        raise ValueError(f"No {wanted!r} column; available={columns}")
    return normalized[key]


def read_sensor_cities(path: Path,
                       unknown_city: str = DEFAULT_UNKNOWN_CITY) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        city_column = normalized_column(columns, "city")
        cities = [
            str(row.get(city_column, "")).strip() or unknown_city
            for row in reader
        ]
    if not cities:
        raise ValueError(f"No sensors found in {path}")
    return cities


def edge_count(adjacency: np.ndarray, indices: np.ndarray,
               undirected: bool) -> int:
    graph = np.asarray(adjacency[np.ix_(indices, indices)])
    connected = np.isfinite(graph) & (graph != 0)
    np.fill_diagonal(connected, False)
    if undirected:
        connected = connected | connected.T
        return int(np.count_nonzero(np.triu(connected, k=1)))
    return int(np.count_nonzero(connected))


def incident_sensor(sample: object, node_count: int,
                    distance_column: int) -> int | None:
    if not isinstance(sample, dict) or "incident_distances" not in sample:
        return None
    distances = np.asarray(sample["incident_distances"], dtype=np.float64)
    if distances.ndim == 1:
        if distances.shape[0] != node_count:
            raise ValueError(
                f"incident_distances has shape {distances.shape}, expected ({node_count},)"
            )
        score = distances
        valid = np.isfinite(score)
    elif distances.ndim == 2:
        if distances.shape[0] != node_count:
            raise ValueError(
                f"incident_distances has shape {distances.shape}, expected first "
                f"dimension {node_count}"
            )
        if not 0 <= distance_column < distances.shape[1]:
            raise ValueError(
                f"--distance-column={distance_column} is invalid for "
                f"incident_distances shape {distances.shape}"
            )
        score = distances[:, distance_column]
        # The released loader treats an all-zero row as unavailable.
        valid = np.isfinite(score) & np.isfinite(distances).all(axis=1)
        valid &= np.abs(distances).sum(axis=1) > 0
    else:
        raise ValueError(
            f"incident_distances must be [N] or [N,D], got {distances.shape}"
        )
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None
    return int(candidates[np.argmin(score[candidates])])


def county_statistics(county_root: Path, display_name: str,
                      distance_column: int, undirected: bool,
                      unknown_city: str = DEFAULT_UNKNOWN_CITY) -> tuple[list[dict], dict]:
    sensor_cities = read_sensor_cities(
        county_root / "sensors.csv", unknown_city=unknown_city
    )
    node_count = len(sensor_cities)
    adjacency = np.asarray(np.load(county_root / "adj_matrix.npy"))
    if adjacency.shape != (node_count, node_count):
        raise ValueError(
            f"{county_root}: adjacency shape={adjacency.shape}, sensors={node_count}"
        )

    samples = np.load(county_root / "incident_all.npy", allow_pickle=True)
    incident_counts: Counter[str] = Counter()
    unassigned = 0
    for sample_index, sample in enumerate(samples):
        try:
            sensor_index = incident_sensor(sample, node_count, distance_column)
        except ValueError as error:
            raise ValueError(
                f"{county_root / 'incident_all.npy'} sample {sample_index}: {error}"
            ) from error
        if sensor_index is None:
            unassigned += 1
        else:
            incident_counts[sensor_cities[sensor_index]] += 1

    rows = []
    for city in sorted(set(sensor_cities), key=str.casefold):
        indices = np.asarray(
            [index for index, value in enumerate(sensor_cities) if value == city],
            dtype=np.int64,
        )
        rows.append({
            "county": display_name,
            "city": city,
            "sensors": len(indices),
            "edges": edge_count(adjacency, indices, undirected),
            "incidents": incident_counts[city],
        })

    county_total = {
        "county": display_name,
        "cities": len(rows),
        "sensors": node_count,
        "edges": edge_count(adjacency, np.arange(node_count), undirected),
        "incidents": len(samples),
        "assigned_incidents": len(samples) - unassigned,
        "unassigned_incidents": unassigned,
    }
    return rows, county_total


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("county", "city", "sensors", "edges", "incidents")
        )
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{City-level statistics of the traffic incident datasets.}",
        r"\label{tab:city_dataset_statistics}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\scriptsize",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"County & City & \# Sensors & \# Edges & \# Incidents \\",
        r"\midrule",
    ]
    previous_county = None
    for row in rows:
        if previous_county is not None and row["county"] != previous_county:
            lines.append(r"\midrule")
        lines.append(
            f"{latex_escape(row['county'])} & {latex_escape(row['city'])} & "
            f"{row['sensors']:,} & {row['edges']:,} & {row['incidents']:,} \\\\"
        )
        previous_county = row["county"]
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", required=True, type=Path,
        help="Directory containing Alameda, Contra_Costa, and Orange",
    )
    parser.add_argument(
        "--counties", default=",".join(DEFAULT_COUNTIES),
        help="Comma-separated county directory names",
    )
    parser.add_argument(
        "--distance-column", type=int, default=0,
        help="incident_distances column used to identify the nearest sensor",
    )
    parser.add_argument(
        "--undirected-edges", action="store_true",
        help="Count each connected sensor pair once instead of counting adjacency entries",
    )
    parser.add_argument(
        "--unknown-city-label", default=DEFAULT_UNKNOWN_CITY,
        help="Label assigned to sensors whose City field is empty",
    )
    parser.add_argument("--output-csv", type=Path, default=Path("city_statistics.csv"))
    parser.add_argument("--output-tex", type=Path, default=Path("city_statistics.tex"))
    args = parser.parse_args()

    numpy_pickle_compatibility()
    county_dirs = [item.strip() for item in args.counties.split(",") if item.strip()]
    if not county_dirs:
        raise ValueError("--counties selected no counties")

    rows, totals = [], []
    for directory_name in county_dirs:
        display_name = directory_name.replace("_", " ")
        county_rows, county_total = county_statistics(
            args.data_root / directory_name,
            display_name,
            args.distance_column,
            args.undirected_edges,
            args.unknown_city_label,
        )
        rows.extend(county_rows)
        totals.append(county_total)

    write_csv(args.output_csv, rows)
    write_latex(args.output_tex, rows)
    for row in rows:
        print(
            f"{row['county']:<14} {row['city']:<24} "
            f"sensors={row['sensors']:>4} edges={row['edges']:>6} "
            f"incidents={row['incidents']:>6}"
        )
    print("\nCounty validation:")
    for total in totals:
        print(
            f"{total['county']:<14} cities={total['cities']:>2} "
            f"sensors={total['sensors']:>4} edges={total['edges']:>6} "
            f"incidents={total['incidents']:>6} "
            f"assigned={total['assigned_incidents']:>6} "
            f"unassigned={total['unassigned_incidents']:>4}"
        )
    print(f"\nCSV: {args.output_csv.resolve()}")
    print(f"LaTeX: {args.output_tex.resolve()}")


if __name__ == "__main__":
    main()
