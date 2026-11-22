"""Reproduce the ICAART results from validation and held-out model outputs."""

import argparse
import json
from pathlib import Path

from analysis import accuracy, contrasts, persistence, tables
from analysis.curves import figure_curves
from analysis.data import RECORDS, check_selection, load


def save_checked(result, filename, output):
    reference = json.loads((RECORDS / filename).read_text())
    if result != reference:
        raise ValueError(f"Recomputed values differ from paper/results/{filename}")
    (output / filename).write_text(json.dumps(result, indent=2) + "\n")


def print_contrasts(exact):
    print("Held-out accuracy differences in percentage points (95% intervals)")
    print(f"{'Training change':<34} {'Forced depth':>22} {'Selected policy':>22}")

    def row(label, family, comparison):
        columns = []
        for measure in ("forced", "policy"):
            values = exact[family][f"{measure}_{comparison}"]
            mean, low, high = [tables.points(v, sign=True) for v in values]
            columns.append(f"{mean} [{low}, {high}]")
        print(f"{label:<34} {columns[0]:>22} {columns[1]:>22}")

    for family in exact:
        row(f"{tables.LABEL[family]}, late vs early", family, "late_minus_early")
    row("Ouro-1.4B, early vs unmodified", "Ouro-1.4B", "early_minus_base")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="also rebuild the exploratory analyses, tables and figures")
    parser.add_argument("--output", type=Path, default=Path("output"),
                        help="directory for reproduced files (default: output)")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    validation = load("validation")
    check_selection(validation)
    heldout = load("heldout")
    result, exact = accuracy.score(heldout, "heldout")
    save_checked(result, "HELDOUT_RESULT.json", args.output)
    print_contrasts(exact)

    if args.full:
        from analysis.figures import plot_contrasts, plot_depths

        print("\nComputing the validation and exploratory intervals…", flush=True)
        dry_run, _ = accuracy.score(validation, "inspected")
        save_checked(dry_run, "DRYRUN_INSPECTED.json", args.output)
        numbers, unrounded = contrasts.summarise(heldout, result, dry_run, exact)
        save_checked(numbers, "CAMERA_READY_NUMBERS.json", args.output)
        walks = persistence.summarise(heldout)
        save_checked(walks, "LOST_COVERAGE.json", args.output)
        curves = figure_curves(heldout)
        save_checked(curves, "FIGURE_CURVES.json", args.output)

        folder = args.output / "tables"
        folder.mkdir(exist_ok=True)
        tables.write_main(folder, exact, unrounded, numbers)
        tables.write_supplement(folder, numbers, result, dry_run, walks)
        plot_depths(curves, numbers, args.output)
        plot_contrasts(numbers, args.output)

    print(f"\nReproduced files written to {args.output}/")


if __name__ == "__main__":
    main()
