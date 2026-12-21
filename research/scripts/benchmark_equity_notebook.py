"""Run every code cell in an equity notebook and record wall-clock timings."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    import sys

    sys.path.insert(0, str(root))
    os.environ.setdefault("MPLBACKEND", "Agg")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["EQUITY_OUTPUT_DIR"] = str(output_dir)
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    timings = []
    wall_start = perf_counter()
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        label = next((line.strip() for line in source.splitlines() if line.strip()), "")
        print(f"Starting cell {index}: {label}", flush=True)
        start = perf_counter()
        exec(compile(source, f"{args.notebook}:cell {index}", "exec"), namespace)
        elapsed = perf_counter() - start
        # Redirect the original notebook's artifacts without changing its file.
        if "OUTPUT_DIR" in namespace:
            namespace["OUTPUT_DIR"] = output_dir
        timings.append({"cell": index, "label": label, "seconds": elapsed})
        print(f"Finished cell {index} in {elapsed:.3f}s", flush=True)
    summary = {"notebook": str(args.notebook), "seconds": perf_counter() - wall_start, "cells": timings}
    (output_dir / "timings.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Total wall time: {summary['seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
