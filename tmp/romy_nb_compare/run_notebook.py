#!/usr/bin/env python3
"""Execute the copied ROMY notebook in-process and save figures under plots/<label>/."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

# Force non-interactive backend before pyplot import.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat


def save_open_figures(plot_dir: Path, prefix: str, counter: list[int]) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    for num in list(plt.get_fignums()):
        fig = plt.figure(num)
        counter[0] += 1
        out = plot_dir / f"{counter[0]:02d}_{prefix}.png"
        try:
            fig.savefig(out, dpi=120, bbox_inches="tight")
            print(f"  saved {out.name}")
        except Exception as exc:  # pragma: no cover
            print(f"  ! failed to save {out.name}: {exc}")
        plt.close(fig)


def cell_prefix(src: str, idx: int) -> str:
    prefix = f"cell{idx:02d}"
    for line in src.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("fig") and "=" in line:
            return f"{prefix}_{line.split('=', 1)[0].strip()[:30]}"
        lower = line.lower()
        if "compute_backazimuth" in lower:
            return f"{prefix}_backazimuth"
        if "compare_backazimuth" in lower:
            return f"{prefix}_compare_baz"
        if "compute_velocities" in lower:
            return f"{prefix}_velocities"
        if "dispersion" in lower:
            return f"{prefix}_dispersion"
        if "plot_event_overview" in lower:
            return f"{prefix}_event_overview"
        if "plot_waveform" in lower:
            return f"{prefix}_waveforms"
        if "plot_spectra" in lower:
            return f"{prefix}_spectra"
        if ".plot(" in lower:
            return f"{prefix}_stream_plot"
    return prefix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, choices=["installed", "updated"])
    parser.add_argument(
        "--notebook",
        default=str(Path(__file__).resolve().parent / "workdir" / "XROMY_analysis_demo1.ipynb"),
    )
    parser.add_argument(
        "--plot-root",
        default=str(Path(__file__).resolve().parent / "plots"),
    )
    args = parser.parse_args()

    plot_dir = Path(args.plot_root) / args.label
    if plot_dir.exists():
        for old in plot_dir.glob("*"):
            if old.is_file():
                old.unlink()
    plot_dir.mkdir(parents=True, exist_ok=True)

    import sixdegrees

    info_path = plot_dir / "package_info.txt"
    info_path.write_text(
        f"label={args.label}\n"
        f"sixdegrees_file={sixdegrees.__file__}\n"
        f"sixdegrees_version={getattr(sixdegrees, '__version__', 'unknown')}\n"
        f"python={sys.executable}\n"
        f"sys_path_head={sys.path[:5]!r}\n"
    )
    print(info_path.read_text())
    expected_updated = "/home/andbro/cursorfiles/sixdegrees/src/sixdegrees"
    expected_installed = "site-packages/sixdegrees"
    if args.label == "updated" and expected_updated not in sixdegrees.__file__:
        print("ERROR: updated run is not loading workspace sixdegrees", sixdegrees.__file__)
        return 2
    if args.label == "installed" and expected_installed not in sixdegrees.__file__:
        print("ERROR: installed run is not loading site-packages sixdegrees", sixdegrees.__file__)
        return 2

    nb_path = Path(args.notebook).resolve()
    workdir = nb_path.parent
    os.chdir(workdir)
    sys.path.insert(0, str(workdir))

    nb = nbformat.read(nb_path, as_version=4)
    globals_dict: dict = {"__name__": "__main__"}
    counter = [0]
    errors: list[str] = []

    print(f"Executing notebook in-process for label={args.label} ...")
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = "".join(cell.get("source", [])).strip()
        if not src:
            continue
        print(f"\n[{args.label}] cell {idx}")
        outputs = []
        try:
            # Notebooks often rely on IPython display helpers.
            exec(compile(src, f"notebook_cell_{idx}", "exec"), globals_dict)
            outputs.append(
                nbformat.v4.new_output(
                    output_type="stream",
                    name="stdout",
                    text=f"[executed ok for label={args.label}]\n",
                )
            )
        except Exception:
            msg = f"cell {idx} failed:\n{traceback.format_exc()}"
            print(msg)
            errors.append(msg)
            outputs.append(
                nbformat.v4.new_output(
                    output_type="error",
                    ename="Exception",
                    evalue=msg.splitlines()[-1] if msg else "error",
                    traceback=msg.splitlines(),
                )
            )
        cell["outputs"] = outputs
        cell["execution_count"] = idx + 1
        save_open_figures(plot_dir, cell_prefix(src, idx), counter)

    executed_nb = workdir / f"XROMY_analysis_demo1_{args.label}_executed.ipynb"
    nbformat.write(nb, executed_nb)
    print(f"[{args.label}] wrote executed notebook {executed_nb}")

    summary = plot_dir / "run_summary.txt"
    summary.write_text(
        f"label={args.label}\n"
        f"figures={counter[0]}\n"
        f"errors={len(errors)}\n"
        f"executed_notebook={executed_nb}\n"
        + ("\n".join(errors) if errors else "no cell exceptions\n")
    )
    print(f"\n[{args.label}] saved {counter[0]} figures to {plot_dir}")
    print(f"errors: {len(errors)}")
    for p in sorted(plot_dir.glob("*.png")):
        print(" ", p.name)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
