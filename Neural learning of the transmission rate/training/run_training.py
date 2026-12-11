"""Run transmission rate training in a local Julia environment."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REGIONS = ("Gansu", "Ningxia", "Fujian", "Guangdong")
SCENARIOS = tuple(f"S{i}" for i in range(1, 9))
MODES = ("time", "weather", "time_weather")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=REGIONS)
    parser.add_argument("--scenario", choices=SCENARIOS, default="S7")
    parser.add_argument("--input", choices=MODES, default="time_weather")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all-scenarios", action="store_true")
    group.add_argument("--repeats", action="store_true")
    parser.add_argument("--julia", default=os.environ.get("JULIA_EXE", "julia"))
    parser.add_argument("--project", default=os.environ.get("JULIA_PROJECT"),
                        help="Path to a local Julia environment")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = ROOT / args.region / ("repeats" if args.repeats else "scenarios")
    inputs = root / "environment"
    julia_options = ["--startup-file=no"]
    if args.project:
        project = Path(args.project).expanduser().resolve()
        julia_options.append(f"--project={project}")
    if args.repeats:
        entries = [Path(f"repeat_{i:02d}_seed{1700 + i}.jl") for i in range(1, 10)]
    else:
        pairs = [(s, m) for s in SCENARIOS for m in MODES] if args.all_scenarios else [(args.scenario, args.input)]
        entries = [Path(s) / f"{m}.jl" for s, m in pairs]
    stem = args.region.lower()
    required = [root / "export_results.jl", *(root / p for p in entries)]
    required.extend(inputs / p for p in (
        f"{stem}_data.xlsx",
        f"{stem}_beta_pretrain.csv", "reference_quadrature.csv", "quadrature_rule.csv",
    ))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for entry in entries:
        script = root / entry
        print(script.relative_to(ROOT), flush=True)
        if args.dry_run or (root / "outputs" / entry.with_suffix("") / "training_complete.txt").is_file():
            continue
        subprocess.run([args.julia, *julia_options, str(script)],
                       cwd=script.parent, check=True)


if __name__ == "__main__":
    main()
