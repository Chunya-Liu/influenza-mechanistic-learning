from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROVINCES = ("Gansu", "Ningxia", "Fujian", "Guangdong")
WEATHER = ["TP", "T", "RH", "SSRD"]

def main():
    for name in PROVINCES:
        source = ROOT.parent / "training" / name
        baseline = source / "scenarios" / "outputs" / "S7" / "time_weather"
        repeats = source / "repeats" / "outputs"
        if not (baseline / "training_complete.txt").is_file():
            raise FileNotFoundError(f"Complete the S7 joint input baseline first: {baseline}")
        runs = [baseline] + sorted(p for p in repeats.glob("repeat_*") if (p / "training_complete.txt").exists())
        if len(runs) != 10:
            raise ValueError(f"{name}: expected 10 runs, got {len(runs)}")
        datasets = [pd.read_csv(p / "series.csv") for p in runs]
        raw = datasets[0][["time", *WEATHER]].copy()
        for data in datasets:
            np.testing.assert_allclose(data[raw.columns], raw, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(np.diff(raw.time), np.ones(len(raw)-1))
        x = raw.copy()
        x["sin12"] = np.sin(2*np.pi*x.time/12)
        x["cos12"] = np.cos(2*np.pi*x.time/12)
        for col in ["time", *WEATHER]:
            x[f"{col}_z"] = (x[col]-x[col].mean())/x[col].std()
        beta = np.column_stack([data.beta for data in datasets])
        if not (np.isfinite(beta).all() and (beta > 0).all() and np.isfinite(x).all().all()):
            raise ValueError(f"Invalid series in {name}")
        x["beta"] = beta.mean(axis=1)
        for i, path in enumerate(runs):
            x[f"beta_run_{i+1:02d}"] = beta[:, i]
        for kind in ("weighted", "unweighted"):
            x.to_csv(ROOT / kind / "input" / f"{name}.csv", index=False)
        print(name, len(x), "months", len(runs), "runs")

if __name__ == "__main__":
    main()


