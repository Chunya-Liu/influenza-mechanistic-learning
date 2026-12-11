from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
old = root.parent / "unweighted/results/formal"
new = root / "results/formal"

def metrics(frame):
    y, p = frame.beta.to_numpy(), frame.prediction.to_numpy()
    order = np.argsort(y, kind="stable")
    k = len(y)//10
    peak = np.array([abs(a.argmax()-b.argmax()) for a,b in zip(y.reshape(-1,12),p.reshape(-1,12))])
    return dict(rmse=np.sqrt(np.mean((p-y)**2)), low_bias=np.mean((p-y)[order[:k]]),
                high_bias=np.mean((p-y)[order[-k:]]), peak_month_error=peak.mean())

def main():
    for row in pd.read_csv(old/"representative_formulas.csv").itertuples():
        source = new/row.province
        status = list(source.glob("*_status.csv"))
        if len(status) != 19:
            raise RuntimeError(f"{row.province}: {len(status)}/19 searches completed")
    records = []
    for row in pd.read_csv(old/"representative_formulas.csv").itertuples():
        source = new/row.province
        reference = pd.read_csv(old/row.province/f"{row.prefix}_curve_{row.id}.csv")
        records.append(dict(province=row.province, model="baseline", **metrics(reference)))
        pool = []
        for file in sorted(source.glob("base_*_candidates.csv")):
            frame = pd.read_csv(file)
            pool.append(frame[frame.eligible].assign(prefix=file.name.removesuffix("_candidates.csv")))
        pool = pd.concat(pool)
        if pool.empty:
            records.append(dict(province=row.province, model="no_eligible_formula"))
            continue
        admissible = pool[pool.weighted_rmse <= 1.05*pool.weighted_rmse.min()]
        pick = admissible.sort_values(["complexity","weighted_rmse","prefix","id"]).iloc[0]
        current = pd.read_csv(source/f"{pick.prefix}_curve_{pick.id}.csv")
        np.testing.assert_allclose(current[["time","beta"]],reference[["time","beta"]])
        records.append(dict(province=row.province, model="weighted", expression=pick.expression,
                            complexity=pick.complexity, beta_scale=current.beta.mean(), **metrics(current)))
        for file in sorted(source.glob("*_selected.csv")):
            selected = pd.read_csv(file).iloc[0]
            prefix = file.name.removesuffix("_selected.csv")
            curve = pd.read_csv(source/f"{prefix}_curve_{selected.id}.csv")
            records.append(dict(province=row.province, model=prefix, **metrics(curve)))
        pd.DataFrame(dict(time=current.time, beta=current.beta, baseline=reference.prediction,
                          weighted=current.prediction)).to_csv(new/f"{row.province}_comparison.csv",index=False)
    pd.DataFrame(records).to_csv(new/"peak_trough_summary.csv",index=False)

if __name__ == "__main__":
    main()
