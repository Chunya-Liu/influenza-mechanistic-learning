from pathlib import Path
import string
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROVINCES = ["Gansu", "Ningxia", "Fujian", "Guangdong"]
VARIANTS = ["drop_first_year", "drop_last_year", "larger"]
LABELS = ["Omit first year", "Omit last year", "25 nodes"]
OLD = ROOT.parent / "unweighted/results/formal"
BLUE, RED = "#24658A", "#B8463A"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})

def report(province, folder, preview=False):
    status = pd.concat([pd.read_csv(p) for p in folder.glob("*_status.csv")])
    expected = {"base": 10, **dict.fromkeys(VARIANTS, 3)}
    if not preview and status.groupby("config").size().to_dict() != expected:
        raise RuntimeError(f"{province}: formal search is incomplete")
    search = {}
    pool = []
    for row in status.itertuples():
        prefix = f"{row.config}_{row.seed}"
        if not row.eligible:
            continue
        chosen = pd.read_csv(folder / f"{prefix}_selected.csv").iloc[0]
        search[row.config, row.seed] = pd.read_csv(folder / f"{prefix}_curve_{chosen.id}.csv")
        if row.config == "base":
            candidates = pd.read_csv(folder / f"{prefix}_candidates.csv")
            pool.append(candidates[candidates.eligible].assign(prefix=prefix))
    if not pool:
        raise RuntimeError(f"{province}: no eligible five-variable formula")
    pool = pd.concat(pool)
    model = pool[pool.weighted_rmse <= 1.05*pool.weighted_rmse.min()].sort_values(
        ["complexity", "weighted_rmse", "prefix", "id"]).iloc[0]
    curve = pd.read_csv(folder / f"{model.prefix}_curve_{model.id}.csv")
    inputs = pd.read_csv(ROOT / "input" / f"{province}.csv")
    design = np.column_stack((np.ones(len(inputs)), inputs[["time_z", "sin12", "cos12"]]))
    baseline = design @ np.linalg.lstsq(design, curve.beta, rcond=None)[0]
    model = dict(model, province=province, beta_scale=curve.beta.mean(),
                 time_only_rmse=rmse(baseline,curve.beta))
    return model, curve, search, status

def rmse(x, y):
    return np.sqrt(np.mean((np.asarray(x)-np.asarray(y))**2))

def export(fig, name, folder):
    for i, ax in enumerate(fig.axes):
        ax.annotate(string.ascii_lowercase[i], (0,1), xycoords="axes fraction",
                    xytext=(0,5), textcoords="offset points", fontweight="bold")
    sys.path.insert(0, str(Path.home()/".codex/skills/nature-figure/scripts"))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig, json_out=str(folder/f"{name}.alignment.json"),
                                      require_panel_labels=True, strict=True)
    fig.savefig(folder/f"{name}.png", dpi=600)
    fig.savefig(folder/f"{name}.pdf")
    plt.close(fig)

def main():
    folder = ROOT/"results"/"formal"
    preview = any(len(list((folder/p).glob("*_status.csv"))) < 19 for p in PROVINCES)
    old_models = pd.read_csv(OLD/"representative_formulas.csv").set_index("province")
    reports = [report(p, folder/p, preview) for p in PROVINCES]
    if preview:
        folder = ROOT/"results"/"preview"
        folder.mkdir(exist_ok=True)
    pd.DataFrame([r[0] for r in reports]).to_csv(folder/"representative_formulas.csv", index=False)
    diagnostics = []
    for (model, reference, runs, status) in reports:
        for row in status.itertuples():
            pred = runs.get((row.config, row.seed))
            record = dict(province=model["province"], config=row.config,
                          seed=row.seed, eligible=row.eligible)
            if pred is not None:
                ix = slice(row.first_month-1,row.last_month)
                record["fit_rmse"] = rmse(pred.prediction.iloc[ix], reference.beta.iloc[ix])
                record["rmse_vs_representative"] = rmse(
                    pred.prediction.iloc[ix], reference.prediction.iloc[ix])
                for j, name in enumerate(("TP","T","RH","SSRD")):
                    change = pred[f"delta_{2*j+2}"].iloc[ix] - pred[f"delta_{2*j+1}"].iloc[ix]
                    record[f"{name}_positive_fraction"] = float((change > 0).mean())
                    record[f"{name}_median_delta_per_SD"] = float(change.median()/0.10)
            diagnostics.append(record)
    pd.DataFrame(diagnostics).to_csv(folder/"search_stability.csv", index=False)
    fig, axes = plt.subplots(2,2,figsize=(7.2,4.5),sharex=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.12,top=.84,wspace=.28,hspace=.33)
    fig1, ax1 = plt.subplots(4,3,figsize=(7.2,7.8))
    fig1.subplots_adjust(left=.09,right=.98,bottom=.07,top=.95,wspace=.82,hspace=.43)
    fig2, ax2 = plt.subplots(4,4,figsize=(9.2,7.4))
    fig2.subplots_adjust(left=.09,right=.98,bottom=.08,top=.94,wspace=.65,hspace=.65)
    for i, (model, curve, runs, status) in enumerate(reports):
        province = model["province"]
        years = 2010 + curve.time/12
        ax = axes.flat[i]
        old = old_models.loc[province]
        old_curve = pd.read_csv(OLD/province/f"{old.prefix}_curve_{old.id}.csv")
        np.testing.assert_allclose(old_curve[["time","beta"]], curve[["time","beta"]])
        ax.plot(years, curve.beta, color=BLUE, label="Mean neural-network output")
        ax.plot(years, old_curve.prediction, "--", color="#666666", label="Unweighted formula")
        ax.plot(years, curve.prediction, color=RED, label="Peak–trough weighted formula")
        ax.set_title(f"{province}  |  RMSE {model['rmse']:.3f}")
        ax.set_ylabel("β (1/month)")
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(.5,.98), ncol=3, fontsize=7)
        if i > 1:
            ax.set_xlabel("Year")
        curves = np.stack([d.prediction for (k,_),d in runs.items() if k == "base"])
        ax1[i,0].fill_between(years,curves.min(axis=0),curves.max(axis=0),color=BLUE,alpha=.2)
        ax1[i,0].plot(years,curve.prediction,color=RED,lw=1)
        completed = sum(status.config == "base")
        ax1[i,0].set_title(f"{province} ({len(curves)}/{completed})", fontsize=9)
        ax1[i,0].set_ylabel("β (1/month)")
        ax1[i,0].set_xlabel("Year" if i == len(PROVINCES) - 1 else "")
        for col, names in enumerate((VARIANTS[:2], VARIANTS[2:]), 1):
            counts = []
            for j, name in enumerate(names):
                values = []
                for (cfg, seed), d in runs.items():
                    if cfg == name:
                        row = status[(status.config==cfg)&(status.seed==seed)].iloc[0]
                        window = slice(row.first_month-1,row.last_month)
                        values.append(rmse(d.prediction.iloc[window],curve.prediction.iloc[window]))
                ax1[i,col].scatter(values,np.full(len(values),j),s=14,color=BLUE)
                counts.append(f"{LABELS[VARIANTS.index(name)]} ({len(values)}/3)")
            ax1[i,col].set_yticks(range(len(counts)),counts,fontsize=7)
            ax1[i,col].set_ylim(-.5,max(len(counts)-.5,.5))
            ax1[i,col].set_xlim(left=0)
            if not status.config.isin(names).any():
                ax1[i,col].set_xlim(0,1)
                ax1[i,col].set_xticks([])
                ax1[i,col].text(.5,.5,"Pending",transform=ax1[i,col].transAxes,
                                ha="center",va="center",color="#555555")
            ax1[i,col].set_xlabel("RMSE" if i == len(PROVINCES) - 1 else "")
            ax1[i,col].set_title("Fitting window" if col == 1 else "Search setting")
        for j, weather in enumerate(("Precipitation","Temperature","Humidity","Solar radiation")):
            ax2[i,j].boxplot([curve[f"delta_{2*j+1}"],curve[f"delta_{2*j+2}"]],
                             widths=.52)
            ax2[i,j].set_xticks([1,2],["−0.05","+0.05"])
            ax2[i,j].axhline(0,color="#909090",lw=.6,zorder=0)
            ax2[i,j].set_title(weather if i==0 else province)
            if j == 0:
                ax2[i,j].set_ylabel(f"{province}\nΔβ (1/month)")
            if i == 3:
                ax2[i,j].set_xlabel("Perturbation (SD)")
    export(fig,"Fig_SR_fit",folder)
    fig1.canvas.draw()
    for panel in ax1.flat:
        low, high = panel.get_ylim()
        panel.set_yticks([tick for tick in panel.get_yticks() if low <= tick <= high])
    fig1.set_size_inches(7.2, 5.65)
    export(fig1,"Fig_SR_robustness",folder)
    export(fig2,"Fig_SR_perturbations",folder)

if __name__ == "__main__":
    main()

