"""Generate fixed SI/N weights from the local inverse-case beta reference."""
from pathlib import Path
import numpy as np
import pandas as pd
from generate_reference_beta import read_cases, solve_month


def generate(folder):
    stem,cases,n = read_cases(folder)
    reference = pd.read_csv(folder/f"{stem}_beta_pretrain.csv")
    rule = pd.read_csv(folder/"quadrature_rule.csv")
    nodes,weights = rule.node.to_numpy(),rule.weight.to_numpy()
    assert len(nodes)==33
    np.testing.assert_array_equal(reference.month_interval,np.arange(1,120))
    np.testing.assert_allclose(reference.observed_cases,cases[1:],atol=1e-8,rtol=0)
    s,i,cumulative = n-cases[0],cases[0],cases[0]
    quad,fine,checks = [],[],[]
    grid = np.linspace(0,1,201)
    for row in reference.itertuples():
        k,beta = row.month_interval,row.beta_mon
        result = solve_month(beta,s,i,n,dense=True)
        s,i,c = result.y[:,-1]
        uq = result.sol(nodes)
        raw = weights*uq[0]*uq[1]/n
        if not np.all(raw>0):
            raise RuntimeError(f"{stem}: invalid weights in month {k}")
        quad.extend(zip([k]*len(nodes),k-1+nodes,raw/raw.sum()))
        u = result.sol(grid)
        si = u[0]*u[1]/n
        rel = abs(raw.sum()-trapezoid(si,grid))/trapezoid(si,grid)
        case_error = abs(c-row.observed_cases)
        state_error = max(abs(s-row.S_end),abs(i-row.I_end))
        if rel>5e-4 or case_error>1e-3 or state_error>1e-3:
            raise RuntimeError(f"{stem}: reference check failed at month {k}")
        checks.append((k,rel,case_error,state_error))
        skip = 1 if k>1 else 0
        fine.extend(zip((grid+k-1)[skip:],(beta*si)[skip:],u[0,skip:],u[1,skip:],
                        (cumulative+u[2])[skip:],si[skip:]))
        cumulative += c
    pd.DataFrame(quad,columns=["month_interval","time","normalized_weight"]).to_csv(folder/"reference_quadrature.csv",index=False)
    pd.DataFrame(fine,columns=["time","F_reference","S_reference","I_reference","C_reference","weight"]).to_csv(folder/"reference_fine_states.csv",index=False)
    verification = pd.DataFrame(checks,columns=["month_interval","denominator_relative_error",
                                                "case_absolute_error","endpoint_state_absolute_error"])
    verification.to_csv(folder/"reference_verification.csv",index=False)
    (folder/"reference_metadata.txt").write_text(
        f"Province: {stem}\nReference source: inverse monthly case matching from local cases only\n"
        f"Nodes per month: {len(nodes)}\nMaximum case error: {verification.case_absolute_error.max():.12g}\n",
        encoding="utf-8")
    return verification


if __name__=="__main__":
    generate(Path(__file__).resolve().parent)
