"""Regenerate interval reference beta from the local case column."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

POPULATIONS = dict(gansu=25319000,ningxia=6795000,fujian=39454000,guangdong=115561000)
GAMMA, OMEGA = 4.28/3,.14*4.28


def read_cases(folder):
    source, = folder.glob("*_data.xlsx")
    stem = source.stem.removesuffix("_data")
    values = pd.read_excel(source,sheet_name="Sheet1",usecols="B",nrows=120).iloc[:,0].to_numpy(float)
    assert len(values)==120 and np.isfinite(values).all() and (values>=0).all() and values[0]>0
    cases = values.copy()
    cases[1:-1] = (values[:-2]+values[1:-1]+values[2:])/3
    return stem,cases,POPULATIONS[stem]


def solve_month(beta, s, i, n, dense=False):
    def rhs(_,u):
        s,i,_ = u
        flow = beta*s*i/n
        return -flow+OMEGA*(n-s-i),flow-GAMMA*i,flow
    result = solve_ivp(rhs,(0,1),[s,i,0.],rtol=1e-9,atol=1e-9,dense_output=dense)
    if not result.success or not np.isfinite(result.y).all():
        raise RuntimeError(result.message)
    return result


def generate(folder):
    stem,cases,n = read_cases(folder)
    s,i = n-cases[0],cases[0]
    rows = []
    for month,target in enumerate(cases[1:],1):
        def discrepancy(beta):
            return solve_month(beta,s,i,n).y[2,-1]-target
        upper = 2.
        while discrepancy(upper)<0:
            upper *= 2
            if upper>32:
                raise ValueError(f"{stem}: no root bracket for month {month}")
        beta = brentq(discrepancy,0,upper,xtol=1e-12)
        s,i,c = solve_month(beta,s,i,n).y[:,-1]
        rows.append((month,beta,target,c,s,i))
    frame = pd.DataFrame(rows,columns=["month_interval","beta_mon","observed_cases",
                                       "initialized_cases","S_end","I_end"])
    frame.to_csv(folder/f"{stem}_beta_pretrain.csv",index=False)
    return frame


if __name__=="__main__":
    print(f"Generated {len(generate(Path(__file__).resolve().parent))} monthly reference values")
