"""Prepare fixed reference weights from this province's existing inverse-beta baseline.
No parameter fitting, no neural-network training, and no new beta estimation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, trapezoid
ROOT=Path(__file__).resolve().parent
files=list(ROOT.glob("*_data.xlsx"))
assert len(files)==1
stem=files[0].stem.replace("_data","")
populations={"fujian":39454000.0,"guangdong":115561000.0,"ningxia":6795000.0}
N=populations[stem]
gamma,omega=(1/3)*4.28,0.14*4.28
table=pd.read_excel(files[0],sheet_name="Sheet1")
raw=table.iloc[:120,1].to_numpy(dtype=float)
cases=raw.copy();cases[1:-1]=(raw[:-2]+raw[1:-1]+raw[2:])/3
target=pd.read_csv(ROOT/(stem+"_beta_pretrain.csv"))
assert len(target)==119
assert np.array_equal(target.month_interval.to_numpy(),np.arange(1,120))
rule=pd.read_csv(ROOT/"quadrature_rule.csv")
nodes,weights=rule.node.to_numpy(),rule.weight.to_numpy()
state=np.array([N-cases[0],cases[0],0.0])
quad_rows=[];fine_rows=[];checks=[]
cumulative=cases[0]
for k,row in target.iterrows():
 beta=float(row.beta_mon)
 initial=state.copy();initial[2]=0.0
 def rhs(t,u):
  flow=beta*u[0]*u[1]/N
  return [-flow+omega*(N-u[0]-u[1]),flow-gamma*u[1],flow]
 sol=solve_ivp(rhs,[0,1],initial,rtol=1e-9,atol=1e-9,dense_output=True)
 if not sol.success:raise RuntimeError(sol.message)
 state=sol.y[:,-1]
 uq=sol.sol(nodes);wq=uq[0]*uq[1]/N
 raw_weights=weights*wq
 if np.any(raw_weights<=0):raise RuntimeError("Reference weight is not positive")
 normalized=raw_weights/raw_weights.sum()
 for t,w in zip(nodes,normalized):quad_rows.append((k+1,k+t,w))
 grid=np.linspace(0,1,201);u=sol.sol(grid)
 w=u[0]*u[1]/N;flow=beta*w
 dense_den=trapezoid(w,grid);quad_den=raw_weights.sum()
 den_error=abs(quad_den-dense_den)/dense_den
 case_error=abs(state[2]-cases[k+1])
 state_error=max(abs(state[0]-float(row.S_end)),abs(state[1]-float(row.I_end)))
 beta_error=abs(np.dot(weights,beta*wq)/quad_den-beta)
 if den_error>5e-4 or case_error>1e-3 or state_error>1e-3 or beta_error>1e-10:
  raise RuntimeError((stem,k+1,den_error,case_error,state_error,beta_error))
 checks.append((k+1,den_error,case_error,state_error,beta_error))
 for j,t in enumerate(grid):
  if k and j==0:continue
  fine_rows.append((k+t,flow[j],u[0,j],u[1,j],cumulative+u[2,j],w[j]))
 cumulative+=state[2]
pd.DataFrame(quad_rows,columns=["month_interval","time","normalized_weight"]).to_csv(ROOT/"reference_quadrature.csv",index=False)
pd.DataFrame(fine_rows,columns=["time","F_reference","S_reference","I_reference","C_reference","weight"]).to_csv(ROOT/"reference_fine_states.csv",index=False)
check=pd.DataFrame(checks,columns=["month_interval","denominator_relative_error","case_absolute_error","endpoint_state_absolute_error","weighted_beta_absolute_error"])
check.to_csv(ROOT/"reference_verification.csv",index=False)
message=(f"Province: {stem}\nReference source: existing province-specific inverse monthly beta baseline\n"
 "SIRS reference trajectory uses each stored interval beta, original N/gamma/omega and S0=N-I0,R0=0\n"
 "No transplantation of Gansu beta or reference states\nReference weights S*I/N, no state floor\n"
 f"Quadrature nodes per month: {len(nodes)}\n"
 f"Maximum denominator relative error: {check.denominator_relative_error.max():.12g}\n"
 f"Maximum case reproduction error: {check.case_absolute_error.max():.12g}\n"
 f"Maximum endpoint state reproduction error: {check.endpoint_state_absolute_error.max():.12g}\n"
 f"Maximum weighted beta reproduction error: {check.weighted_beta_absolute_error.max():.12g}\n"
 "This script does not optimize or train a neural network.\n")
(ROOT/"reference_metadata.txt").write_text(message,encoding="utf-8")
print(message,flush=True)

