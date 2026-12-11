# Load a saved fitted predictor without including a training script or solving an ODE.
using BSON, Lux, Flux, ComponentArrays, Random, Interpolations, Statistics
struct PiecewiseBetaNetwork{H,O,F} <: Lux.AbstractLuxLayer
 hidden::H
 output::O
 transform::F
end
function Lux.initialparameters(rng::AbstractRNG,m::PiecewiseBetaNetwork)
 (hidden=Lux.initialparameters(rng,m.hidden),output=Lux.initialparameters(rng,m.output))
end
function Lux.initialstates(rng::AbstractRNG,m::PiecewiseBetaNetwork)
 (hidden=Lux.initialstates(rng,m.hidden),output=Lux.initialstates(rng,m.output))
end
function (m::PiecewiseBetaNetwork)(x,p,st)
 h,st_hidden=m.hidden(x,p.hidden,st.hidden)
 y,st_output=m.output(m.transform(h),p.output,st.output)
 y,(hidden=st_hidden,output=st_output)
end
function load_saved_predictor(folder::AbstractString)
 b=BSON.load(joinpath(folder,"training_results.bson"));s=b[:settings]
 scenario=Int(s["scenario"]);mode=String(s["input_mode"]);d=Int(s["input_dimensions"])
 cap=Float32(s["beta_output_cap"])
 if scenario<=4
  a=Float64(s["A"]);bb=Float64(s["B"])
  activation=x->a*sin(0.068*x)+bb*tanh(0.1*x)
  piecewise=x->ndims(x)==1 ?
   vcat(x[1:20],0.8.*tanh.(x[21:35]),0.5.*activation.(x[36:50]),0.6.*tanh.(x[51:end])) :
   vcat(x[1:20,:],0.8.*tanh.(x[21:35,:]),0.5.*activation.(x[36:50,:]),0.6.*tanh.(x[51:end,:]))
  network=PiecewiseBetaNetwork(Lux.Dense(d,64,activation),Lux.Dense(64,1,softplus),piecewise)
 else
  output=x->cap.*sigmoid.(x)
  network=Lux.Chain(Lux.Dense(d,64,tanh),Lux.Dense(64,1,output))
 end
 p0,st0=Lux.setup(MersenneTwister(Int(s["seed"])),network)
 parameters=eltype(b[:pfinal_cases]).(ComponentArray(p0))
 length(parameters)==length(b[:pfinal_cases]) || error("Saved parameter shape mismatch")
 parameters .= b[:pfinal_cases]
 state=get(b,:st_cases,st0)
 ts=Float64.(b[:t_data])
 env_series=[Float64.(b[k]) for k in (:AveTP,:AveT,:AveH,:AveSSRD)]
 interpolators=[linear_interpolation(ts,x,extrapolation_bc=Flat()) for x in env_series]
 mu=Float64.(b[:env_mu]);sd=Float64.(b[:env_sd])
 function inputs(t)
  tf=scenario in (7,8) ? [(t-59.5)/34.6398133174,sin(2pi*t/12),cos(2pi*t/12)] :
   scenario==6 ? [(t-59.5)/34.6398133174] : [t]
  ef=([f(t) for f in interpolators].-mu)./sd
  mode=="time" ? tf : mode=="weather" ? ef : vcat(tf,ef)
 end
 beta=t->network(inputs(t),parameters,state)[1][1]
 reproduced=Float64.([beta(t) for t in ts])
 rel=maximum(abs.(reproduced.-b[:beta_result]))/max(maximum(abs.(b[:beta_result])),eps(Float64))
 rel<1e-6 || error("Saved predictor does not reproduce saved beta: relative error=$rel")
 (beta=beta,inputs=inputs,parameters=parameters,network=network,state=state,
  settings=s,series=b,reproduction_relative_error=rel)
end

