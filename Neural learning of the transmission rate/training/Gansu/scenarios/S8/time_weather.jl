# Matches scenario 7; only beta pretraining is omitted. Main training: 5000 iterations.
const SCENARIO=8
const INPUT_MODE="time_weather"
# Shared training implementation. Run a scenario entry script, not this file directly.
using CSV, DataFrames, BSON, JLD2, XLSX, Statistics, Random, ComponentArrays
using OrdinaryDiffEq, Lux, Flux, Interpolations
using Optimization, OptimizationOptimisers
using SciMLSensitivity: ForwardDiffSensitivity
using SciMLBase
using Dates
const RUN_START_NS=time_ns()
const RUN_STARTED_AT=string(now())
isdefined(@__MODULE__, :SCENARIO) || error("Run a scenario entry script")
isdefined(@__MODULE__, :INPUT_MODE) || error("Missing input mode")
const ROOT = normpath(joinpath(@__DIR__,".."))
const ENTRY_SCRIPT_PATH=@__FILE__
const SEED = 714
const PRETRAIN_ITERS = SCENARIO==8 ? 0 : 2000
const MAIN_ITERS = 5000
const PRETRAIN_LR = 0.01
const MAIN_LR = 0.0001
# Province-specific baseline; all eight scenarios share these settings.
const PROVINCE="Gansu"
const DATA_STEM="gansu"
const N=25319000.0
const GAMMA=(1/3)*4.28
const OMEGA=0.14*4.28
const BASE_ACTIVATION_A=100.0
const BASE_OUTPUT_WEIGHT_FACTOR=0.01f0
const BETA_CAP=4.0f0
const REFERENCE_DESCRIPTION="inverse monthly case matching from local cases only; auxiliary initialization only"
const NAMES=["S1","S2","S3","S4","S5","S6","S7","S8"]


const MODES = Dict("time"=>"time","weather"=>"weather","time_weather"=>"time_weather")
const OUT = joinpath(ROOT,"outputs",NAMES[SCENARIO],MODES[INPUT_MODE])
isfile(joinpath(OUT,"training_complete.txt")) && error("Completed output exists; preserve it before rerunning")
mkpath(OUT)
Random.seed!(SEED)
rng=Random.default_rng()
sheet=XLSX.readxlsx(joinpath(ROOT,"environment",DATA_STEM*"_data.xlsx"))["Sheet1"]
smooth(x)=vcat(x[1],[(x[k-1]+x[k]+x[k+1])/3 for k in 2:length(x)-1],x[end])
Cases_origin=vec(Float64.(sheet["B2:B121"]))
Cases_al=smooth(Cases_origin)
Cases_total=cumsum(Cases_al)
t_data=collect(0.0:119.0)
AveTP=smooth(vec(Float64.(sheet["C2:C121"])))
AveT=smooth(vec(Float64.(sheet["D2:D121"])))
AveH=smooth(vec(Float64.(sheet["E2:E121"])))
AveSSRD=smooth(vec(Float64.(sheet["F2:F121"])))
weather=hcat(AveTP,AveT,AveH,AveSSRD)
env_mu=vec(mean(weather,dims=1));env_sd=vec(std(weather,dims=1))
all(env_sd .> 0) || error("Constant weather input")
env_interp=[linear_interpolation(t_data,weather[:,j],extrapolation_bc=Flat()) for j in 1:4]
time_features(t)=SCENARIO in (7,8) ? [(t-59.5)/34.6398133174,sin(2pi*t/12),cos(2pi*t/12)] :
 SCENARIO==6 ? [(t-59.5)/34.6398133174] : [t]
env_features(t)=([f(t) for f in env_interp].-env_mu)./env_sd
features(t)=INPUT_MODE=="time" ? time_features(t) : INPUT_MODE=="weather" ? env_features(t) :
 vcat(time_features(t),env_features(t))
const INPUT_DIM=length(features(0.0))
const A=BASE_ACTIVATION_A*(SCENARIO==1 ? 0.01 : SCENARIO==2 ? 0.1 : 1.0)
const B=A/2
sin_cases(x)=A*sin(0.068*x)+B*tanh(0.1*x)
ss(x)=ndims(x)==1 ?
 vcat(x[1:20],0.8.*tanh.(x[21:35]),0.5.*sin_cases.(x[36:50]),0.6.*tanh.(x[51:end])) :
 vcat(x[1:20,:],0.8.*tanh.(x[21:35,:]),0.5.*sin_cases.(x[36:50,:]),0.6.*tanh.(x[51:end,:]))
beta_activation(x)=BETA_CAP.*sigmoid.(x)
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
ann_cases=SCENARIO<=4 ? PiecewiseBetaNetwork(
 Lux.Dense(INPUT_DIM,64,sin_cases),Lux.Dense(64,1,softplus),ss) :
 Lux.Chain(Lux.Dense(INPUT_DIM,64,tanh),Lux.Dense(64,1,beta_activation))
p_cases,st_cases=Lux.setup(rng,ann_cases)
out_layer=SCENARIO<=4 ? p_cases.output : p_cases.layer_2
const OUTPUT_WEIGHT_FACTOR=SCENARIO==4 ? BASE_OUTPUT_WEIGHT_FACTOR/100f0 : BASE_OUTPUT_WEIGHT_FACTOR
out_layer.weight .*= OUTPUT_WEIGHT_FACTOR
out_layer.bias .= Float32(SCENARIO<=4 ? log(expm1(1.5)) : log(1.5/(BETA_CAP-1.5)))
initial_random_parameters=copy(ComponentArray(p_cases))
beta_nn(t,p)=ann_cases(features(t),p,st_cases)[1][1]
init_values=[beta_nn(t,ComponentArray(p_cases)) for t in t_data]
println("Scenario=",SCENARIO," mode=",INPUT_MODE," dimensions=",INPUT_DIM,
 " parameters=",length(initial_random_parameters))
println("Initial beta mean/min/max: ",mean(init_values)," / ",minimum(init_values)," / ",maximum(init_values))
flush(stdout)
pre_y=Float64[]
pre_features=zeros(Float64,INPUT_DIM,0)
pre_weight_matrix=zeros(Float64,0,0)
quadrature_nodes=0
if PRETRAIN_ITERS>0
 pre=CSV.read(joinpath(ROOT,"environment",DATA_STEM*"_beta_pretrain.csv"),DataFrame)
 qfile=joinpath(ROOT,"environment","reference_quadrature.csv")
 isfile(qfile) || error("Prepare and verify fixed reference weights before training")
 quad=CSV.read(qfile,DataFrame)
 pre_y=Float64.(pre.beta_mon)
 length(unique(quad.month_interval))==length(pre_y) || error("Reference intervals do not align")
 nrow(quad)%length(pre_y)==0 || error("Unequal reference node counts")
 quadrature_nodes=div(nrow(quad),length(pre_y))
 expected_months=repeat(collect(1:length(pre_y)),inner=quadrature_nodes)
 Int.(quad.month_interval)==expected_months || error("Reference node order differs from target order")
 pre_weight_matrix=reshape(Float64.(quad.normalized_weight),quadrature_nodes,:)
 all(isfinite,pre_weight_matrix) && all(pre_weight_matrix .>=0) || error("Invalid reference weights")
 maximum(abs.(vec(sum(pre_weight_matrix,dims=1)).-1))<1e-10 || error("Reference weights must sum to one per month")
 pre_features=reduce(hcat,features.(Float64.(quad.time)))
end
function weighted_monthly_beta(p)
 # Parameters remain Float32 in the optimizer. A temporary Float64 forward copy
 # matches Float64 quadrature inputs and avoids generic mixed-precision matrix products.
 forward_parameters=Float64.(p)
 values=reshape(ann_cases(pre_features,forward_parameters,st_cases)[1],quadrature_nodes,:)
 vec(sum(values.*pre_weight_matrix,dims=1))
end
pre_loss(p)=mean(abs2,weighted_monthly_beta(p).-pre_y)
pre_losses=Float64[]
pre_callback_seconds=Float64[]
pre_start_ns=Ref(time_ns())
pretraining_seconds=0.0
pre_result=nothing
function pre_callback(state,args...)
 l=pre_loss(state.u)
 isfinite(l) && all(isfinite,state.u) || error("Nonfinite pretraining loss or parameters")
 push!(pre_losses,l);push!(pre_callback_seconds,(time_ns()-pre_start_ns[])/1e9)
 if length(pre_losses)%100==0
  JLD2.jldsave(joinpath(OUT,"pretrain_checkpoint.jld2");parameters=state.u,
   losses=copy(pre_losses),elapsed_seconds=copy(pre_callback_seconds),scenario=SCENARIO,input_mode=INPUT_MODE)
 end
 if length(pre_losses)%100==0
  println("Pretraining ",length(pre_losses)," loss=",l);flush(stdout)
 end
 false
end
if PRETRAIN_ITERS>0
 preprob=Optimization.OptimizationProblem(
  Optimization.OptimizationFunction((p,x)->pre_loss(p),Optimization.AutoZygote()),ComponentArray(p_cases))
 pre_start_ns[]=time_ns()
 pretraining_seconds=@elapsed pre_result=Optimization.solve(preprob,OptimizationOptimisers.ADAM(PRETRAIN_LR),
  callback=pre_callback,maxiters=PRETRAIN_ITERS,save_best=true)
 initial_parameters=copy(pre_result.u)
else
 initial_parameters=copy(initial_random_parameters)
 println("No beta pretraining; fitting cases directly");flush(stdout)
end
u0=[N-Cases_al[1],Cases_al[1],Cases_total[1]]
function dynamics!(du,u,p,t)
 beta=beta_nn(t,p);F=beta*u[1]*u[2]/N
 du[1]=-F+OMEGA*(N-u[1]-u[2])
 du[2]=F-GAMMA*u[2]
 du[3]=F
end
prob=ODEProblem(dynamics!,u0,(0.0,119.0),initial_parameters)
function predict(p)
 try
  solve(prob,Tsit5();u0=u0,p=p,saveat=1,reltol=1e-6,abstol=1e-8,
   sensealg=ForwardDiffSensitivity())
 catch
  nothing
 end
end
function loss(p)
 sol=predict(p)
 sol===nothing && return 1e20
 sum(abs2,Cases_al[2:end].-diff(sol[3,:]))
end
losses_cases=Float64[]
main_callback_seconds=Float64[]
main_start_ns=Ref(time_ns())
function callback(state,args...)
 l=loss(state.u)
 isfinite(l) && all(isfinite,state.u) || error("Nonfinite case loss or parameters")
 l<1e20 || error("ODE prediction failed at a main-training callback; see checkpoint")
 push!(losses_cases,l);push!(main_callback_seconds,(time_ns()-main_start_ns[])/1e9)
 if length(losses_cases)%10==0
  println("Main training ",length(losses_cases)," SSE=",l);flush(stdout)
 end
 if length(losses_cases)%100==0
  JLD2.jldsave(joinpath(OUT,"checkpoint.jld2");parameters=state.u,losses=copy(losses_cases),
   scenario=SCENARIO,input_mode=INPUT_MODE,callback_index=length(losses_cases))
 end
 false
end
settings=Dict("province"=>PROVINCE,"data_stem"=>DATA_STEM,"beta_output_cap"=>BETA_CAP,
 "baseline_activation_A"=>BASE_ACTIVATION_A,"baseline_output_weight_factor"=>BASE_OUTPUT_WEIGHT_FACTOR,
 "scenario"=>SCENARIO,"input_mode"=>INPUT_MODE,"seed"=>SEED,
 "input_dimensions"=>INPUT_DIM,"hidden_units"=>64,
 "activation"=>(SCENARIO<=4 ? "original piecewise" : "tanh"),
 "A"=>(SCENARIO<=4 ? A : nothing),"B"=>(SCENARIO<=4 ? B : nothing),
 "output"=>(SCENARIO<=4 ? "softplus" : "$(BETA_CAP)*sigmoid"),"output_scale"=>1,
 "output_initial_weight_factor"=>OUTPUT_WEIGHT_FACTOR,"nominal_initial_beta"=>1.5,
 "pretrain_iterations"=>PRETRAIN_ITERS,"main_iterations"=>MAIN_ITERS,
 "pretrain_learning_rate"=>PRETRAIN_LR,"main_learning_rate"=>MAIN_LR,
 "parameter_eltype"=>string(eltype(initial_parameters)),"data_eltype"=>"Float64",
 "N"=>N,"gamma_per_month"=>GAMMA,"omega_per_month"=>OMEGA,
 "S0"=>u0[1],"I0"=>u0[2],"R0"=>0.0,"C0"=>u0[3],
 "weather_scaling"=>"z-score in every scenario",
 "pretraining_target"=>REFERENCE_DESCRIPTION,
 "pretraining_alignment"=>(PRETRAIN_ITERS>0 ? "reference S*I weighted monthly mean" : "not used"),
 "pretraining_quadrature_nodes_per_month"=>quadrature_nodes,
 "pretraining_reference_states"=>"fixed, verified against the source monthly beta",
 "evaluation"=>"full-period fit; no held-out validation")
JLD2.jldsave(joinpath(OUT,"initial_state.jld2");initial_random_parameters,initial_parameters,
 st_cases,settings,Cases_origin,Cases_al,Cases_total)
initial_case_sse=loss(initial_parameters)
println("Case SSE after pretraining = ",initial_case_sse);flush(stdout)
mainprob=Optimization.OptimizationProblem(
 Optimization.OptimizationFunction((p,x)->loss(p),Optimization.AutoZygote()),initial_parameters)
main_start_ns[]=time_ns()
elapsed=@elapsed result=Optimization.solve(mainprob,OptimizationOptimisers.ADAM(MAIN_LR),
 callback=callback,maxiters=MAIN_ITERS,save_best=true)
pfinal_optimizer_parameters=result.u
pfinal_cases=copy(pfinal_optimizer_parameters)
JLD2.jldsave(joinpath(OUT,"final_parameters.jld2");pfinal_cases,pfinal_optimizer_parameters,initial_parameters,
 initial_random_parameters,st_cases,settings,losses_cases,pre_losses)
sol=predict(pfinal_cases)
sol===nothing && error("Final trajectory invalid")
S=Float64.(sol[1,:]);I=Float64.(sol[2,:]);C=Float64.(sol[3,:]);R=N.-S.-I
beta_result=Float64.([beta_nn(t,pfinal_cases) for t in t_data])
NN_res=beta_result.*S.*I./N
pred_new_cases_complete=vcat(Cases_al[1],diff(C))
obs=Cases_al[2:end];pred=pred_new_cases_complete[2:end]
sse=sum(abs2,obs.-pred)
metrics=DataFrame(scenario=SCENARIO,input_mode=INPUT_MODE,seed=SEED,iterations=MAIN_ITERS,
 sse=sse,rmse=sqrt(mean(abs2,obs.-pred)),mae=mean(abs.(obs.-pred)),
 r2=1-sse/sum(abs2,obs.-mean(obs)),training_seconds=elapsed,
 minS=minimum(S),minI=minimum(I),minR=minimum(R),n_parameters=length(pfinal_cases))
saved=Dict{Symbol,Any}(:Cases_origin=>Cases_origin,:Cases_al=>Cases_al,:Cases_total=>Cases_total,
 :S=>S,:I=>I,:R=>R,:C=>C,:N=>N,:new_tspan=>t_data,:t_data=>t_data,
 :AveTP=>AveTP,:AveT=>AveT,:AveH=>AveH,:AveSSRD=>AveSSRD,
 :beta_result=>beta_result,:NN_res=>NN_res,:pred_new_cases_complete=>pred_new_cases_complete,
 :losses_cases=>losses_cases,:pretrain_losses=>pre_losses,:settings=>settings)
BSON.bson(joinpath(OUT,"NN_SIR_data_for_SR.bson"),saved)
full=copy(saved);full[:pfinal_cases]=collect(pfinal_cases)
full[:pfinal_optimizer_parameters]=collect(pfinal_optimizer_parameters)
full[:initial_parameters]=collect(initial_parameters)
full[:initial_random_parameters]=collect(initial_random_parameters)
BSON.bson(joinpath(OUT,"training_results.bson"),full)
JLD2.jldsave(joinpath(OUT,"NN_params_for_sensitivity.jld2");pfinal_cases,pfinal_optimizer_parameters,st_cases,
 initial_parameters,initial_random_parameters,settings,ann_cases,env_mu,env_sd,
 Cases_origin,Cases_al,Cases_total,S,I,R,C,beta_result,NN_res,t_data,
 AveTP,AveT,AveH,AveSSRD,losses_cases,pre_losses)
CSV.write(joinpath(OUT,"series.csv"),DataFrame(time=t_data,observed_raw=Cases_origin,
 observed_smoothed=Cases_al,monthly_predicted=pred_new_cases_complete,S=S,I=I,R=R,C=C,
 beta=beta_result,incidence=NN_res,TP=AveTP,T=AveT,RH=AveH,SSRD=AveSSRD))
CSV.write(joinpath(OUT,"loss.csv"),DataFrame(callback=1:length(losses_cases),loss=losses_cases))
CSV.write(joinpath(OUT,"pretrain_loss.csv"),DataFrame(callback=1:length(pre_losses),loss=pre_losses))
CSV.write(joinpath(OUT,"metrics.csv"),metrics)
open(joinpath(OUT,"settings.txt"),"w") do io
 for (k,v) in sort(collect(settings),by=first);println(io,k," = ",v);end
 println(io,"solver_retcode = ",sol.retcode)
 println(io,"checkpoint contains parameters, not exact Adam optimizer-state continuation")
end
include(joinpath(ROOT,"export_results.jl"))
export_extended_results()
write(joinpath(OUT,"training_complete.txt"),"All outputs saved; inspect runtime/metrics for optimizer status and convergence.")
println(metrics)
















