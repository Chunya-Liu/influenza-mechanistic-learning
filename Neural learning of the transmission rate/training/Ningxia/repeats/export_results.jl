# Final export extension. No optimization; one final dense-save evaluation is made during the run.
function export_extended_results()
 function niters(solution)
  solution===nothing && return missing
  if hasproperty(solution,:stats)
   st=getproperty(solution,:stats)
   for key in (:iterations,:niterations,:nsteps)
    if hasproperty(st,key)
     value=getproperty(st,key)
     value isa Integer && return Int(value)
    end
   end
  end
  missing
 end
 solver_stat(key)=hasproperty(sol,:destats) && hasproperty(sol.destats,key) ? getproperty(sol.destats,key) : missing
 retcode(solution)=solution===nothing ? "not_run" :
  hasproperty(solution,:retcode) ? string(getproperty(solution,:retcode)) : "unavailable"
 feature_names=INPUT_MODE=="weather" ? ["TP_z","T_z","RH_z","SSRD_z"] :
  vcat(SCENARIO in (7,8) ? ["time_z","sin_12","cos_12"] :
   SCENARIO==6 ? ["time_z"] : ["time_raw"],
   INPUT_MODE=="time_weather" ? ["TP_z","T_z","RH_z","SSRD_z"] : String[])
 features_monthly=reduce(hcat,features.(t_data))
 Re=beta_result.*S./(N*GAMMA)
 beta_over_gamma=beta_result./GAMMA
 raw_weather=hcat([vec(Float64.(sheet[r])) for r in ("C2:C121","D2:D121","E2:E121","F2:F121")]...)
 settings["final_parameter_eltype"]=string(eltype(pfinal_cases))
 settings["feature_names"]=feature_names
 settings["time_center"]=59.5;settings["time_scale"]=34.6398133174
 settings["env_mu"]=env_mu;settings["env_sd"]=env_sd
 settings["initial_case_sse"]=initial_case_sse
 settings["measured_pretraining_seconds"]=pretraining_seconds
 settings["measured_main_training_seconds"]=elapsed
 settings["run_started_at_host_local"]=RUN_STARTED_AT
 settings["main_optimizer_retcode"]=retcode(result)
 settings["pretraining_optimizer_retcode"]=retcode(pre_result)
 settings["main_iterations_reported_by_optimizer"]=niters(result)
 settings["main_callback_count"]=length(losses_cases)
 settings["pretraining_callback_count"]=length(pre_losses)
 settings["negative_state_tolerance_persons"]=1e-4
 settings["first_case_point"]="imposed through initial conditions; excluded from fitted-case metrics"
 settings["fine_output_spacing_months"]=0.05
 settings["reproduction_indicator"]="Re=beta*S/(N*gamma); beta/gamma exported separately without claiming an autonomous basic reproduction number"
 settings["checkpoint_note"]="parameter checkpoints only; exact Adam-state restart is not supported"
 error_values=pred.-obs
 metric_values=Dict(
 "mse"=>mean(abs2,error_values),
 "bias"=>mean(error_values),
 "nrmse_mean_percent"=>100*sqrt(mean(abs2,error_values))/mean(obs),
 "smape_percent"=>100*mean(2 .* abs.(error_values)./max.(abs.(obs).+abs.(pred),eps(Float64))),
 "mape_positive_obs_percent"=>any(obs.>0) ? 100*mean(abs.(error_values[obs.>0])./obs[obs.>0]) : NaN,
 "n_zero_observed"=>count(==(0),obs),
 "pearson_r"=>std(obs)>0 && std(pred)>0 ? cor(obs,pred) : NaN,
 "initial_case_sse"=>initial_case_sse,
 "pretraining_seconds"=>pretraining_seconds,
 "main_iterations_requested"=>MAIN_ITERS,
 "main_callback_count"=>length(losses_cases),
 "main_iterations_reported_by_optimizer"=>niters(result),
 "pretrain_iterations_reported_by_optimizer"=>niters(pre_result),
 "ode_accepted_steps"=>solver_stat(:naccept),"ode_rejected_steps"=>solver_stat(:nreject),
 "ode_rhs_evaluations"=>solver_stat(:nf),
 "pretraining_iterations_requested"=>PRETRAIN_ITERS,
 "pretraining_callback_count"=>length(pre_losses),
 "solver_retcode"=>string(sol.retcode),
 "optimizer_retcode"=>retcode(result),
 "negative_state_tolerance_persons"=>1e-4,
 "states_nonnegative_within_tolerance"=>minimum(S)>=-1e-4 && minimum(I)>=-1e-4 && minimum(R)>=-1e-4,
 "observations_fitted"=>length(obs),
 "pretrain_final_mse"=>PRETRAIN_ITERS>0 ? pre_loss(pfinal_cases) : NaN)
 # This last field evaluates the FINAL network against the initialization target.
 metric_values["final_network_reference_mse"]=pop!(metric_values,"pretrain_final_mse")
 metric_values["pretrain_end_mse"]=PRETRAIN_ITERS>0 ? pre_loss(initial_parameters) : NaN
 for (key,value) in metric_values;metrics[!,Symbol(key)]=[value];end
 CSV.write(joinpath(OUT,"metrics.csv"),metrics)
 CSV.write(joinpath(OUT,"loss.csv"),DataFrame(callback=1:length(losses_cases),
  elapsed_seconds=main_callback_seconds,loss=losses_cases))
 CSV.write(joinpath(OUT,"pretrain_loss.csv"),DataFrame(callback=1:length(pre_losses),
  elapsed_seconds=pre_callback_seconds,loss=pre_losses))
 input_table=DataFrame(time=t_data)
 for (j,name) in enumerate(feature_names);input_table[!,Symbol(name)]=features_monthly[j,:];end
 CSV.write(joinpath(OUT,"network_inputs.csv"),input_table)
 series=CSV.read(joinpath(OUT,"series.csv"),DataFrame)
 series[!,:is_fitted_observation]=vcat(false,trues(length(obs)))
 series[!,:effective_reproduction_number]=Re
 series[!,:beta_over_gamma]=beta_over_gamma
 series[!,:cumulative_observed]=Cases_total
 series[!,:cumulative_predicted]=C
 for (j,name) in enumerate(("TP_raw","T_raw","RH_raw","SSRD_raw"));series[!,Symbol(name)]=raw_weather[:,j];end
 CSV.write(joinpath(OUT,"series.csv"),series)
 sr=DataFrame(time=t_data,beta=beta_result,incidence=NN_res,S=S,I=I,R=R,
  TP=AveTP,T=AveT,RH=AveH,SSRD=AveSSRD,effective_reproduction_number=Re)
 CSV.write(joinpath(OUT,"sr_data.csv"),sr)
 fine_t=collect(0.0:0.05:119.0)
 rule=CSV.read(joinpath(ROOT,"environment","quadrature_rule.csv"),DataFrame)
 quad_times=[(k-1).+rule.node for k in 1:119]
 export_times=sort(unique(vcat(fine_t,t_data,reduce(vcat,quad_times))))
 export_sol=nothing
 export_solve_seconds=@elapsed export_sol=solve(prob,Tsit5();u0=u0,p=pfinal_cases,
  saveat=export_times,reltol=1e-6,abstol=1e-8)
 SciMLBase.successful_retcode(export_sol) || error("Final high-resolution export solve failed")
 length(export_sol.t)==length(export_times) || error("Incomplete final export trajectory")
 export_states=Array(export_sol)
 all(isfinite,export_states) || error("Nonfinite final export trajectory")
 fine_indices=[searchsortedfirst(export_times,t) for t in fine_t]
 fine_states=export_states[:,fine_indices]
 month_indices=[searchsortedfirst(export_times,t) for t in t_data]
 settings["max_monthly_state_difference_in_export_solve"]=maximum(abs.(export_states[:,month_indices].-Array(sol)))
 settings["final_export_solver_seconds"]=export_solve_seconds
 settings["final_export_solver_retcode"]=string(export_sol.retcode)
 fine_beta=Float64.([beta_nn(t,pfinal_cases) for t in fine_t])
 fine_S=fine_states[1,:];fine_I=fine_states[2,:];fine_C=fine_states[3,:]
 fine_R=N.-fine_S.-fine_I
 all(isfinite,fine_beta) || error("Nonfinite fine-grid beta")
 fine_valid=minimum(fine_S)>=-1e-4 && minimum(fine_I)>=-1e-4 && minimum(fine_R)>=-1e-4
 metric_values["states_nonnegative_within_tolerance"]=metric_values["states_nonnegative_within_tolerance"] && fine_valid
 metrics[!,:states_nonnegative_within_tolerance]=[metric_values["states_nonnegative_within_tolerance"]]
 metrics[!,:fine_minS]=[minimum(fine_S)];metrics[!,:fine_minI]=[minimum(fine_I)];metrics[!,:fine_minR]=[minimum(fine_R)]
 metrics[!,:fine_negative_I_points]=[count(<(0),fine_I)]
 CSV.write(joinpath(OUT,"metrics.csv"),metrics)
 fine=DataFrame(time=fine_t,S=fine_S,I=fine_I,R=N.-fine_S.-fine_I,C=fine_C,
  beta=fine_beta,incidence=fine_beta.*fine_S.*fine_I./N,
  effective_reproduction_number=fine_beta.*fine_S./(N*GAMMA),
  TP=[env_interp[1](t) for t in fine_t],T=[env_interp[2](t) for t in fine_t],
  RH=[env_interp[3](t) for t in fine_t],SSRD=[env_interp[4](t) for t in fine_t])
 CSV.write(joinpath(OUT,"fine_series.csv"),fine)
 # Integrals below use the NEW fitted states, unlike fixed reference weights used in pretraining.
 mon=DataFrame(month_interval=Int[],time_mid=Float64[],time_end=Float64[],
  observed_cases=Float64[],predicted_cases=Float64[],F_integral_quadrature=Float64[],
  SI_over_N_integral=Float64[],beta_mon=Float64[],TP_mid=Float64[],T_mid=Float64[],
  RH_mid=Float64[],SSRD_mid=Float64[])
 for k in 1:119
  tq=quad_times[k]
  indices=[searchsortedfirst(export_times,t) for t in tq]
  us=export_states[:,indices]
  bq=Float64.([beta_nn(t,pfinal_cases) for t in tq])
  wq=us[1,:].*us[2,:]./N
  den=sum(rule.weight.*wq);num=sum(rule.weight.*bq.*wq)
  mid=k-0.5
  push!(mon,(k,mid,Float64(k),Cases_al[k+1],C[k+1]-C[k],num,den,
   den>0 ? num/den : NaN,env_interp[1](mid),env_interp[2](mid),
   env_interp[3](mid),env_interp[4](mid)))
 end
 CSV.write(joinpath(OUT,"monthly_aggregates.csv"),mon)
 settings["monthly_export_alignment"]="interval k=[k-1,k], observed case=Cases_al[k+1]; mid-month weather explicitly labelled"
 settings["max_quadrature_case_increment_difference"]=maximum(abs.(mon.F_integral_quadrature.-mon.predicted_cases))
 settings["main_best_recorded_sse"]=minimum(losses_cases)
 settings["main_best_recorded_callback"]=argmin(losses_cases)
 settings["final_parameters_are"]="best historical iterate returned by OptimizationOptimisers with save_best=true"
 settings["main_iterations_reported_by_optimizer"]=niters(result)
 settings["core_total_seconds_before_final_serialization"]=(time_ns()-RUN_START_NS)/1e9
 saved[:Re]=Re;saved[:beta_over_gamma]=beta_over_gamma
 saved[:training_seconds]=elapsed;saved[:pretraining_seconds]=pretraining_seconds
 saved[:fine_t]=fine_t;saved[:fine_states]=fine_states;saved[:fine_beta]=fine_beta
 saved[:export_times]=export_times;saved[:export_states]=export_states
 saved[:features_monthly]=features_monthly;saved[:feature_names]=feature_names
 saved[:env_mu]=env_mu;saved[:env_sd]=env_sd;saved[:weather_raw]=raw_weather
 saved[:main_callback_seconds]=main_callback_seconds;saved[:pre_callback_seconds]=pre_callback_seconds
 saved[:monthly_aggregates]=Dict(Symbol(name)=>mon[!,name] for name in names(mon))
 saved[:settings]=settings
 full=copy(saved)
 merge!(full,Dict(:pfinal_cases=>collect(pfinal_cases),
  :pfinal_optimizer_parameters=>collect(pfinal_optimizer_parameters),
  :initial_parameters=>collect(initial_parameters),
  :initial_random_parameters=>collect(initial_random_parameters),
  :st_cases=>st_cases,:entry_script_source=>read(ENTRY_SCRIPT_PATH,String)))
 BSON.bson(joinpath(OUT,"NN_SIR_data_for_SR.bson"),saved)
 BSON.bson(joinpath(OUT,"training_results.bson"),full)
 JLD2.jldsave(joinpath(OUT,"NN_params_for_sensitivity.jld2");pfinal_cases,pfinal_optimizer_parameters,st_cases,
  initial_parameters,initial_random_parameters,settings,ann_cases,env_mu,env_sd,
  Cases_origin,Cases_al,Cases_total,S,I,R,C,beta_result,NN_res,t_data,
  AveTP,AveT,AveH,AveSSRD,losses_cases,pre_losses,Re,beta_over_gamma,
  features_monthly,feature_names,raw_weather,main_callback_seconds,pre_callback_seconds,
  fine_t,fine_states,fine_beta,export_times,export_states)
 open(joinpath(OUT,"settings.txt"),"w") do io
  for (k,v) in sort(collect(settings),by=first);println(io,k," = ",v);end
 end
 runtime=DataFrame(stage=["pretraining","main_training","final_export_solve","core_to_export"],
  elapsed_seconds=[pretraining_seconds,elapsed,export_solve_seconds,(time_ns()-RUN_START_NS)/1e9],
  optimizer_retcode=[retcode(pre_result),retcode(result),string(export_sol.retcode),"not_applicable"])
 CSV.write(joinpath(OUT,"runtime.csv"),runtime)
 finite_states=all(isfinite,Array(sol))
 finite_states && metric_values["states_nonnegative_within_tolerance"] ||
  error("State validity failed; outputs retained for diagnosis, no completion marker written")
end

