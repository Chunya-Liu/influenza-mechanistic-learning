using OrdinaryDiffEq
using LinearAlgebra, Random, ComponentArrays
using Lux, Flux
using Optimization, OptimizationOptimisers
using ForwardDiff, Zygote
using Optimisers
using Plots, XLSX, Statistics
using BSON: @save
using JLD2
using SciMLSensitivity: ForwardDiffSensitivity
using Dates
using LaTeXStrings

rng = Random.default_rng()
Random.seed!(714)


el = XLSX.readxlsx("guangdong_data.xlsx")
sh = el["Sheet1"]

tspan = (0.0, 119.0)

Cases_origin = vec(Float64.(sh["B2:B121"]))
AveTP = vec(Float64.(sh["C2:C121"]))
AveT = vec(Float64.(sh["D2:D121"]))
AveH = vec(Float64.(sh["E2:E121"]))
AveSSRD = vec(Float64.(sh["F2:F121"]))


function smooth_data(data, window=3)
    n = length(data)
    result = copy(data)
    for i in 2:n-1
        result[i] = (data[i-1] + data[i] + data[i+1]) / 3.0
    end
    return result
end

Cases_al = smooth_data(Cases_origin)
AveTP = smooth_data(AveTP)
AveT = smooth_data(AveT)
AveH = smooth_data(AveH)
AveSSRD = smooth_data(AveSSRD)


Cases_temp = []
for i in 1:length(Cases_al)
    push!(Cases_temp, sum(Cases_al[1:i]))
end
Cases_total = convert(Array{Float64}, Cases_temp)


scatter(Cases_origin, label = "Cases", w = 3, xlabel = "Months", ylabel = "Numbers")
plot!(Cases_al, w = 3, label = "Smoothing")
savefig("Cases_guangdong.png")


p_env = plot(layout=(2,2), size=(1000,800))
plot!(p_env[1], AveTP, label="Precipitation (mm)", w=3, color=:blue)
plot!(p_env[2], AveT, label="Temperature (°C)", w=3, color=:red)
plot!(p_env[3], AveH, label="Humidity (%)", w=3, color=:green)
plot!(p_env[4], AveSSRD, label="Solar Radiation (W/m²)", w=3, color=:orange)
savefig("Env_guangdong_4vars.png")


sin_cases(x) = 1000* sin(0.068 * x) +500 * tanh(0.1* x) 

ss(x) = vcat(
    x[1:20],
    0.8 .* tanh.(x[21:35]),
    0.5 .* sin_cases.(x[36:50]),
    0.6 .* tanh.(x[51:end])
)

ann_cases = Lux.Chain(
    Lux.Dense(5, 64, sin_cases),
    ss,
    Lux.Dense(64, 1, softplus)
)
p_cases, st_cases = Lux.setup(rng, ann_cases)



using Interpolations

t_data = collect(0.0:1.0:119.0)
TP_interp = linear_interpolation(t_data, AveTP, extrapolation_bc=Flat())
T_interp = linear_interpolation(t_data, AveT, extrapolation_bc=Flat())
H_interp = linear_interpolation(t_data, AveH, extrapolation_bc=Flat())
SSRD_interp = linear_interpolation(t_data, AveSSRD, extrapolation_bc=Flat())


function get_env(t)
    TP_t = TP_interp(t)
    T_t = T_interp(t)
    H_t = H_interp(t)
    SSRD_t = SSRD_interp(t)
    return TP_t, T_t, H_t, SSRD_t
end


function model_cases(du, u, p, t)
    θ = if hasproperty(p, :u)
        p.u
    else
        p
    end


    TP_t, T_t, H_t, SSRD_t = get_env(t)
    

    input = [t, TP_t, T_t, H_t, SSRD_t]
    y = ann_cases(input, θ, st_cases)[1][1]
    

    y = max(y, 1e-8)
    
    du[1] = -y + 0.14 * 4.28 * (115561000.0 - u[1] - u[2])  # S
    du[2] = y - (1/3) * 4.28 * u[2]                        # I
    du[3] = y
end



prob_cases = ODEProblem(
    model_cases, 
    [115561000.0 - Cases_al[1]; Cases_al[1]; Cases_total[1]], 
    tspan, 
    ComponentArray(p_cases)
)


function train(θ)
    θ_raw = if hasproperty(θ, :u)
        θ.u
    else
        θ
    end
    
    try
        sol = solve(
            prob_cases, 
            Tsit5(),
            u0 = [115561000.0 - Cases_al[1]; Cases_al[1]; Cases_total[1]],
            p = θ_raw,
            saveat = 1,
            reltol = 1e-6,
            abstol = 1e-8,
            sensealg = ForwardDiffSensitivity()
        )
        return sol
    catch
        return nothing
    end
end


function loss(θ)
    θ_raw = if hasproperty(θ, :u)
        θ.u
    else
        θ
    end
    
    sol = train(θ_raw)
    
    if sol === nothing
        return 1e10
    end
    
    cumulative = sol[3, :]
    
    if length(cumulative) < length(Cases_total)
        return 1e10
    end
    
    pred_new_cases = diff(cumulative[1:length(Cases_total)])
    obs_new_cases = Cases_al[2:end]
    
    loss_value = sum(abs2, obs_new_cases .- pred_new_cases)
    
    return loss_value
end


losses_cases = []

function callback(θ, args...)
    θ_raw = if hasproperty(θ, :u)
        θ.u
    else
        θ
    end
    
    l = loss(θ_raw)
    push!(losses_cases, l)
    
    if length(losses_cases) % 10 == 0
        println("Iteration $(length(losses_cases)): Loss = $(l)")
    end
    
    return false
end


println("Starting training (time and meteorology)")

pinit_cases = ComponentArray(p_cases)
adtype = Optimization.AutoZygote()
optf_cases = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob_cases1 = Optimization.OptimizationProblem(optf_cases, pinit_cases)

train_time_val = @elapsed result_cases1 = Optimization.solve(
    optprob_cases1,
    OptimizationOptimisers.ADAM(0.035),
    callback = callback,
    maxiters = 5000
)
println("Training time: ", round(train_time_val, digits=2), " seconds")



pfinal_cases = result_cases1.u
println("Optimization complete")
println(pfinal_cases)


prob_cases2 = ODEProblem(
    model_cases, 
    [115561000.0 - Cases_al[1]; Cases_al[1]; Cases_total[1]], 
    tspan, 
    pfinal_cases
)
snn = solve(prob_cases2, Tsit5(), saveat = 1)


p1 = scatter(Cases_total, label = "Observed", w = 3, 
             xlabel = "Months", ylabel = "Cumulative Cases",
             title = "Cumulative Cases Fit (t + 4 Environmental Factors)")
plot!(p1, snn[3, :], label = "Predicted", w = 3, linestyle=:dash, color=:red)
savefig("cumulative_cases_t_4env.png")





pred_new_cases_complete = [snn[3, 1]; diff(snn[3, :])]


p2 = scatter(1:120, Cases_al, w = 3, label = "Observed", 
             xlabel = "Months", ylabel = "Monthly Cases",
             title = "Monthly Cases Fit (t + 4 Environmental Factors)",
             size=(800,400))
plot!(p2, 1:120, pred_new_cases_complete, w = 3, label = "Predicted", 
      linestyle=:dash, color=:red)
savefig("monthly_cases_t_4env_yes.png")


new_tspan = collect(0.0:1.0:119.0)
NN_result = []

for t in new_tspan
    TP_t, T_t, H_t, SSRD_t = get_env(t)
    input = [t, TP_t, T_t, H_t, SSRD_t]
    output = ann_cases(input, pfinal_cases, st_cases)[1][1]
    push!(NN_result, max(output, 1e-8))
end
NN_res = convert(Array{Float64}, NN_result)

gr(dpi=300)
default(
    framestyle = :box,
    grid = false,
    titlefontsize = 14,
    guidefontsize = 13,
    tickfontsize = 11,
    legendfontsize = 12,
    linewidth = 2.5,
    foreground_color_legend = nothing,
    background_color_legend = RGBA(1, 1, 1, 0.85),
    margin = 4Plots.mm,
)

p3 = plot(
    new_tspan, NN_res,
    label = L"\mathcal{F}_{\theta}^{\mathrm{NN}}(t, \mathbf{X}(t))",
    linewidth = 2.5,
    color = RGB(0.20, 0.45, 0.70),
    xlabel = "Month",
    ylabel = "Incidence rate  B(t)",
    legend = :topleft,
    size = (900, 450),
    title = "",
)
savefig("incidence_function.png")


function beta_learned(t)
    TP_t, T_t, H_t, SSRD_t = get_env(t)
    input = [t, TP_t, T_t, H_t, SSRD_t]
    y = ann_cases(input, pfinal_cases, st_cases)[1][1]
    return max(y, 1e-8)
end

function RecoverDE(du, u, p, t)
    β_t = beta_learned(t)
    du[1] = -β_t + 0.14 * 4.28 * (115561000.0 - u[1] - u[2])
    du[2] = β_t - (1/3) * 4.28 * u[2]
    du[3] = β_t
end

prob_re = ODEProblem(
    RecoverDE, 
    [115561000.0 - Cases_al[1]; Cases_al[1]; Cases_total[1]], 
    tspan
)
sol_re = solve(prob_re, Tsit5(), saveat = 1)


S = sol_re[1, :]
I = sol_re[2, :]
S = max.(S, 1)
I = max.(I, 1)


p4 = plot(S, label="S (Susceptible)", w=2, 
          xlabel="Months", ylabel="Population",
          title="SIR Compartments (t + 4 Env)", legend=:right)
plot!(p4, I, label="I (Infected)", w=2)
savefig("sir_compartments_t_4env.png")


p5 = plot(layout=(3,2), size=(1000,1200), 
          plot_title="Time & Environmental Factors vs Incidence Rate")
plot!(p5[1], new_tspan, label="Time (months)", w=2, color=:black, 
      ylabel="Time", legend=:none)
plot!(p5[2], AveTP, label="Precipitation (mm)", w=2, color=:blue, 
      ylabel="TP (mm)")
plot!(p5[3], AveT, label="Temperature (°C)", w=2, color=:red, 
      ylabel="T (°C)")
plot!(p5[4], AveH, label="Humidity (%)", w=2, color=:green, 
      ylabel="RH (%)")
plot!(p5[5], AveSSRD, label="Solar Radiation (W/m²)", w=2, color=:purple, 
      ylabel="SSRD (W/m²)", xlabel="Months")
plot!(p5[6], NN_res, label="B(t)", w=2, color=:orange, 
      ylabel="B(t)", xlabel="Months")
savefig("time_env_and_incidence_5inputs.png")

p_loss = plot(losses_cases, label="Training Loss", 
              xlabel="Iteration", ylabel="Loss", 
              w=2, yscale=:log10, 
              title="Training Loss (t + 4 Env)",
              legend=:topright)
savefig("loss_curve_t_4env.png")



obs  = Cases_al[2:end]
pred = pred_new_cases_complete[2:end]

final_loss = sum(abs2, obs .- pred)

mae_val  = mean(abs.(obs .- pred))
rmse_val = sqrt(mean((obs .- pred).^2))
mape_val = mean(abs.((obs .- pred) ./ (obs .+ 1e-8))) * 100

ss_res = sum((obs .- pred).^2)
ss_tot = sum((obs .- mean(obs)).^2)
r2_val = 1 - ss_res / ss_tot


open("metrics_t_4vars.txt", "w") do f
    println(f, "Model evaluation metrics (t+4env)")
    println(f, "="^50)
    println(f, "Training time: ", round(train_time_val,digits=2)," seconds")
    println(f, "Loss    : ", round(final_loss,digits=4))
    println(f, "MAE     : ", round(mae_val,digits=4))
    println(f, "RMSE    : ", round(rmse_val,digits=4))
    println(f, "MAPE    : ", round(mape_val,digits=2)," %")
    println(f, "R²      : ", round(r2_val,digits=4))
end





obs_new_cases  = Cases_al
pred_new_cases = pred_new_cases_complete
months = collect(1:length(obs_new_cases))

println("Observed new cases:")
println(obs_new_cases)

println("Predicted new cases:")
println(pred_new_cases)

XLSX.openxlsx("monthly_new_cases_t_4env.xlsx", mode="w") do xf
    sheet = xf[1]
    XLSX.rename!(sheet, "new_cases")

    sheet["A1"] = "Month"
    sheet["B1"] = "Observed_New_Cases"
    sheet["C1"] = "Predicted_New_Cases"

    for i in 1:length(months)
        sheet["A$(i+1)"] = months[i]
        sheet["B$(i+1)"] = obs_new_cases[i]
        sheet["C$(i+1)"] = pred_new_cases[i]
    end
end

println("Saved new case counts to monthly_new_cases_t_4env.xlsx")




N = 115561000.0


JLD2.@save "NN_params_for_sensitivity.jld2" pfinal_cases st_cases ann_cases N AveTP AveT AveH AveSSRD new_tspan TP_interp T_interp H_interp SSRD_interp

println("Saved fitted model parameters.")


using BSON: @save
@save "NN_SIR_data_for_SR.bson" Cases_total Cases_al Cases_origin NN_res AveTP AveT AveH AveSSRD S I new_tspan t_data losses_cases N

println("Saved data to NN_SIR_data_for_SR.bson")
println("   (Used for symbolic regression)")

println("\nComplete. Results saved.")
