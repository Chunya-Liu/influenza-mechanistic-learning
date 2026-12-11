# ============================================================

# ============================================================

using SymbolicRegression
using CSV, DataFrames
using Plots, Statistics
using BSON: @load
using Optimization, OptimizationOptimisers
using Zygote

@load "NN_SIR_data_for_SR.bson" NN_res S I

N_val = 115561000.0

function mse_loss(y_true, y_pred)
    n = length(y_true)
    return sum(abs2, y_true .- y_pred) / n
end

# ============================================================

# ============================================================

B_target = vec(NN_res)
S_vec = vec(S)
I_vec = vec(I)
n_B = length(B_target)

X_B = convert(Array{Float64}, vcat((S_vec ./ N_val)', I_vec'))

options_B = SymbolicRegression.Options(
    binary_operators = (+, -, *),        #, /
    npopulations = 50,    #50,
    ncyclesperiteration = 500,  #500,
    alpha = 0.100000f0,
    maxsize = 10,
)

hallOfFrame_B = EquationSearch(X_B, B_target, niterations = 100, options = options_B)

best_idx_B = argmin([m.loss for m in hallOfFrame_B.members])
best_member_B = hallOfFrame_B.members[best_idx_B]
B_sr_pred = best_member_B.tree(X_B)
mse_sr_B = mse_loss(B_target, B_sr_pred)
best_formula_B = string(best_member_B.tree)

function model_bilinear(u)
    pred = u[1] .* S_vec .* I_vec
    return sum(abs2, B_target .- pred) / n_B
end

function model_standard(u)
    pred = u[1] .* (S_vec ./ N_val) .* I_vec
    return sum(abs2, B_target .- pred) / n_B
end

optf_bilinear = OptimizationFunction((x, p) -> model_bilinear(x), Optimization.AutoZygote())
optprob_bilinear = OptimizationProblem(optf_bilinear, [1e-9])
sol_bilinear = solve(optprob_bilinear, ADAM(0.01), maxiters = 10000)

optf_standard = OptimizationFunction((x, p) -> model_standard(x), Optimization.AutoZygote())
optprob_standard = OptimizationProblem(optf_standard, [0.5])
sol_standard = solve(optprob_standard, ADAM(0.01), maxiters = 10000)

println("Incidence model fit results (MSE):")
println("  - Bilinear incidence: k = $(sol_bilinear.u[1]), MSE = $(model_bilinear(sol_bilinear.u))")
println("  - Standard incidence: k = $(sol_standard.u[1]), MSE = $(model_standard(sol_standard.u))")
println("  - Best symbolic regression fit: MSE = $mse_sr_B")
