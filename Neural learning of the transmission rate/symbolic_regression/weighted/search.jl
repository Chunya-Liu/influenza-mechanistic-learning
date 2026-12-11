using CSV, DataFrames, Statistics, SymbolicRegression

const ROOT = @__DIR__
const NAMES = ["time_z", "sin12", "cos12", "TP_z", "T_z", "RH_z", "SSRD_z"]
const GROUPS = [[1,2,3], [4], [5], [6], [7]]
const STEP = 0.05

function mask(node)
    node.degree == 0 && return node.constant ? 0 : 1 << (Int(node.feature)-1)
    node.degree == 1 && return mask(node.l)
    return mask(node.l) | mask(node.r)
end

function objective(tree, data, options)
    p, ok = eval_tree_array(tree, data.X, options)
    ok && all(isfinite,p) || return Inf
    bits = mask(tree)
    missing_groups = count(g -> all(j -> (bits & (1 << (j-1))) == 0, g), GROUPS)
    return sum(data.weights .* abs2.(p-data.y))/sum(data.weights) + missing_groups
end

function main(province, label)
    d = CSV.read(joinpath(ROOT, "input", province*".csv"), DataFrame)
    X = permutedims(Matrix(select(d, NAMES)))
    y = d.beta
    scale = mean(y)
    out = mkpath(joinpath(ROOT, "results", label, province))
    smoke = label == "smoke"
    niter = smoke ? 3 : 200
    configs = smoke ? [("base",20,1:nrow(d),1:1)] :
        [("base",20,1:nrow(d),1:10), ("drop_first_year",20,13:nrow(d),1:3),
         ("drop_last_year",20,1:(nrow(d)-12),1:3), ("larger",25,1:nrow(d),1:3)]
    for (config, size_limit, window, seeds) in configs, seed in seeds
        prefix = joinpath(out, config*"_"*string(seed))
        isfile(prefix*"_status.csv") && continue
        println(province, " ", config, " seed ", seed); flush(stdout)
        opts = Options(binary_operators=(+,-,*), unary_operators=(),
            populations=smoke ? 4 : 30,
            ncycles_per_iteration=smoke ? 20 : 200, maxsize=size_limit,
            seed=seed, deterministic=true, optimizer_iterations=20,
            save_to_file=false, loss_function=objective)
        local_target = y[window]
        tail_count = floor(Int, length(window)/10)
        order = sortperm(local_target)
        weights = ones(length(window))
        weights[order[1:tail_count]] .= 2
        weights[order[end-tail_count+1:end]] .= 2
        hof = EquationSearch(X[:,window], local_target./scale; weights=weights, niterations=niter,
            options=opts, parallelism=:serial, progress=false, verbosity=0)
        candidates = DataFrame(id=Int[], expression=String[], complexity=Int[],
            rmse=Float64[], weighted_rmse=Float64[], eligible=Bool[], min_prediction=Float64[])
        preds = Dict{Int,Vector{Float64}}()
        changes = Dict{Int,Matrix{Float64}}()
        for id in findall(hof.exists)
            tree = hof.members[id].tree
            fitted, ok = eval_tree_array(tree, X, opts)
            ok && all(isfinite,fitted) || continue
            p = Float64.(fitted .* scale)
            response = zeros(8,length(y))
            time_x = copy(X)
            time_x[1,:] .+= 0.05/std(d.time)
            time_x[2,:] .= sin.(2pi.*(d.time .+ 0.05)./12)
            time_x[3,:] .= cos.(2pi.*(d.time .+ 0.05)./12)
            pt, timeok = eval_tree_array(tree,time_x,opts)
            eligible = timeok && all(isfinite,pt) && minimum(p)>=0 &&
                minimum(pt)>=0 && sqrt(mean(abs2,pt.*scale-p))/0.05 >= 1e-4 &&
                all(g -> any(j -> mask(tree.tree) & (1 << (j-1)) != 0, g), GROUPS)
            for j in 4:7, (offset, sign) in enumerate((-1,1))
                xp = copy(X)
                xp[j,:] .+= sign*STEP
                q, valid = eval_tree_array(tree,xp,opts)
                response[2*(j-4)+offset,:] = valid ? q.*scale-p : fill(NaN,length(y))
                eligible &= valid && all(isfinite,q) && minimum(q)>=0
            end
            for j in 1:4
                slope = (response[2*j,:]-response[2*j-1,:])/(2*STEP)
                eligible &= sqrt(mean(abs2,slope))>=1e-4
            end
            push!(candidates,(id,string_tree(tree,opts; variable_names=NAMES),
                compute_complexity(tree,opts),sqrt(mean(abs2,p[window]-y[window])),
                sqrt(sum(weights .* abs2.(p[window]-local_target))/sum(weights)),
                eligible, minimum(p)))
            if eligible
                preds[id]=p
                changes[id]=response
            end
        end
        CSV.write(prefix*"_candidates.csv",candidates)
        valid = filter(:eligible => identity,candidates)
        if !isempty(valid)
            selected = first(sort(filter(:weighted_rmse => <=(1.05*minimum(valid.weighted_rmse)),valid),
                [:complexity,:weighted_rmse,:id]))
            for id in valid.id
                CSV.write(prefix*"_curve_"*string(id)*".csv",
                    DataFrame(:time=>d.time,:beta=>y,:prediction=>preds[id],
                        [Symbol("delta_"*string(j))=>changes[id][j,:] for j in 1:8]...))
            end
            CSV.write(prefix*"_selected.csv",DataFrame([selected]))
        end
        CSV.write(prefix*"_status.csv",DataFrame(config=[config],seed=[seed],
            eligible=[nrow(valid)],first_month=[first(window)],last_month=[last(window)]))
    end
end

main(ARGS[1], length(ARGS)>1 ? ARGS[2] : "formal")
