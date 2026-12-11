# Influenza modelling code

The code covers infection incidence and transmission rate learning for Gansu, Ningxia, Fujian and Guangdong. The README in each folder describes its scripts.

## Software environment

The archived Julia environment used **Julia 1.11.6**. Install the packages used by the scripts you plan to run in your own Julia environment. The versions below are those recorded in the archived environment.

Both workflows use BSON 0.3.9, CSV 0.10.16, ComponentArrays 0.15.37, DataFrames 1.8.2, Flux 0.16.10, Interpolations 0.16.2, JLD2 0.6.4, Lux 1.31.4, Optimization 5.5.1, OptimizationOptimisers 0.3.17, OrdinaryDiffEq 6.111.0, SciMLSensitivity 7.105.0, Statistics 1.11.1, SymbolicRegression 1.13.2, XLSX 0.11.4, Zygote 0.7.10.

The infection incidence scripts also use ForwardDiff 1.3.3, LaTeXStrings 1.4.0, Optimisers 0.4.7, Plots 1.41.6, StatsPlots 0.15.8. The transmission rate scripts also use SciMLBase 2.155.1.

The Python utilities require **Python 3.10 or later**. Their packages are listed in [requirements.txt](Neural%2520learning%2520of%2520the%2520transmission%2520rate/requirements.txt). The Julia version list records direct script dependencies. Transitive dependencies are resolved in the local environment.

