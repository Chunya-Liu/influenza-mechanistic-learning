# Neural learning of infection incidence

Infection incidence modelling for Gansu, Ningxia, Fujian and Guangdong.

## Training

- `t.jl` trains the incidence UDE model using time alone.
- `4meteorology.jl` trains the model using four meteorological variables.
- `t+4meteorology.jl` trains the model using time and the four meteorological variables together.
- `*_data.xlsx` contains monthly influenza cases and meteorological inputs for each region.

## Saved results and analysis

- `NN_params_for_sensitivity.jld2` stores the fitted neural network parameters and model inputs.
- `NN_SIR_data_for_SR.bson` contains the learned incidence and the reconstructed susceptible and infectious populations.
- `symbolic_regression_analysis.jl` learns expressions for incidence using the reconstructed susceptible fraction and infectious population. It compares the fits with bilinear and standard incidence functions.

