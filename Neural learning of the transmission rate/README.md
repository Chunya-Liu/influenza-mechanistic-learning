# Neural learning of the transmission rate

Transmission rate training and symbolic regression for Gansu, Ningxia, Fujian and Guangdong.

## Training

- `run_training.py` selects and runs training scripts by region and scenario.
- `time.jl` trains the model using time alone.
- `weather.jl` trains the model using the four meteorological variables.
- `time_weather.jl` trains the model using time and the four meteorological variables.
- `repeat_*.jl` repeat the S7 joint input fit with different random seeds.
- `generate_reference_beta.py` estimates monthly reference transmission rates from case data for pretraining.
- `prepare_reference_weights.py` computes the quadrature weights used in pretraining.
- `export_results.jl` saves the fitted transmission rates, case series, compartment states and fit metrics.
- `load_saved_model.jl` loads a fitted network and checks that it reproduces the saved transmission rates.

## Symbolic regression

- `prepare_inputs.py` computes the mean transmission rate across repeated S7 fits and prepares the predictor variables.
- `weighted/search.jl` searches for expressions using a loss that gives more weight to peaks and troughs.
- `unweighted/search.jl` searches for expressions using equal weights for all months.
- `plot_results.py` summarizes the searches and plots the fits and robustness results.
- `weighted/compare.py` compares the weighted and unweighted fits.

