# Foam Core Post-Processing

This repository contains the post-processing workflow used to analyze foam-core experiments and generate the main figures from a previously computed Pareto front.

The repository is prepared to run with configuration files that contain only variables and with the provided Pareto files for:

- `experiment1`
- `experiment3`

Experimental pressure files are not included in the public package. By default, each input file sets `ARQ_DP_EXP = None`, so the code can run model simulation and post-processing from an existing `.npz` Pareto file. Running a new fit with `--run-fit` requires experimental pressure data, either as a raw pressure file or as a precomputed moving-average file.

## Repository Structure

- `main_postprocess.py`: main entry point
- `input/`: experiment configuration files with variables
- `results/experiment1/pareto_core18.npz`: Pareto front for experiment 1
- `results/experiment3/pareto_core16.npz`: Pareto front for experiment 3
- `core/`: numerical and plotting modules
- `config/`: configuration loader

## Requirements

- Python 3.10+
- Installed Python packages required by the codebase

At minimum, the code imports:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`

Depending on your environment, the optimization and ODE modules may also require additional packages already used by the project.

## How to Run

All commands below should be executed from the repository root.

### Run the Optimization

If you want to run the multi-objective fit instead of using a precomputed Pareto file, use `--run-fit`.

Important: `--run-fit` requires `ARQ_DP_EXP` to point to a local pressure file. That file can contain either:

- raw experimental pressure data, with `dp_processing = "raw"` or `dp_processing = "moving_average"`
- pressure data that is already a moving average, with `dp_processing = "precomputed_moving_average"`

If no experimental or moving-average pressure file is available, keep `ARQ_DP_EXP = None` and run only the simulation/post-processing with an existing `.npz` Pareto file.

Example for experiment 1:

```bash
python main_postprocess.py \
  --config input/input_experiment1.dat \
  --run-fit
```

Example for experiment 3:

```bash
python main_postprocess.py \
  --config input/input_experiment3.dat \
  --run-fit
```

This will:

- run the NSGA-II optimization
- create a new timestamped output directory inside `results/`
- save the Pareto front `.npz`
- generate the post-processing figures using the selected solution

If you want to run the fit and also force specific selection weights for the final chosen solution, use:

```bash
python main_postprocess.py \
  --config input/input_experiment1.dat \
  --run-fit \
  --weights 0.2 0.2 0.6 \
  --method sum
```

### Experiment 1

This uses the precomputed `.npz` file and does not require an experimental pressure file:

```bash
python main_postprocess.py \
  --config input/input_experiment1.dat \
  --weights 0.2 0.2 0.6 \
  --method sum \
  --npz-path results/experiment1/pareto_core18.npz
```

### Experiment 3

This uses the precomputed `.npz` file and does not require an experimental pressure file:

```bash
python main_postprocess.py \
  --config input/input_experiment3.dat \
  --weights 0.8 0.1 0.1 \
  --method sum \
  --npz-path results/experiment3/pareto_core16.npz
```

## Weights Used for the Article Results

The article results were generated with the following objective weights:

- `experiment1`: `0.2 0.2 0.6`
- `experiment3`: `0.8 0.1 0.1`

## Output

The post-processing generates the selected solution summary and the figures requested in the current workflow, including:

- Pareto plots
- `dp_EDO.pdf`
- `q_total.pdf`
- `q_water.pdf`
- `q_int.pdf`
- `qg_out.pdf`
- `vol.pdf`
- `pressure_profiles.pdf`
- `saturation_profiles.pdf`
- `pressure_drop_intervals_vs_model_estacionario.pdf`
- `production_water_gas.pdf`
- `comp_vg_saidapistao.pdf`
- `comp_vg_entradacore.pdf`

The generated files are written to the output directory associated with the selected run.

## Adding a New Experiment

To run another experiment of the same type, create a new configuration file in `input/` with:

- the experiment physical parameters
- `ARQ_DP_EXP = None` for model-only post-processing, or a local pressure file path if you will run a new fit
- `percentiles`
- `fg_labels`
- optional plotting and weighting settings

Then run:

```bash
python main_postprocess.py \
  --config input/your_experiment.dat \
  --run-fit
```

Or, if you already have a Pareto file:

```bash
python main_postprocess.py \
  --config input/your_experiment.dat \
  --weights W1 W2 W3 \
  --method sum \
  --npz-path path/to/your_pareto_file.npz
```

The code now requires `percentiles` and `fg_labels` to be defined explicitly in the configuration file.

## Optional Experimental Pressure File

Keep `ARQ_DP_EXP = None` when the repository can only contain input variables. To use local experimental data, set:

```python
ARQ_DP_EXP = "path/to/local_pressure_file.dat"
dp_processing = "raw"
```

The pressure file must contain the columns `Tempo (s)` and `Pressão (MPa)`.

This is enough for simulation/post-processing from a `.npz` file:

```python
ARQ_DP_EXP = None
```

This is not enough for a new optimization with `--run-fit`; fitting requires at least one pressure curve, either raw experimental data or moving-average data.

To calculate a moving average from that local file:

```python
ARQ_DP_EXP = "path/to/local_pressure_file.dat"
dp_processing = "moving_average"
dp_smoothing_window = 150
```

No separate preprocessing script is required. When `dp_processing = "moving_average"`, the moving average is computed directly by the data loader during the run.

If the local file is already a moving-average curve, use:

```python
ARQ_DP_EXP = "path/to/local_moving_average_file.dat"
dp_processing = "precomputed_moving_average"
```
