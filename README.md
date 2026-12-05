# Band Gap Prediction with Machine Learning

[Video link](https://drive.google.com/file/d/1llTDvG7tOlbIL2zM2SFMImmiV0eqT2r1/view?usp=sharing)

## The Question

In this project, I am to find out how accurately can machine learning predict a material's band gap from features of its chemical composition and structure, and how can selecting a smaller set of features affect model accuracy?

The band gap is the energy an electron needs to jump from the valence band to the conduction band, so it determines whether a material behaves as a conductor, semiconductor, or insulator.

## Data Exploration

The data has 5141 stable materials with 263 composition and structure features (Magpie elemental statistics and stoichiometry norms), however, many of the features are fill of NaN values. After deleting columns with more than 9 missing values, we keep 141 features. After dropping rows that still have missing values, we are left with 5131 materials.

![Band gap distribution](plots/counts.png)

The band gap distribution is heavily skewed: 77.8% of the materials have a band gap of 0 eV (metals). The data is split 70/15/15 into training, validation, and test sets, stratified by band gap (10 bins). The features and band gap are standardized using the training set.

## Initial Modeling

Three feature sets are compared:

- **baseline**: all 141 features
- **filtered**: drops 6 near-constant features, where a single value covers at least 95% of training rows (135 features)
- **reduced**: drops 21 features from the filtered set whose Pearson correlation with the band gap is below 0.05 in magnitude (114 features)

Each feature set is used to train three models:

- **Linear regression**
- **Shallow neural network**: one hidden layer of 128 units with dropout
- **Deep neural network**: three hidden layers of 128, 64, and 32 units

The networks are trained with Adam and MSE loss for up to 200 epochs, with early stopping on the validation loss (patience 30) and the best weights restored.

![Initial model loss curve](plots/pre_loss_curves.png)

The untuned deep network was slightly overfit, so it was tuned on the baseline features using the validation set. We chose to tune only DeepNN because it was the strongest of the three initial models. Each variant below was trained with the same 5 seeds, and the one with the lowest mean validation MSE was used for the final models:

| Deep network variant | Validation MSE (eV²) | Validation R² |
|---|---:|---:|
| Dropout (0.1 and 0.2 after the last two hidden layers) + weight decay 1e-5 | **0.175 ± 0.006** | **0.851 ± 0.005** |
| Weight decay 1e-5 (instead of 1e-2) | 0.175 ± 0.012 | 0.851 ± 0.010 |
| Untuned (weight decay 1e-2) | 0.190 ± 0.012 | 0.839 ± 0.010 |
| Narrower layers (64, 32, 16) | 0.191 ± 0.009 | 0.838 ± 0.008 |
| Dropout | 0.192 ± 0.014 | 0.837 ± 0.012 |

![Initial model loss curve](plots/tuning_loss_curves.png)

Lowering the weight decay helps by itself; dropout on its own and narrower layers do not. Dropout combined with the lower weight decay scores about the same as the lower weight decay alone, with half the spread between seeds, and was selected.

## Results

After running `run.py`, the final models give the following scores on the test set, which was not used for training, early stopping, or tuning. Both the untuned and the tuned deep network are included, to show the effect of tuning on unseen data.

Each neural network is trained with 5 random seeds, and its scores are the mean ± standard deviation across those runs. The RMSE and MAE are computed for each run and then averaged.

| Model | Feature set | Features | Test RMSE (eV) | Test MAE (eV) | Test R² |
|---|---|---:|---:|---:|---:|
| Linear regression | baseline | 141 | 0.763 | 0.460 | 0.488 |
| Linear regression | filtered | 135 | 0.763 | 0.460 | 0.488 |
| Linear regression | reduced | 114 | 0.768 | 0.461 | 0.481 |
| Shallow neural network | baseline | 141 | 0.640 ± 0.012 | 0.292 ± 0.012 | 0.640 ± 0.014 |
| Shallow neural network | filtered | 135 | 0.632 ± 0.011 | 0.285 ± 0.008 | 0.648 ± 0.012 |
| Shallow neural network | reduced | 114 | 0.640 ± 0.009 | 0.283 ± 0.007 | 0.640 ± 0.010 |
| Deep neural network (untuned) | baseline | 141 | 0.562 ± 0.033 | 0.209 ± 0.020 | 0.721 ± 0.033 |
| Deep neural network (untuned) | filtered | 135 | 0.533 ± 0.016 | 0.199 ± 0.009 | 0.750 ± 0.015 |
| Deep neural network (untuned) | reduced | 114 | 0.560 ± 0.008 | 0.216 ± 0.013 | 0.724 ± 0.008 |
| Deep neural network (tuned) | baseline | 141 | 0.483 ± 0.019 | 0.185 ± 0.007 | 0.794 ± 0.016 |
| Deep neural network (tuned) | filtered | 135 | **0.478 ± 0.012** | **0.184 ± 0.006** | **0.799 ± 0.010** |
| Deep neural network (tuned) | reduced | 114 | 0.513 ± 0.049 | 0.204 ± 0.014 | 0.767 ± 0.043 |

![Test R² by feature set](plots/r2.png)
![Test RMSE by feature set](plots/rmse.png)
![Test MAE by feature set](plots/mae.png)

The tuned deep network is the best model, with a test RMSE of about 0.48 eV compared with 0.76 eV for linear regression (37% lower). Tuning carries over to the test set: it lowers the deep network's test RMSE by 8–14% on every feature set (for example from 0.533 to 0.478 eV on the filtered features), a larger improvement than on the validation set. The MAE is much smaller than the RMSE for every model. If the errors were spread evenly, the RMSE would be only about 1.25 times the MAE; here it is about 1.7 times for linear regression and 2.5–2.7 times for the deep networks (for the tuned network on the filtered features, 0.478 vs. 0.184 eV). So most materials are predicted closely, and a small number of large errors dominate the RMSE. Tuning reduces the RMSE (8–14%) more than the MAE (6–12%), so it mainly shrinks those large errors.

Removing the near-constant features changes the scores very little, so those features carried almost no information. Removing the low-correlation features as well makes the deep network slightly worse and much less consistent between seeds. Features with little linear correlation with the band gap can still be useful to a nonlinear model.

All models score lower on the test set than on the validation set, including linear regression (R² of 0.571 on validation vs. 0.488 on test). Linear regression involves no tuning, so this gap reflects the test split being harder rather than the tuning overfitting to the validation set. With this in mind, it would be important to include cross validation to evaluate the model against different training and validation sets during future work on this data.

## How to run it

1. Create the environment:
   ```
   conda env create -f environment.yml
   conda activate band-gap-prediction
   ```
2. Get the data: 
   The data come from the [Materials Project](http://gen.materialsproject.org/). In its raw format, it includes the full crystal structure. Such data is difficult to analyze because of its complex geometrical nature. A user can request an API key and download the data and use well-established tools ([matminerLinks](https://hackingmaterials.lbl.gov/matminer/)) to produce summary statistics as a fixed-length vector of numbers. We will use a subset of the data, about 5000 materials which are stable and have <=2 elements. To get the data run `fetchdata.py` and save it as `data/features_1or2_stable.pkl`. The data file is not in this repository.
3. Run from the repository folder:
   ```
   python run.py
   ```
   This takes roughly 5–15 minutes on a laptop CPU. Figures go to `plots/` and tables to `results/`: `results_table.csv` is the summary table above, `results/initial/` has the validation scores of the untuned models, `tuning_summary.csv` and `tuning_runs.csv` have the validation scores of the tuning variants (averaged and per seed), and `results/tuned/` has the test scores of the final models, including the untuned and tuned deep networks, for every model and seed.

## What's in this repository

| Path | Contents |
|---|---|
| `fetchdata.py` | Fetches and saves the data. |
| `run.py` | The analysis, start to finish. The one file to run. |
| `src/data.py` | Loading the data, and the stratified train/validation/test split and scaling |
| `src/model.py` | The shallow, deep, and tuned deep neural networks |
| `src/train.py` | Training with early stopping |
| `src/plot.py` | The figures |
| `plots/` | Figures made by `run.py` |
| `results/` | Results tables made by `run.py` |
| `environment.yml` | The packages needed |
