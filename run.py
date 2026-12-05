import os
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import r_regression

from src.data import load_data, split_and_scale
from src.model import ShallowNN, DeepNN, t_DeepNN
from src.train import train_model
from src.plot import plot_loss_curve, plot_metric_histogram

SEED = 0
SEEDS = [0, 1, 2, 3, 4]

NN_MODELS = ["ShallowNN", "DeepNN"] # lin_reg has no epochs, so no loss history

MODEL_NAMES = {
    "lin_reg": "Linear regression",
    "ShallowNN": "Shallow neural network",
    "DeepNN": "Deep neural network (untuned)",
    "DeepNN_tuned": "Deep neural network (tuned)",
}

# The untuned deep network, also the "baseline" tuning experiment
UNTUNED_DEEP = {"change": "baseline", "model": DeepNN, "hidden": (128, 64, 32), "weight_decay": 1e-2}

# DeepNN variants tried on the baseline features; the one with the lowest mean validation MSE is used
TUNING_EXPERIMENTS = [
    UNTUNED_DEEP,
    {"change": "dropout", "model": t_DeepNN, "hidden": (128, 64, 32), "weight_decay": 1e-2},
    {"change": "w_d_1e-5", "model": DeepNN, "hidden": (128, 64, 32), "weight_decay": 1e-5},
    {"change": "narrow_layers", "model": DeepNN, "hidden": (64, 32, 16), "weight_decay": 1e-2},
    {"change": "dropout_w_d_1e-5", "model": t_DeepNN, "hidden": (128, 64, 32), "weight_decay": 1e-5},
]


def evaluate(model, X_eval, y_eval, y_scaler):
    """
    Scores a trained network on X_eval and y_eval.

    Return:
        mse (float): MSE in eV², on the unscaled band gap
        mae (float): MAE in eV, on the unscaled band gap
        r2 (float): R² score
    """
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.from_numpy(X_eval).float())
    r2 = r2_score(y_eval, y_pred)
    y_true_ev, y_pred_ev = y_scaler.inverse_transform(y_eval), y_scaler.inverse_transform(y_pred)
    mse = mean_squared_error(y_true_ev, y_pred_ev)
    mae = mean_absolute_error(y_true_ev, y_pred_ev)
    return mse, mae, r2


def train_deep(config, seed, X_tr, y_tr, X_va, y_va):
    """
    Builds and trains the deep network described by `config` (an entry of TUNING_EXPERIMENTS).

    Return:
        model, history, epoch (as returned by train_model), run_time (seconds)
    """
    torch.manual_seed(seed)
    hidden = config["hidden"]
    dnn = config["model"](
        input_size=X_tr.shape[1],
        hidden1_size=hidden[0],
        hidden2_size=hidden[1],
        hidden3_size=hidden[2],
        output_size=1
    )
    start = time.perf_counter()
    model, history, epoch = train_model(dnn, X_tr, y_tr, X_va, y_va, weight_decay=config["weight_decay"])
    end = time.perf_counter()
    return model, history, epoch, np.round(end - start, 2)


def run_tuning(experiments, seeds, X_tr, y_tr, X_va, y_va, y_scaler):
    """
    Trains each deep network variant once per seed and scores it on the validation set.

    Return:
        runs (DataFrame): one row per variant and seed
        summary (DataFrame): mean and std over seeds per variant, sorted by validation MSE (best first)
        histories (dict): (change, seed) -> train/val loss history
    """
    rows = []
    histories = {}
    for exp in experiments:
        for seed in seeds:
            model, history, epoch, run_time = train_deep(exp, seed, X_tr, y_tr, X_va, y_va)
            histories[(exp["change"], seed)] = history
            mse, mae, r2 = evaluate(model, X_va, y_va, y_scaler)
            rows.append({"change": exp["change"], "seed": seed, "mse": mse, "mae": mae, "r2": r2,
                         "epoch": epoch, "run_time": run_time})
        print(f"Tuning experiment {exp['change']} completed")

    runs = pd.DataFrame(rows)
    summary = (runs.groupby("change", sort=False)
               .agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"),
                    mae_mean=("mae", "mean"), mae_std=("mae", "std"),
                    r2_mean=("r2", "mean"), r2_std=("r2", "std"),
                    epoch_mean=("epoch", "mean"))
               .sort_values("mse_mean")
               .reset_index())
    return runs, summary, histories


def make_results_table(metrics_by_feature_set):
    """
    Summarizes test metrics (dict: feature set -> output of run_models) as mean ± std over seeds.
    """
    summary = (pd.concat([m.assign(feature_set=name) for name, m in metrics_by_feature_set.items()])
               .groupby(["model", "feature_set"], sort=False)
               .agg(n_features=("n_features", "first"),
                    rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                    mae_mean=("mae", "mean"), mae_std=("mae", "std"),
                    r2_mean=("r2", "mean"), r2_std=("r2", "std"))
               .reset_index())
    results_table = pd.DataFrame({
        "Model": summary["model"].map(MODEL_NAMES),
        "Feature set": summary["feature_set"],
        "Features": summary["n_features"],
    })
    for metric, column in [("rmse", "Test RMSE (eV)"), ("mae", "Test MAE (eV)"), ("r2", "Test R²")]:
        results_table[column] = [
            f"{mean:.3f}" if np.isclose(std, 0) else f"{mean:.3f} ± {std:.3f}"
            for mean, std in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])
        ]
    return results_table.sort_values("Model", key=lambda m: m.map(list(MODEL_NAMES.values()).index),
                                     kind="stable")


def run_models(seeds, X_tr, y_tr, X_va, y_va, X_eval, y_eval, y_scaler, deep_configs):
    """
    Trains linear regression, ShallowNN, and each deep network in `deep_configs`
    (dict: model name -> entry of TUNING_EXPERIMENTS) once per seed.
    The validation set is used for early stopping, and the models are scored on X_eval and y_eval.

    Return:
        metrics (DataFrame): one row per model and seed
        histories (dict): (model name, seed) -> train/val loss history
    """
    metrics = pd.DataFrame(columns=["model", "n_features", "mse", "rmse", "mae", "r2", "seed", "epoch", "run_time"])
    histories = {}
    n_features = X_tr.shape[1]
    for seed in seeds:
        # Linear regression
        start = time.perf_counter()
        baseline = LinearRegression()
        baseline.fit(X_tr, y_tr)
        end = time.perf_counter()
        y_pred = baseline.predict(X_eval)
        y_true_ev, y_pred_ev = y_scaler.inverse_transform(y_eval), y_scaler.inverse_transform(y_pred)
        mse = mean_squared_error(y_true_ev, y_pred_ev)

        metrics.loc[len(metrics)] = {
            "model": "lin_reg",
            "n_features": n_features,
            "mse": mse,
            "rmse": np.sqrt(mse),
            "mae": mean_absolute_error(y_true_ev, y_pred_ev),
            "r2": r2_score(y_eval, y_pred),
            "seed": seed,
            "epoch": 0,
            "run_time": np.round(end - start, 2)
        }

        # Shallow NN
        torch.manual_seed(seed)
        snn = ShallowNN(
            input_size=n_features,
            hidden1_size=128,
            output_size=1
        )
        start = time.perf_counter()
        model, history, epoch = train_model(snn, X_tr, y_tr, X_va, y_va)
        end = time.perf_counter()
        histories[("ShallowNN", seed)] = history

        mse, mae, r2 = evaluate(model, X_eval, y_eval, y_scaler)
        metrics.loc[len(metrics)] = {
            "model": "ShallowNN",
            "n_features": n_features,
            "mse": mse,
            "rmse": np.sqrt(mse),
            "mae": mae,
            "r2": r2,
            "seed": seed,
            "epoch": epoch,
            "run_time": np.round(end - start, 2)
        }

        # Deep NNs
        for name, config in deep_configs.items():
            model, history, epoch, run_time = train_deep(config, seed, X_tr, y_tr, X_va, y_va)
            histories[(name, seed)] = history

            mse, mae, r2 = evaluate(model, X_eval, y_eval, y_scaler)
            metrics.loc[len(metrics)] = {
                "model": name,
                "n_features": n_features,
                "mse": mse,
                "rmse": np.sqrt(mse),
                "mae": mae,
                "r2": r2,
                "seed": seed,
                "epoch": epoch,
                "run_time": run_time
            }
        print(f"Seed: {seed} completed")
    return metrics, histories


def main():
    os.makedirs("./plots", exist_ok=True)
    os.makedirs("./results/initial", exist_ok=True)
    os.makedirs("./results/tuned", exist_ok=True)

    # Preliminary exploration
    X, y, X_df = load_data()

    clean_cols = []
    for c in X_df.columns:
        if X_df[c].isna().sum() <= 9:
            clean_cols.append(c)
    print(f"There are {len(clean_cols)} columns with 9 or less nans")

    X_clean = X_df[clean_cols].dropna(axis=0)
    print(f"{X_clean.shape[0]} samples with {X_clean.shape[1]} features after dropping nans")

    y_series = pd.DataFrame({"band_gap": y})
    y_clean = y_series.iloc[X_clean.index]

    fig, ax = plt.subplots()
    sns.histplot(data=y_clean, x="band_gap", ax=ax)
    ax.set_title("Band Gap Value Counts")
    ax.set_xlabel("Band Gap (eV)")
    fig.savefig("./plots/counts.png", dpi=150, bbox_inches="tight")
    print("band gap counts plot saved")
    print(f"Fraction of materials with a band gap of 0: {(y_clean['band_gap'] == 0).mean():.3f}")

    # Data processing
    X_tr, X_va, X_te, y_tr, y_va, y_te, y_scaler = split_and_scale(X_clean, y_clean, SEED)

    # Feature selection: filter pass, drop columns where a single value accounts for >= 95% of rows
    n_rows = X_tr.shape[0]
    dominance = [np.unique(X_tr[:, i], return_counts=True)[1].max() / n_rows for i in range(X_tr.shape[1])]
    near_constant_cols = [i for i, d in enumerate(dominance) if d >= 0.95]
    print(f"Dropping {len(near_constant_cols)} near-constant features: {list(X_clean.columns[near_constant_cols])}")

    X_tr_f = np.delete(X_tr, near_constant_cols, axis=1)
    X_va_f = np.delete(X_va, near_constant_cols, axis=1)
    X_te_f = np.delete(X_te, near_constant_cols, axis=1)

    # Feature selection: core selection, drop features with |Pearson r| < 0.05 against the band gap
    r = r_regression(X_tr_f, y_tr)
    low_coef = (abs(r) < 0.05)
    print(f"Dropping {low_coef.sum()} features with |Pearson r| < 0.05")

    X_tr_r = np.delete(X_tr_f, low_coef, axis=1)
    X_va_r = np.delete(X_va_f, low_coef, axis=1)
    X_te_r = np.delete(X_te_f, low_coef, axis=1)

    FEATURE_SETS = {
        "baseline": (X_tr, X_va, X_te),
        "filtered": (X_tr_f, X_va_f, X_te_f),
        "reduced": (X_tr_r, X_va_r, X_te_r),
    }

    # Initial models, scored on the validation set
    initial_metrics = {}
    initial_histories = {}
    for name, (X_train, X_val, X_test) in FEATURE_SETS.items():
        print(f"Training initial models on {name} features ({X_train.shape[1]} features)")
        metrics, histories = run_models(SEEDS, X_train, y_tr, X_val, y_va, X_val, y_va, y_scaler,
                                        {"DeepNN": UNTUNED_DEEP})
        metrics.to_csv(f"./results/initial/{name}_metrics.csv")
        initial_metrics[name] = metrics
        initial_histories[name] = histories
        print(f"Initial models trained on {name} features ({X_train.shape[1]} features)")

    fig, axes = plt.subplots(len(initial_histories), len(NN_MODELS), figsize=(12, 10))
    for row, (feature_set, histories) in zip(axes, initial_histories.items()):
        for ax, model_name in zip(row, NN_MODELS):
            plot_loss_curve(histories[(model_name, SEED)],
                            title=f"{model_name} - {feature_set} (seed {SEED})", ax=ax)
    fig.suptitle("MSE Loss Curves")
    fig.tight_layout()
    fig.savefig("./plots/pre_loss_curves.png", dpi=150, bbox_inches="tight")
    print("initial loss curves plot saved")

    # Tuning the DeepNN on the baseline features, which overfits, scored on the validation set
    tuning_runs, tuning_summary, tuning_histories = run_tuning(TUNING_EXPERIMENTS, SEEDS, X_tr, y_tr,
                                                               X_va, y_va, y_scaler)
    tuning_runs.to_csv("./results/tuning_runs.csv", index=False)
    tuning_summary.to_csv("./results/tuning_summary.csv", index=False)
    print(tuning_summary.round(4).to_string(index=False))

    best_change = tuning_summary["change"].iloc[0]
    tuned_deep = next(exp for exp in TUNING_EXPERIMENTS if exp["change"] == best_change)
    print(f"Selected tuning: {best_change} (lowest mean validation MSE)")

    methods = {change: tuning_histories[(change, SEED)] for change in tuning_summary["change"]}
    n_cols = 2
    n_rows = math.ceil(len(methods) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows), sharey=True, squeeze=False)
    for ax, (name, history) in zip(axes.ravel(), methods.items()):
        plot_loss_curve(history, title=f"DeepNN - {name} (seed {SEED})", ax=ax)
    for ax in axes.ravel()[len(methods):]:
        ax.remove()

    fig.suptitle("DeepNN tuning: MSE loss curves (baseline features)")
    fig.tight_layout()
    fig.savefig("./plots/tuning_loss_curves.png", dpi=150, bbox_inches="tight")
    print("tuning loss curves plot saved")

    # Final models, including the untuned and tuned deep networks, scored on the test set
    final_metrics = {}
    for name, (X_train, X_val, X_test) in FEATURE_SETS.items():
        print(f"Training final models on {name} features ({X_train.shape[1]} features)")
        metrics, histories = run_models(SEEDS, X_train, y_tr, X_val, y_va, X_test, y_te, y_scaler,
                                        {"DeepNN": UNTUNED_DEEP, "DeepNN_tuned": tuned_deep})
        metrics.to_csv(f"./results/tuned/{name}_metrics.csv")
        final_metrics[name] = metrics
        print(f"Final models trained on {name} features ({X_train.shape[1]} features)")

    # Results table
    results_table = make_results_table(final_metrics)
    results_table.to_csv("./results/results_table.csv", index=False)
    print(results_table.to_string(index=False))
    print("results table saved")

    # Results plots
    for metric in ["r2", "rmse", "mae", "run_time"]:
        plot_metric_histogram(metric, "./results/tuned", f"./plots/{metric}.png", titles=MODEL_NAMES)
        print(f"{metric} plot saved")

if __name__ == "__main__":
    main()
