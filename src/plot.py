from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS = ["lin_reg", "ShallowNN", "DeepNN"]
FEATURE_SETS = ["baseline", "filtered", "reduced"]


def load_metrics(results_dir=RESULTS_DIR):
    """Load all *_metrics.csv files into one DataFrame with a `feature_set` column."""
    frames = []
    for name in FEATURE_SETS:
        df = pd.read_csv(Path(results_dir) / f"{name}_metrics.csv", index_col=0)
        df["feature_set"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def plot_metric_histogram(metric="r2", results_dir=RESULTS_DIR, save_path=None):
    """Create a figure with one subplot per model comparing `metric` across feature sets.

    Each bar is the mean of `metric` over seeds, with error bars showing the std.
    `metric` must be a column of the metrics CSVs (e.g. "mse" or "r2").
    """
    df = load_metrics(results_dir)
    if metric not in df.columns:
        raise ValueError(f"Unknown metric '{metric}'. Choose from: {list(df.columns)}")

    fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 4))
    colors = plt.cm.tab10.colors

    for ax, model in zip(axes, MODELS):
        stats = (df[df["model"] == model]
                 .groupby("feature_set")[metric]
                 .agg(["mean", "std"])
                 .reindex(FEATURE_SETS))
        n_features = (df[df["model"] == model]
                      .groupby("feature_set")["n_features"].first()
                      .reindex(FEATURE_SETS))
        labels = [f"{fs}\n({n} feats)" for fs, n in zip(FEATURE_SETS, n_features)]

        bars = ax.bar(labels, stats["mean"], yerr=stats["std"].fillna(0),
                      capsize=5, color=colors[:len(FEATURE_SETS)], edgecolor="black")
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(model)
        ax.set_ylabel(metric.upper())
        ax.margins(y=0.15)

    fig.suptitle(f"{metric.upper()} by feature set (mean ± std over seeds)")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

def plot_error_comparison(history, title="Training vs validation error", ax=None,
                          log_scale=False, save_path=None):
    """Plot train and validation loss per epoch from the `history` returned by `train_model`.

    The epoch with the lowest validation loss (the weights `train_model` restores) is marked.
    Pass `ax` to draw into an existing subplot, e.g. to compare several models in one figure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    train_loss = history["train_loss"]
    val_loss = history.get("val_loss", [])
    epochs = range(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, label="Train")
    if val_loss:
        ax.plot(epochs, val_loss, label="Validation")
        best_epoch = min(range(len(val_loss)), key=val_loss.__getitem__) + 1
        ax.axvline(best_epoch, color="gray", linestyle="--",
                   label=f"Best val (epoch {best_epoch})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig