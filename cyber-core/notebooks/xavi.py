import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from src.config import load_dataset, config

    return config, load_dataset, np, plt, sns


@app.cell
def _(config, plt, sns):
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 6)
    seed = config.random_seed


@app.cell
def _(load_dataset):
    # Load dataset
    data = load_dataset()
    data
    return (data,)


@app.cell
def _(data):
    print(f"Shape: {data.shape}\n")


@app.cell
def _(data, np):
    missing = (
        data.isna().sum()
        .rename("missing_count")
        .to_frame()
    )

    missing["missing_pct"] = (missing["missing_count"] / len(data) * 100).round(2)

    if np.all(missing["missing_count"] == 0):
        print(f"There are no missing values!")
    else:
        print(missing.sort_values("missing_count", ascending=False))

    print()
    print("Columns dtypes:")
    print(data.dtypes)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
