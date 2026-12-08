import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from src.config import load_dataset, config
    from sklearn.model_selection import train_test_split

    return config, load_dataset, mo, np, plt, sns


@app.cell(hide_code=True)
def _(config, plt, sns):
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.grid"] = True
    SEED = config.random_seed


@app.cell(hide_code=True)
def _(load_dataset, mo):
    data = load_dataset()
    data["Target"] = (data["ClassLabel"] != "Benign")
    data = data.drop(columns=["ClassLabel", "Label"])
    data = data.drop_duplicates(ignore_index=True)
    mo.vstack([
        mo.md(rf"**Dataset** with *{len(data)}* records."),
        mo.ui.table(data.head())
    ])
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Duplicate data**
    With such a large dataset, it is crucial to erase and remove all data which is not useful. That might be because it is duplicated, undefined etc. Since the dataset has been previously been cleaned, we will just focus on removing duplicates
    """)


@app.cell(hide_code=True)
def _(data):
    _benign_cols = data[data["Target"] == 0]
    _malicious_cols = data[data["Target"] == 1]

    #  Benign
    if not _benign_cols.duplicated().any():
        print(f"All {len(_benign_cols)} benign columns are unique.")
    else:
        print(f"There are duplicates in benign columns.")
        print(_benign_cols[_benign_cols.duplicated()])

    print("=" * 50)

    #  Malicious
    if not _malicious_cols.duplicated().any():
        print(f"All {len(_malicious_cols)} malicious columns are unique.")
    else:
        print(f"There are duplicates in malicious columns.")
        print(_malicious_cols[_malicious_cols.duplicated()])

    del(_benign_cols)
    del(_malicious_cols)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Attack proportion**

    It is always useul to test if we are facing an unbalanced dataset or not. If the proportion of malicious attacks is too small, i.e it is close to 0.0%, we will need to take into account some data transformations and techniques.
    """)


@app.cell(hide_code=True)
def _(data, mo, np, sns):
    _n_entries = len(data)
    _malicious = len(data["Target"].filter(cond=data["Target"] == 1))
    _benign = _n_entries - _malicious

    _ratio = np.round(_benign / _malicious, 2)
    _perc_mal = np.round(_malicious / _n_entries * 100, 2)
    _perc_ben = 1 - _perc_mal

    _fig = sns.countplot(x="Target", data=data)
    _fig.set_xlabel("Is an attack?")
    _fig.set_ylabel("Frequency")
    _fig.set_title("Number of detected attacks")

    mo.vstack([
        mo.md(rf"From all the entries in the dataset, there are *{_benign}* which are benign and *{_malicious}*" 
             + rf" which are malicious. This gives a ratio of **{_ratio}** legitimate connections for every ilegitimate one. From another point of view, **{_perc_mal}%** of the recorded connections were part part of an attack of some kind." ),
        _fig
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can conclude that the dataset has a relative low bias towards non-attacks, it is pretty balanced. This might indicate that the dataset has selected these observations in such a way that the attacks are overepresented (in comparison to reality). However, this will make the job of finding crucial data about cyber attacks and will let us train a robust model.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Correlation Matrix**

    The raw dataset contains **58** columns. This is a high number of features and will make computations and analysis harder. A naive solution might be to take the highest correlated features and drop the others.
    """)


@app.cell
def _(data, mo, plt, sns):
    correlation_matrix = data.corr()

    plt.figure(figsize=(10,8))
    _ax = sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".1f", linewidths=.25)
    _ax.set_title("Correlation between features")

    mo.vstack([
        _ax,
        correlation_matrix["Target"].drop("Target").sort_values(ascending=False)
    ])
    return (correlation_matrix,)


@app.cell
def _(correlation_matrix):
    _feats = list(correlation_matrix["Target"].sort_values(ascending=False).axes[0])
    _vals = list(correlation_matrix["Target"].sort_values(ascending=False).values)

    positive_correlation_features = []
    for _f, _v in zip(_feats, _vals):
        if (_v > 0.05):
            positive_correlation_features.append(_f)
    positive_correlation_features


app._unparsable_cell(
    r"""
    positive_correlation_features = [_f for _f in _correlation_matrix["Target"].axes[0] if
    """,
    name="_",
)


if __name__ == "__main__":
    app.run()
