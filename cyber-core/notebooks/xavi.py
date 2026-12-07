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
    from sklearn.model_selection import train_test_split

    return config, load_dataset, mo, np, plt, sns


@app.cell
def _(config, plt, sns):
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.grid"] = True
    SEED = config.random_seed


@app.cell
def _(load_dataset, mo):
    _data = load_dataset()
    _data["Target"] = (_data["ClassLabel"] != "Benign")
    data = _data.drop(columns=["ClassLabel", "Label"])
    del(_data)
    mo.vstack([
        mo.md(rf"**Dataset** with *{len(data)}* records."),
        mo.ui.table(data.head())
    ])
    return (data,)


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

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can conclude that the dataset has a relative low bias towards non-attacks, it is pretty balanced. This might indicate that the dataset has selected these observations in such a way that the attacks are overepresented (in comparison to reality). However, this will make the job of finding crucial data about cyber attacks and will let us train a robust model.
    """)


if __name__ == "__main__":
    app.run()
