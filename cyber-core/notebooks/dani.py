import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    return pd, plt, sns


@app.cell
def _(pd):
    dataset = pd.read_csv("dataset/cybersecurity.csv")

    print("Dataset first rows")
    dataset.head()
    return (dataset,)


@app.cell
def _(dataset):
    print(f'Dataset has {dataset.shape[0]} rows and {dataset.shape[1]} columns')


@app.cell
def _(dataset):
    dataset.info()


@app.cell
def _(dataset):
    dataset.isnull().sum()


@app.cell
def _(dataset):
    dataset.duplicated().sum()


@app.cell
def _(dataset):
    dataset.columns.tolist()


@app.cell
def _(dataset, plt):
    dataset.hist(figsize=(14,10))
    plt.tight_layout()
    plt.show()


@app.cell
def _(dataset, plt, sns):
    sns.heatmap(
        dataset.select_dtypes(include="number").corr(),
        annot=True,
        cmap="coolwarm"
    )
    plt.show()


@app.cell
def _(dataset):
    dataset["label"].value_counts()


@app.cell
def _(dataset):
    dataset["attack_type"].value_counts()


@app.cell
def _(dataset, plt, sns):
    attacks = dataset[dataset["label"] == 1]

    sns.countplot(
        data = attacks["attack_type"],
        order = attacks["attack_type"].value_counts().index
    )
    plt.title("Distribuició d'atacs")
    plt.xlabel("Nombre d'atacs")
    plt.ylabel("Tipus d'atac")
    plt.show()


@app.cell
def _(dataset):
    dataset[dataset["src_ip"] == "58.247.25.26"]


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
