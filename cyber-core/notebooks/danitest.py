import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import pyarrow.parquet as pq
    import numpy as np
    from sklearn.model_selection import train_test_split
    import marimo as mo

    return mo, np, pd, pq, train_test_split


@app.cell
def _(np, pd, pq):
    table = pq.ParquetFile("test/cic-collection.parquet")

    rng = np.random.default_rng(50)

    selected = []

    for batch in table.iter_batches(batch_size=100_000):
        df = batch.to_pandas()

        mask = rng.random(len(df)) < (100_000 / table.metadata.num_rows)

        selected.append(df.loc[mask])

    dataset = pd.concat(selected, ignore_index=True)
    return (dataset,)


@app.cell
def _(dataset):
    dataset


@app.cell
def _(dataset):
    dataset.shape


@app.cell
def _(dataset):
    dataset.columns.tolist()


@app.cell
def _(dataset):
    dataset[["Label", "ClassLabel"]].head(10)


@app.cell
def _(dataset):
    dataset[dataset["Label"] == "Benign"]


@app.cell
def _(dataset):
    dataset["ClassLabel"].value_counts()


@app.cell
def _(dataset):
    dataset[dataset["Label"] == "Benign"]


@app.cell
def _(dataset):
    dataset["Target"] = dataset["Label"] != "Benign"


@app.cell
def _(dataset):
    dataset["Target"].value_counts()


@app.cell
def _(dataset):
    benign_connections = dataset["Target"].value_counts()[False]
    anomaly_connections = dataset["Target"].value_counts()[True]
    total_connections = benign_connections + anomaly_connections

    print(f'Benign Connections : {benign_connections} ({(benign_connections/total_connections*100).round(2)}%)\n'
          f'Anomaly Connections : {anomaly_connections} ({(anomaly_connections/total_connections*100).round(2)}%)\n'
          f'Total Connections : {total_connections}')


@app.cell
def _(dataset):
    dataset["Target"].value_counts(normalize=True) * 100


@app.cell
def _(dataset):
    X_dataset = dataset.drop(columns = ["Label", "ClassLabel", "Target"])
    Y_dataset = dataset["Target"]
    return X_dataset, Y_dataset


@app.cell
def _(X_dataset, Y_dataset):
    print(X_dataset.shape) #should have 57 columns
    print(Y_dataset.shape) #its rows should be the same as X dataset's rows
    print(Y_dataset.dtype) #should be bool


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Important concept: stratification. We want to preserve the original distribution of 78% benign connections and 22% anomaly connections when splitting our set into training and testing set
    """)


@app.cell
def _(X_dataset, Y_dataset, train_test_split):
    X_train, X_test, y_train, y_test = train_test_split(
        X_dataset,
        Y_dataset,
        test_size=0.2,
        stratify=Y_dataset,
        random_state=42
    )
    return X_test, X_train, y_test, y_train


@app.cell
def _(X_test, X_train, y_test, y_train):
    print("X_train:", X_train.shape) #should be approx 80k ,57
    print("X_test:", X_test.shape) #should be approx 20k, 58
    print("Y_train:", y_train.shape)
    print("Y_test:", y_test.shape)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
