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
    #pandas rust polars

    #PREGUNTA XAVI

    rng = np.random.default_rng(50)

    selected = []

    for batch in table.iter_batches(batch_size=100_000):
        df = batch.to_pandas()

        mask = rng.random(len(df)) < (100_000 / table.metadata.num_rows) #[0.02, 0.7, 0.23] => [True, False, False]

        selected.append(df.loc[mask])

    dataset = pd.concat(selected, ignore_index=True)


    return (dataset,)


@app.cell
def _(dataset):
    dataset.duplicated().sum()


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
    print("X_test:", X_test.shape) #should be approx 20k, 57
    print("Y_train:", y_train.shape)
    print("Y_test:", y_test.shape)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We are gonna start training the model with a binary classfication problem using the sigmoid function.
    Before starting, we need to establish a threshold. One start would be 0.5, however it is not ideal. As false negatives are far more destructive than false positives, we must have a lower threshold. So, we are interested in the Recall = TP / TP + FN. We ideally want to have a high recall and a high precision. But, in cybersecurity, recall is far more important.
    So to say, if we have Model A with 95% recall and 60% precision it would be far more interesting than Model B with 80% recall and 95% precision. Obviously this is an extreme example, we will try to maximize both. We are going to test different thresholds in a validation testdatset. We are going to split the train dataset into 80% training and 20% validating
    """)


@app.cell
def _(X_train, train_test_split, y_train):
    X_trainDef, X_validate, y_trainDef, y_validate = train_test_split(
        X_train,
        y_train,
        test_size = 0.2,
        stratify = y_train,
        random_state = 50
    )

    print("X_train:", X_trainDef.shape) #should be approx 64k ,57
    print("X_validate:", X_validate.shape) #should be approx 16k, 57
    print("Y_train:", y_trainDef.shape)
    print("Y_validate:", y_validate.shape)
    return X_trainDef, X_validate, y_trainDef, y_validate


@app.cell
def _(X_trainDef, X_validate):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_trainDef) # we obtain the mediand and standard deviation from each feature and transform its values

    X_validate_scaled = scaler.transform(X_validate) #we apply that seame transformation to validate dataset
    return X_train_scaled, X_validate_scaled, scaler


@app.cell
def _(X_train_scaled, y_trainDef):
    from sklearn.linear_model import LogisticRegression

    logisticRegressionModel = LogisticRegression(
        max_iter=1000,
        random_state=50
    )

    logisticRegressionModel.fit(X_train_scaled, y_trainDef)
    return (logisticRegressionModel,)


@app.cell
def _(logisticRegressionModel):
    print(logisticRegressionModel.coef_)
    print(logisticRegressionModel.intercept_)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now we are gonna extract the probabilities that our model assigns to the validation dataset
    """)


@app.cell
def _(X_validate_scaled, logisticRegressionModel):
    y_prob = logisticRegressionModel.predict_proba(X_validate_scaled)[:, -1] #second column
    return (y_prob,)


@app.cell
def _(y_prob):
    y_prob


@app.cell
def _():
    from sklearn.metrics import recall_score, precision_score, f1_score

    return f1_score, precision_score, recall_score


@app.cell(hide_code=True)
def _(f1_score, precision_score, recall_score, y_prob, y_validate):
    score_results = []

    for threshold in range(2, 15):
        threshold /= 20

        y_pred = y_prob >= threshold
        recall_result = recall_score(y_validate, y_pred)
        precision_result = precision_score(y_validate, y_pred)
        f1_result = f1_score(y_validate, y_pred)

        print(f'Threshold {threshold}\n'
              f'Recall {recall_result}\n'
              f'Precision {precision_result}\n'
              f'F1 {f1_result}')
        print("====================")

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The best threshold is 0.3
    """)


@app.cell(hide_code=True)
def _(X_test, logisticRegressionModel, scaler, y_test):
    X_test_scaled = scaler.transform(X_test)

    y_prob_test = logisticRegressionModel.predict_proba(X_test_scaled)[:, 1]

    y_pred_test = y_prob_test >= 0.3

    from sklearn.metrics import classification_report, confusion_matrix

    print(classification_report(y_test, y_pred_test))
    print(confusion_matrix(y_test, y_pred_test))


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    de las conexiones clasificadas como ataques, el 62% realmente lo son
    detectamos el 85% de los ataques reales

                            predicho benigno   predicho ataque
    real benigno

    real ataque
    """)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    probamos random forest siguiente
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
