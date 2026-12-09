import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import pyarrow.parquet as pq
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        roc_curve,
        confusion_matrix,
        classification_report,
    )

    return (
        LogisticRegression,
        RandomForestClassifier,
        StandardScaler,
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        mo,
        np,
        pd,
        plt,
        pq,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Network Attack Classification

    This notebook uses a random sample of approximately 100,000 network flows
    from CICIDSCollection. The binary target identifies benign traffic (`False`)
    and attack traffic (`True`).

    The sample is divided into training, validation, and test sets. The validation
    set is used to compare decision thresholds; the test set is reserved for the
    final evaluation.
    """)


@app.cell
def _(np, pd, pq, train_test_split):
    # Read the Parquet file in batches and randomly sample approximately 100,000 rows.
    table = pq.ParquetFile("test/cic-collection.parquet")
    rng = np.random.default_rng(50)
    selected = []

    sample_probability = 100_000 / table.metadata.num_rows

    for batch in table.iter_batches(batch_size=100_000):
        batch_df = batch.to_pandas()
        mask = rng.random(len(batch_df)) < sample_probability
        selected.append(batch_df.loc[mask])

    dataset = pd.concat(selected, ignore_index=True)

    # Create the binary target and separate features from labels.
    dataset["Target"] = dataset["Label"] != "Benign"
    X_dataset = dataset.drop(columns=["Label", "ClassLabel", "Target"])
    Y_dataset = dataset["Target"]

    # Split into 80% training and 20% test, preserving class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X_dataset,
        Y_dataset,
        test_size=0.2,
        stratify=Y_dataset,
        random_state=42,
    )

    # Split the training portion into 80% training and 20% validation.
    X_trainDef, X_validate, y_trainDef, y_validate = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=50,
    )


    return (
        X_dataset,
        X_test,
        X_trainDef,
        X_validate,
        dataset,
        y_test,
        y_trainDef,
        y_validate,
    )


@app.cell(hide_code=True)
def _(X_dataset, X_test, X_trainDef, X_validate, dataset, mo):
    mo.md(f"""
    **Sample size:** {len(dataset):,} rows  
    **Features:** {X_dataset.shape[1]}  
    **Training:** {len(X_trainDef):,} rows · **Validation:** {len(X_validate):,} rows · **Test:** {len(X_test):,} rows
    """)


@app.cell
def _(
    LogisticRegression,
    RandomForestClassifier,
    StandardScaler,
    X_test,
    X_trainDef,
    X_validate,
    y_trainDef,
):
    # Standardize features for Logistic Regression.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_trainDef)
    X_validate_scaled = scaler.transform(X_validate)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression.
    logisticRegressionModel = LogisticRegression(
        max_iter=1000,
        random_state=50,
    )
    logisticRegressionModel.fit(X_train_scaled, y_trainDef)

    # Train a basic Random Forest on the original feature values.
    randomForestModel = RandomForestClassifier(
        n_estimators=100,
        random_state=50,
        n_jobs=-1,
    )
    randomForestModel.fit(X_trainDef, y_trainDef)
    return (
        X_test_scaled,
        X_validate_scaled,
        logisticRegressionModel,
        randomForestModel,
    )


@app.cell
def _(
    X_test,
    X_test_scaled,
    X_validate,
    X_validate_scaled,
    accuracy_score,
    f1_score,
    logisticRegressionModel,
    pd,
    precision_score,
    randomForestModel,
    recall_score,
    roc_auc_score,
    y_test,
    y_validate,
):
    # Obtain attack probabilities on the validation set.
    logistic_validation_prob = logisticRegressionModel.predict_proba(
        X_validate_scaled
    )[:, 1]
    forest_validation_prob = randomForestModel.predict_proba(
        X_validate
    )[:, 1]

    # Compare thresholds on validation data. The selected Logistic Regression
    # threshold from the initial experiment is 0.30.
    thresholds = [i / 20 for i in range(2, 15)]
    threshold_results = []

    for model_name, probabilities in [
        ("Logistic Regression", logistic_validation_prob),
        ("Random Forest", forest_validation_prob),
    ]:
        for threshold in thresholds:
            predictions = probabilities >= threshold
            threshold_results.append({
                "Model": model_name,
                "Threshold": threshold,
                "Recall": recall_score(y_validate, predictions),
                "Precision": precision_score(
                    y_validate, predictions, zero_division=0
                ),
                "F1-score": f1_score(
                    y_validate, predictions, zero_division=0
                ),
            })

    threshold_results_df = pd.DataFrame(threshold_results)

    # Apply the chosen threshold to the untouched test set.
    # Keep 0.30 for both models here to compare them at the same operating point.
    threshold = 0.30
    logistic_test_prob = logisticRegressionModel.predict_proba(
        X_test_scaled
    )[:, 1]
    forest_test_prob = randomForestModel.predict_proba(X_test)[:, 1]

    logistic_test_pred = logistic_test_prob >= threshold
    forest_test_pred = forest_test_prob >= threshold

    evaluation_rows = []
    for model_name, probabilities, predictions in [
        ("Logistic Regression", logistic_test_prob, logistic_test_pred),
        ("Random Forest", forest_test_prob, forest_test_pred),
    ]:
        evaluation_rows.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        })

    evaluation_df = pd.DataFrame(evaluation_rows).set_index("Model")


    return (
        evaluation_df,
        forest_test_pred,
        forest_test_prob,
        logistic_test_pred,
        logistic_test_prob,
        threshold_results_df,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Validation threshold comparison

    The table below reports precision, recall, and F1-score for each threshold.
    The final test evaluation uses a threshold of 0.30 for both models.
    ROC-AUC is calculated from predicted probabilities and does not depend on
    the selected classification threshold.
    """)


@app.cell
def _(evaluation_df, threshold_results_df):
    threshold_results_df, evaluation_df


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Final test evaluation

    The following reports show the four classification metrics and confusion
    matrices for each model. ROC curves compare the models across all possible
    thresholds; their AUC values summarize ranking performance.
    """)


@app.cell
def _(
    classification_report,
    confusion_matrix,
    forest_test_pred,
    forest_test_prob,
    logistic_test_pred,
    logistic_test_prob,
    plt,
    roc_auc_score,
    roc_curve,
    y_test,
):


    print("LOGISTIC REGRESSION")
    print(classification_report(y_test, logistic_test_pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, logistic_test_pred))

    print("\nRANDOM FOREST")
    print(classification_report(y_test, forest_test_pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, forest_test_pred))

    fig, ax = plt.subplots(figsize=(7, 5))

    for name_model, probs in [
        ("Logistic Regression", logistic_test_prob),
        ("Random Forest", forest_test_prob),
    ]:
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, probs
        )
        auc = roc_auc_score(y_test, probs)
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{name_model} (AUC = {auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Test Set")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


@app.cell
def _(X_trainDef, logisticRegressionModel, np, pd, plt, randomForestModel):
    # Logistic Regression: absolute coefficient magnitude.
    logistic_importance = pd.Series(
        np.abs(logisticRegressionModel.coef_[0]),
        index=X_trainDef.columns,
    ).sort_values(ascending=False).head(20)

    # Random Forest: impurity-based feature importance.
    forest_importance = pd.Series(
        randomForestModel.feature_importances_,
        index=X_trainDef.columns,
    ).sort_values(ascending=False).head(50)

    figure, axes = plt.subplots(1, 2, figsize=(14, 7))

    logistic_importance.sort_values().plot.barh(ax=axes[0])
    axes[0].set_title("Logistic Regression — Absolute Coefficients")
    axes[0].set_xlabel("Absolute coefficient")

    forest_importance.sort_values().plot.barh(ax=axes[1])
    axes[1].set_title("Random Forest — Feature Importance")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Interpretation:** Logistic Regression importance is based on the absolute
    magnitude of its coefficients. Random Forest importance is based on the
    reduction in impurity across its trees. These measures are model-specific
    and indicate predictive contribution, not causation.
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
