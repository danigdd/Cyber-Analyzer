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
    import time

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
        time,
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
    #read the Parquet file in batches and randomly sample ~100,000 rows
    table = pq.ParquetFile("test/cic-collection.parquet")
    rng = np.random.default_rng(50)
    selected = []

    sample_probability = 100_000 / table.metadata.num_rows #change 100_000 for desired number of aproximated rows

    for batch in table.iter_batches(batch_size=100_000):
        batch_df = batch.to_pandas()
        mask = rng.random(len(batch_df)) < sample_probability
        selected.append(batch_df.loc[mask])

    dataset = pd.concat(selected, ignore_index=True)

    #binary target and separate features from labels
    dataset["Target"] = dataset["Label"] != "Benign"
    X_dataset = dataset.drop(columns=["Label", "ClassLabel", "Target"])
    Y_dataset = dataset["Target"]

    #80% training 20%test
    X_train, X_test, y_train, y_test = train_test_split(
        X_dataset,
        Y_dataset,
        test_size=0.2,
        stratify=Y_dataset,
        random_state=50,
    )

    #split trianing proportion into 80% training and 20% validation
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
    time,
    y_trainDef,
):
    #standardize features for Logistic Regression.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_trainDef)
    X_validate_scaled = scaler.transform(X_validate)
    X_test_scaled = scaler.transform(X_test)

    log_start_time = time.time()
    # train logistic regression
    logisticRegressionModel = LogisticRegression(
        max_iter=1000,
        random_state=85,
    )
    logisticRegressionModel.fit(X_train_scaled, y_trainDef)

    log_total_time = time.time() - log_start_time

    rf_start_time = time.time()

    # traing a basic random forest
    randomForestModel = RandomForestClassifier(
        n_estimators=100,
        random_state=85,
        n_jobs=-1,
    )



    randomForestModel.fit(X_trainDef, y_trainDef)

    rf_total_time = time.time() - rf_start_time
    return (
        X_test_scaled,
        X_validate_scaled,
        log_total_time,
        logisticRegressionModel,
        randomForestModel,
        rf_total_time,
    )


@app.cell
def _(
    X_test,
    X_test_scaled,
    X_validate,
    X_validate_scaled,
    accuracy_score,
    f1_score,
    log_total_time,
    logisticRegressionModel,
    pd,
    precision_score,
    randomForestModel,
    recall_score,
    rf_total_time,
    roc_auc_score,
    y_test,
    y_validate,
):
    #obtain attack probabilities on the validation set.
    logistic_validation_prob = logisticRegressionModel.predict_proba(
        X_validate_scaled
    )[:, 1] # [:,1] refers to logisitc_validation_prob second column (prob of being class 1, attack)

    forest_validation_prob = randomForestModel.predict_proba(
        X_validate
    )[:, 1]

    # compare thresholds on validation data, the selected Logistic Regression
    # threshold from the initial experiment is 0.30.
    thresholds = [i / 20 for i in range(2, 15)]
    threshold_results = []

    for model_name, probabilities in [
        (f"Logistic Regression", logistic_validation_prob),
        (f"Random Forest", forest_validation_prob),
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

    #apply the chosen threshold to the untouched test set.
    # keep 0.30 for both models here to compare them at the same operating point.
    threshold = 0.30

    logistic_test_prob = logisticRegressionModel.predict_proba(
        X_test_scaled
    )[:, 1]

    forest_test_prob = randomForestModel.predict_proba(X_test)[:, 1]

    #we force the values to being 1 or 0 according to the threshold
    logistic_test_pred = logistic_test_prob >= threshold
    forest_test_pred = forest_test_prob >= threshold

    evaluation_rows = []
    for model_name, probabilities, predictions in [
        ("Logistic Regression", logistic_test_prob, logistic_test_pred),
        ("Random Forest", forest_test_prob, forest_test_pred),
    ]:
        evaluation_rows.append({
            "Model": f"{model_name} (All) [{log_total_time if model_name == 'Logistic Regression' else rf_total_time:.2f}s]",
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
    #absolute coefficient magnitude.
    logistic_importance = pd.Series(
        np.abs(logisticRegressionModel.coef_[0]),
        index=X_trainDef.columns,
    ).sort_values(ascending=False).head(20)

    #impurity-based feature importance.
    forest_importance = pd.Series(
        randomForestModel.feature_importances_,
        index=X_trainDef.columns,
    ).sort_values(ascending=False).head(20)

    figure, axes = plt.subplots(1, 2, figsize=(14, 7))

    logistic_importance.sort_values().plot.barh(ax=axes[0])
    axes[0].set_title("Logistic Regression — Absolute Coefficients")
    axes[0].set_xlabel("Absolute coefficient")

    forest_importance.sort_values().plot.barh(ax=axes[1])
    axes[1].set_title("Random Forest — Feature Importance")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plt.show()
    return forest_importance, logistic_importance


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Interpretation:** Logistic Regression importance is based on the absolute
    magnitude of its coefficients. Random Forest importance is based on the
    reduction in impurity across its trees. These measures are model-specific
    and indicate predictive contribution, not causation.
    """)


@app.cell
def _(
    LogisticRegression,
    RandomForestClassifier,
    StandardScaler,
    X_test,
    X_trainDef,
    X_validate,
    forest_importance,
    logistic_importance,
    time,
    y_trainDef,
):
    top20_log_cols = logistic_importance.index.tolist()
    top20_rf_cols = forest_importance.index.tolist()

    #We need a new scaler as the old one expects the full list of features
    scaler_20 = StandardScaler()
    X_train_log_20 = scaler_20.fit_transform(X_trainDef[top20_log_cols])
    X_validate_log_20 = scaler_20.transform(X_validate[top20_log_cols])
    X_test_log_20 = scaler_20.transform(X_test[top20_log_cols])

    log_start_time_20 = time.time()
    logisticRegressionModel_20 = LogisticRegression(
        max_iter=1000,
        random_state=85,
    )
    logisticRegressionModel_20.fit(X_train_log_20, y_trainDef)
    log_total_time_20 = time.time() - log_start_time_20

    rf_start_time_20 = time.time()
    randomForestModel_20 = RandomForestClassifier(
        n_estimators=100,
        random_state=85,
        n_jobs=-1,
    )
    randomForestModel_20.fit(X_trainDef[top20_rf_cols], y_trainDef)
    rf_total_time_20 = time.time() - rf_start_time_20
    return (
        X_test_log_20,
        log_total_time_20,
        logisticRegressionModel_20,
        randomForestModel_20,
        rf_total_time_20,
        top20_rf_cols,
    )


@app.cell
def _(
    X_test,
    X_test_log_20,
    accuracy_score,
    evaluation_df,
    f1_score,
    log_total_time_20,
    logisticRegressionModel_20,
    pd,
    precision_score,
    randomForestModel_20,
    recall_score,
    rf_total_time_20,
    roc_auc_score,
    top20_rf_cols,
    y_test,
):
    log_prob_20 = logisticRegressionModel_20.predict_proba(X_test_log_20)[:, 1]
    rf_prob_20 = randomForestModel_20.predict_proba(X_test[top20_rf_cols])[:, 1]

    thresh_20 = 0.30
    log_pred_20 = log_prob_20 >= thresh_20
    rf_pred_20 = rf_prob_20 >= thresh_20

    rows_20 = []
    for name_20, probs_20, preds_20, elapsed_time_20 in [
        ("Logistic Regression (Top 20)", log_prob_20, log_pred_20, log_total_time_20),
        ("Random Forest (Top 20)", rf_prob_20, rf_pred_20, rf_total_time_20),
    ]:
        rows_20.append({
            "Model": f"{name_20} [{elapsed_time_20:.2f}s]",
            "Threshold": thresh_20,
            "Accuracy": accuracy_score(y_test, preds_20),
            "Precision": precision_score(y_test, preds_20, zero_division=0),
            "Recall": recall_score(y_test, preds_20, zero_division=0),
            "F1-score": f1_score(y_test, preds_20, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probs_20),
        })

    evaluation_top20_df = pd.DataFrame(rows_20).set_index("Model")

    comparison_df = pd.concat([evaluation_df, evaluation_top20_df])
    comparison_df
    return comparison_df, log_prob_20, rf_prob_20


@app.cell
def _(
    forest_test_prob,
    log_prob_20,
    logistic_test_prob,
    plt,
    rf_prob_20,
    roc_auc_score,
    roc_curve,
    y_test,
):
    comparison_fig, comparison_ax = plt.subplots(figsize=(8, 5))

    roc_models_to_compare = [
        ("Logistic Regression (All)", logistic_test_prob, "--", "tab:blue"),
        ("Logistic Regression (Top 20)", log_prob_20, "-", "tab:blue"),
        ("Random Forest (All)", forest_test_prob, "--", "tab:orange"),
        ("Random Forest (Top 20)", rf_prob_20, "-", "tab:orange"),
    ]

    for model_label, predicted_probabilities, line_style, line_color in roc_models_to_compare:
        fpr_values, tpr_values, _ = roc_curve(y_test, predicted_probabilities)
        roc_auc_value = roc_auc_score(y_test, predicted_probabilities)

        comparison_ax.plot(
            fpr_values,
            tpr_values,
            linestyle=line_style,
            color=line_color,
            label=f"{model_label} (AUC = {roc_auc_value:.3f})",
        )

    comparison_ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle=":",
        label="Random classifier",
    )

    comparison_ax.set_xlabel("False Positive Rate")
    comparison_ax.set_ylabel("True Positive Rate")
    comparison_ax.set_title("ROC Curve Comparison — All Features vs. Top 20")
    comparison_ax.legend()
    comparison_ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Feature Selection Conclusions (Comparing all Features vs. Top 20)

    * **Random Forest:** By having removed the feature set from all its columns to only the top 20 ones, we preserve almost identical performance on the untouched test set. As we can see, the F1-score only frops from `0.955` to `0.952`. The ROC-AUC drops from `0.986` to only `0.94`. At the sime time, we significantly reduced the model complexity.

    * **Logistic Regression:** Removing features noticeably degrades performance (we can observe that F1-score drops from `0.720` to `0.641`, and ROC-AUC from `0.919` to `0.862`). This is what we expected, as we know linear models rely on the cumulative contribution of many features.
    """)


@app.cell
def _(
    X_test,
    X_trainDef,
    accuracy_score,
    comparison_df,
    f1_score,
    pd,
    precision_score,
    recall_score,
    roc_auc_score,
    time,
    y_test,
    y_trainDef,
):
    from sklearn.ensemble import HistGradientBoostingClassifier
    hgb_start_time = time.time()

    hist_gb_model = HistGradientBoostingClassifier(
        max_iter=50,
        learning_rate=0.1,
        max_leaf_nodes=31,
        random_state=50
    )

    hist_gb_model.fit(X_trainDef, y_trainDef) #we don't need scalization as the algorithm only sorts values in intervals

    hgb_training_seconds = time.time() - hgb_start_time

    hist_gb_test_prob = hist_gb_model.predict_proba(X_test)[: ,1]

    hgb_threshold = 0.30

    hist_gb_test_pred = hist_gb_test_prob >= hgb_threshold

    hist_gb_evaluation_df = pd.DataFrame([{
        "Model": f"HistGradientBoosting (All) [{hgb_training_seconds:.2f}s]",
        "Threshold": hgb_threshold,
        "Accuracy": accuracy_score(y_test, hist_gb_test_pred),
        "Precision": precision_score(y_test, hist_gb_test_pred, zero_division=0),
        "Recall": recall_score(y_test, hist_gb_test_pred, zero_division=0),
        "F1-score": f1_score(y_test, hist_gb_test_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, hist_gb_test_prob),
    }]).set_index("Model")

    full_models_comparison_df = pd.concat([comparison_df, hist_gb_evaluation_df])
    full_models_comparison_df
    return (
        HistGradientBoostingClassifier,
        full_models_comparison_df,
        hist_gb_model,
    )


@app.cell
def _(X_trainDef, X_validate, hist_gb_model, pd, plt, y_validate):
    from sklearn.inspection import permutation_importance

    #tengo que explicar esto todavia, pero es basicamente la feature importance, el metodo coge columnas, las quita, ve que tanto cae
    #la roc auc y si cae mucho significa q esa columan era muy importante. n_repeats significa q lo hace 5 veces por columna pa ver si era casualidad
    hgb_perm_result = permutation_importance(
        hist_gb_model,
        X_validate,
        y_validate,
        n_repeats=5,
        random_state=50,
        scoring="roc_auc",
        n_jobs=-1,
    )

    hgb_importance = (
        pd.Series(hgb_perm_result.importances_mean, index=X_trainDef.columns)
        .sort_values(ascending=False)
        .head(20)
    )

    hgb_fig, hgb_ax = plt.subplots(figsize=(8, 6))
    hgb_importance.sort_values().plot.barh(ax=hgb_ax, color="tab:green")
    hgb_ax.set_title("HistGradientBoosting — Permutation Feature Importance (Top 20)")
    hgb_ax.set_xlabel("Mean ROC-AUC decrease")
    plt.tight_layout()
    plt.show()
    return (hgb_importance,)


@app.cell
def _(
    HistGradientBoostingClassifier,
    X_test,
    X_trainDef,
    accuracy_score,
    f1_score,
    full_models_comparison_df,
    hgb_importance,
    pd,
    precision_score,
    recall_score,
    roc_auc_score,
    time,
    y_test,
    y_trainDef,
):
    top20_hgb_cols = hgb_importance.index.tolist()

    hgb_start_time_20 = time.time()
    hist_gb_model_20 = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        random_state=50,
    )

    hist_gb_model_20.fit(X_trainDef[top20_hgb_cols], y_trainDef)
    hgb_total_time_20 = time.time() - hgb_start_time_20

    hgb_prob_20 = hist_gb_model_20.predict_proba(X_test[top20_hgb_cols])[:, 1]
    hgb_pred_20 = hgb_prob_20 >= 0.30

    hgb_top20_evaluation_df = pd.DataFrame([
        {
            "Model": f"HistGradientBoosting (Top 20) [{hgb_total_time_20:.2f}s]",
            "Threshold": 0.30,
            "Accuracy": accuracy_score(y_test, hgb_pred_20),
            "Precision": precision_score(y_test, hgb_pred_20, zero_division=0),
            "Recall": recall_score(y_test, hgb_pred_20, zero_division=0),
            "F1-score": f1_score(y_test, hgb_pred_20, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, hgb_prob_20),
        }
    ]).set_index("Model")

    final_all_models_df = pd.concat([
        full_models_comparison_df,
        hgb_top20_evaluation_df,
    ])
    final_all_models_df


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
