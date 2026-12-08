import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
        average_precision_score
    )

    from src.config import config, load_dataset

    return (
        RandomForestClassifier,
        average_precision_score,
        classification_report,
        config,
        confusion_matrix,
        f1_score,
        roc_auc_score,
        train_test_split,
    )


app._unparsable_cell(
    r"""
    def df_interim():
        df = load_dataset()
        df = df.drop(columns=["Label"])
        df["Label"] = (df["ClassLabel"] != "Benign")
        df = df.drop_duplicates(ignore_index=True)
        return df

    ----
    |
    |- data/
    |---raw/
    |-------dataset.dataset
    |---interim/
    |-------dataset con cosas dropeadas y la label cambiada. Si eso con el tema del batch
    |
    |---processed/
    |-------features elegidas. x
    |-------
    |----test/
    """,
    name="_",
)


@app.cell
def _(config, df_interim, train_test_split):
    _df = df_interim()

    X = _df.drop(columns=["Label", "ClassLabel"])
    y = _df["Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=300_000,
        stratify=y,
        random_state=config.random_seed,
    )
    return X_test, X_train, y_test, y_train


@app.cell
def _(RandomForestClassifier):
    rf_normal = RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight=None,
        random_state=42,
        n_jobs=-1
    )

    rf_balanced = RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    return (rf_normal,)


@app.cell
def _(X_train, rf_normal, y_train):
    rf_normal.fit(X_train, y_train)


@app.cell
def _(
    X_test,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    rf_normal,
    roc_auc_score,
    y_test,
):
    y_pred = rf_normal.predict(X_test)
    y_proba = rf_normal.predict_proba(X_test)[:, 1]

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClasification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"]
    ))

    print("F1:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))
    print("PR-AUC:", average_precision_score(y_test, y_proba))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
