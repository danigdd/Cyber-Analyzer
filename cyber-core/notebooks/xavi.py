import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from src.config import load_dataset

    data = load_dataset()
    data


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
