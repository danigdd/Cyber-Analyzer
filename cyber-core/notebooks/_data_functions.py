import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import cybercore.data as cdata
    import cybercore.config as cfg

    return cdata, cfg


@app.cell
def _(cdata, cfg):
    df = cdata.load_dataset(cfg.DATASET_RAW_FILE_PATH, random_reduce=True)
    df = cdata.remove_exact_duplicates(df)
    df = cdata.add_binary_target(df)
    df
    return (df,)


@app.cell
def _(cdata, df):
    cdata.validate_binary_dataset(df)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
