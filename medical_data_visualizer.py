from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

df = pd.read_csv(Path(__file__).with_name("medical_examination.csv"))
bmi = df["weight"] / df["height"].div(100).pow(2)
df["overweight"] = bmi.gt(25).astype(int)
df[["cholesterol", "gluc"]] = df[["cholesterol", "gluc"]].gt(1).astype(int)


def draw_cat_plot():
    """Compare category counts for the two cardiovascular disease groups."""
    features = ["active", "alco", "cholesterol", "gluc", "overweight", "smoke"]
    df_cat = pd.melt(df, id_vars="cardio", value_vars=features)
    df_cat = df_cat.groupby(["cardio", "variable", "value"]).size().reset_index(name="total")
    chart = sns.catplot(
        data=df_cat, x="variable", y="total", hue="value",
        col="cardio", kind="bar", order=features, legend=False,
    )
    chart.add_legend(title="value")
    fig = chart.figure
    fig.savefig("catplot.png")
    return fig


def draw_heat_map():
    """Plot correlations after removing inconsistent measurements and outliers."""
    height_bounds = df["height"].quantile([0.025, 0.975])
    weight_bounds = df["weight"].quantile([0.025, 0.975])
    valid = (
        df["ap_lo"].le(df["ap_hi"])
        & df["height"].between(*height_bounds)
        & df["weight"].between(*weight_bounds)
    )
    df_heat = df.loc[valid]
    corr = df_heat.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".1f", center=0, cmap="vlag",
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.6}, ax=ax,
    )
    fig.savefig("heatmap.png")
    return fig
