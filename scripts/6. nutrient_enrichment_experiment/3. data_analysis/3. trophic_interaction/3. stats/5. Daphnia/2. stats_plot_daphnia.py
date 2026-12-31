#!/usr/bin/env python3
"""
Spring 2025 mesocosm — Daphnia stable-isotope analysis
=============================================================

Purpose
-------
Analyze ONLY Daphnia from the updated Spring 2025
stable-isotope dataset.

Responses
---------
    δ15N
    δ13C

Experimental unit
-----------------
Tank (8 tanks total).

Correct phosphorus mapping
--------------------------
Derived from nutrient_ratio:
    Control = 0.000 µM
    64:1    = 0.518 µM
    32:1    = 1.037 µM
    16:1    = 2.074 µM

MeZP:
    Z− = no (reference)
    Z+ = yes

Workflow
--------
1. Keep ONLY Daphnia consumer observations.
3. Restrict all tanks to the common Day 10–26 window.\n4. Reduce repeated sampling to one time-weighted mean per tank.
5. Fit additive tank-level model:
       time-weighted isotope mean ~ P_added_uM + Zplus
6. Use term-specific Freedman–Lane permutation p-values as primary inference.
7. Create:
   - one adjusted P-effect plot with a single fitted line;
   - one adjusted Z-effect plot with raw tank points plus P-adjusted
     means and 95% CI.
8. Annotation boxes show ONLY:
       β and permutation p
   as requested.
9. Save PNG figures and CSV results directly in the same directory as the input CSV.

Important interpretation note
-----------------------------
Daphnia isotope coverage is strongly uneven among tanks. This script uses
all available Daphnia observations, but a trapezoidal time-weighted mean
requires at least two distinct sampling days. Tanks represented by only
one Daphnia isotope observation are therefore not given a time-weighted
mean and are excluded from the additive model for that response.

Consequently, the Daphnia treatment model is exploratory rather than a
fully balanced 8-tank confirmatory analysis. The script reports the number
of tanks retained for each response and should not be interpreted as being
equivalent in strength to the Eurytemora or Cyclops analyses.

Note on carbon-isotope column
-----------------------------
The updated CSV contains a carbon-isotope column named "δ15C". Its
values correspond to the previous δ13C variable, so this script aliases
that column internally as δ13C.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats


# =====================================================================
# CONFIGURATION
# =====================================================================

DEFAULT_INPUT_CSV = "/Users/kanishkwa/Downloads/spring_exp/stats/2. trophic interaction/5. Daphnia/1. sia.csv"
P_MAP = {
    "control": 0.000,
    "64:1": 0.518,
    "32:1": 1.037,
    "16:1": 2.074,
}

P_LEVELS = [0.000, 0.518, 1.037, 2.074]

Z_MAP = {
    "no": "Z−",
    "yes": "Z+",
}

Z_COLORS = {
    "Z−": "#0072B2",
    "Z+": "#D55E00",
}

ADJUSTED_LINE_COLOR = "#009E73"

N_PERM = 9999
RANDOM_SEED = 20260907


# =====================================================================
# DATA PREPARATION
# =====================================================================

def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    required = {
        "date", "day", "tank", "treatment", "nutrient_ratio",
        "mezp_addition", "sample", "sample_type", "δ15N", "δ15C",
    }

    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = raw.copy()

    for col in [
        "tank", "treatment", "nutrient_ratio",
        "mezp_addition", "sample", "sample_type",
    ]:
        df[col] = df[col].astype(str).str.strip()

    df["nutrient_ratio"] = df["nutrient_ratio"].str.lower()
    df["mezp_addition"] = df["mezp_addition"].str.lower()
    df["sample_type"] = df["sample_type"].str.lower()

    for col in ["day", "δ15N", "δ15C"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Alias the updated carbon-isotope column as δ13C internally.
    df["d15N"] = df["δ15N"]
    df["d13C"] = df["δ15C"]

    # Keep ONLY Daphnia consumer observations.
    # Require MeZP sample type, matching the previous validated workflow.
    df = df[
        (df["sample_type"] == "mezp")
        & (df["sample"].str.lower() == "daphnia")
    ].copy()

    if df.empty:
        raise ValueError(
            "No Daphnia MeZP observations were found."
        )


    unknown_p = sorted(set(df["nutrient_ratio"]) - set(P_MAP))
    if unknown_p:
        raise ValueError(
            f"Unknown nutrient_ratio labels: {unknown_p}"
        )

    unknown_z = sorted(set(df["mezp_addition"]) - set(Z_MAP))
    if unknown_z:
        raise ValueError(
            f"Unknown MeZP labels: {unknown_z}"
        )

    # Correct P mapping based on nutrient_ratio.
    df["P_added_uM"] = df["nutrient_ratio"].map(P_MAP).astype(float)
    df["MeZP"] = df["mezp_addition"].map(Z_MAP)
    df["Zplus"] = (df["MeZP"] == "Z+").astype(int)

    return df


# =====================================================================
# TIME-WEIGHTED MEANS
# =====================================================================

def time_weighted_mean(day: np.ndarray, y: np.ndarray) -> float:
    keep = np.isfinite(day) & np.isfinite(y)

    x = np.asarray(day, dtype=float)[keep]
    v = np.asarray(y, dtype=float)[keep]

    if len(x) < 2:
        return np.nan

    order = np.argsort(x)
    x = x[order]
    v = v[order]

    # Average duplicate days if any occur.
    tmp = (
        pd.DataFrame({"day": x, "value": v})
        .groupby("day", as_index=False)["value"]
        .mean()
        .sort_values("day")
    )

    x = tmp["day"].to_numpy(dtype=float)
    v = tmp["value"].to_numpy(dtype=float)

    if len(x) < 2:
        return np.nan

    span = x.max() - x.min()

    if span <= 0:
        return np.nan

    return float(np.trapezoid(v, x=x) / span)


def calculate_tank_summaries(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for tank, g in df.groupby("tank"):
        rows.append({
            "tank": tank,
            "P_added_uM": float(g["P_added_uM"].iloc[0]),
            "MeZP": g["MeZP"].iloc[0],
            "Zplus": int(g["Zplus"].iloc[0]),
            "start_day": float(g["day"].min()),
            "end_day": float(g["day"].max()),
            "n_sampling_days": int(g["day"].nunique()),
            "twmean_d15N": time_weighted_mean(
                g["day"].to_numpy(float),
                g["d15N"].to_numpy(float),
            ),
            "twmean_d13C": time_weighted_mean(
                g["day"].to_numpy(float),
                g["d13C"].to_numpy(float),
            ),
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["P_added_uM", "Zplus"])
        .reset_index(drop=True)
    )


# =====================================================================
# MODEL FUNCTIONS
# =====================================================================

def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return sm.add_constant(
        df[["P_added_uM", "Zplus"]],
        has_constant="add",
    )


def fit_model(df: pd.DataFrame, response: str):
    use = df.dropna(
        subset=[response, "P_added_uM", "Zplus"]
    ).copy()

    X = design_matrix(use)
    y = use[response]

    return sm.OLS(y, X).fit(), use


def freedman_lane(
    df: pd.DataFrame,
    response: str,
    term: str,
    n_perm: int,
    seed: int,
) -> dict:

    use = df.dropna(
        subset=[response, "P_added_uM", "Zplus"]
    ).copy()

    y = use[response].to_numpy(float)
    P = use["P_added_uM"].to_numpy(float)
    Z = use["Zplus"].to_numpy(float)

    X_full = np.column_stack([
        np.ones(len(y)),
        P,
        Z,
    ])

    full = sm.OLS(y, X_full).fit()

    if term == "P":
        term_index = 1
        X_reduced = np.column_stack([
            np.ones(len(y)),
            Z,
        ])
    elif term == "Z":
        term_index = 2
        X_reduced = np.column_stack([
            np.ones(len(y)),
            P,
        ])
    else:
        raise ValueError("term must be 'P' or 'Z'")

    observed_t = float(full.tvalues[term_index])

    reduced = sm.OLS(y, X_reduced).fit()
    fitted = np.asarray(reduced.fittedvalues)
    residuals = np.asarray(reduced.resid)

    rng = np.random.default_rng(seed)
    count = 0

    for _ in range(n_perm):
        y_perm = fitted + rng.permutation(residuals)
        perm_fit = sm.OLS(y_perm, X_full).fit()
        t_perm = float(perm_fit.tvalues[term_index])

        if abs(t_perm) >= abs(observed_t):
            count += 1

    return {
        "observed_t": observed_t,
        "permutation_p": (count + 1) / (n_perm + 1),
        "n_permutations": n_perm,
    }


def run_models(
    summaries: pd.DataFrame,
    n_perm: int,
    seed: int,
) -> pd.DataFrame:

    responses = {
        "twmean_d15N": "δ15N",
        "twmean_d13C": "δ13C",
    }

    rows = []

    for i, (response, metric) in enumerate(responses.items()):
        fit, use = fit_model(summaries, response)

        ptest = freedman_lane(
            use,
            response,
            "P",
            n_perm,
            seed + i,
        )

        ztest = freedman_lane(
            use,
            response,
            "Z",
            n_perm,
            seed + 100 + i,
        )

        shapiro = stats.shapiro(fit.resid)

        rows.append({
            "fraction": "Daphnia",
            "metric": metric,
            "n_tanks": int(fit.nobs),
            "beta_intercept": fit.params["const"],
            "beta_P": fit.params["P_added_uM"],
            "SE_P": fit.bse["P_added_uM"],
            "t_P": fit.tvalues["P_added_uM"],
            "parametric_p_P": fit.pvalues["P_added_uM"],
            "permutation_p_P": ptest["permutation_p"],
            "beta_Zplus": fit.params["Zplus"],
            "SE_Zplus": fit.bse["Zplus"],
            "t_Zplus": fit.tvalues["Zplus"],
            "parametric_p_Zplus": fit.pvalues["Zplus"],
            "permutation_p_Zplus": ztest["permutation_p"],
            "R_squared": fit.rsquared,
            "adjusted_R_squared": fit.rsquared_adj,
            "Shapiro_W": shapiro.statistic,
            "Shapiro_p": shapiro.pvalue,
        })

    return pd.DataFrame(rows)


# =====================================================================
# PLOTS
# =====================================================================

def plot_adjusted_P_effect(
    summaries: pd.DataFrame,
    response: str,
    ylabel: str,
    metric_slug: str,
    outdir: Path,
    n_perm: int,
    seed: int,
) -> None:

    fit, use = fit_model(summaries, response)
    p_perm = freedman_lane(
        use,
        response,
        "P",
        n_perm,
        seed,
    )["permutation_p"]

    fig, ax = plt.subplots(figsize=(7.2, 5.4))

    for zgroup in ["Z−", "Z+"]:
        g = use[use["MeZP"] == zgroup]

        ax.scatter(
            g["P_added_uM"],
            g[response],
            s=78,
            marker="o",
            color=Z_COLORS[zgroup],
            edgecolor="black",
            linewidth=0.5,
            label=zgroup,
            zorder=3,
        )

    # Single P-effect line adjusted to the mean Z coding.
    x = np.linspace(
        min(P_LEVELS),
        max(P_LEVELS),
        250,
    )

    yhat = (
        fit.params["const"]
        + fit.params["P_added_uM"] * x
        + fit.params["Zplus"] * 0.5
    )

    ax.plot(
        x,
        yhat,
        color=ADJUSTED_LINE_COLOR,
        linewidth=2.4,
        label="Adjusted P effect",
        zorder=2,
    )

    # BOX: β + permutation p ONLY.
    annotation = (
        f"βP = {fit.params['P_added_uM']:+.3f}\n"
        f"Permutation p = {p_perm:.4f}"
    )

    ax.text(
        0.50,
        0.78,
        annotation,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            alpha=0.92,
            edgecolor="0.5",
        ),
    )

    ax.set_xlabel(
        "Phosphorus addition (µM)",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_ylabel(
        ylabel,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_title(
        "Daphnia — adjusted P effect",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks(P_LEVELS)
    ax.set_xticklabels([
        "0",
        "0.518",
        "1.037",
        "2.074",
    ])

    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
    )

    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        outdir / f"Daphnia_{metric_slug}_adjusted_P_effect.png",
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_adjusted_Z_effect(
    summaries: pd.DataFrame,
    response: str,
    ylabel: str,
    metric_slug: str,
    outdir: Path,
    n_perm: int,
    seed: int,
) -> None:

    fit, use = fit_model(summaries, response)

    z_perm = freedman_lane(
        use,
        response,
        "Z",
        n_perm,
        seed,
    )["permutation_p"]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))

    rng = np.random.default_rng(12345)

    for xpos, zgroup in enumerate(["Z−", "Z+"]):
        g = use[use["MeZP"] == zgroup]

        jitter = rng.uniform(
            -0.055,
            0.055,
            len(g),
        )

        ax.scatter(
            np.full(len(g), xpos) + jitter,
            g[response],
            s=78,
            marker="o",
            color=Z_COLORS[zgroup],
            edgecolor="black",
            linewidth=0.5,
            alpha=0.9,
            zorder=3,
        )

    # P-adjusted means and 95% CI.
    p_mean = float(
        use["P_added_uM"].mean()
    )

    Xnew = pd.DataFrame({
        "const": [1.0, 1.0],
        "P_added_uM": [p_mean, p_mean],
        "Zplus": [0, 1],
    })

    pred = fit.get_prediction(
        Xnew
    ).summary_frame(alpha=0.05)

    means = pred["mean"].to_numpy()
    lower = pred["mean_ci_lower"].to_numpy()
    upper = pred["mean_ci_upper"].to_numpy()

    yerr = np.vstack([
        means - lower,
        upper - means,
    ])

    ax.errorbar(
        [0, 1],
        means,
        yerr=yerr,
        fmt="D",
        markersize=7,
        color="black",
        ecolor="black",
        elinewidth=1.5,
        capsize=5,
        label="P-adjusted mean ± 95% CI",
        zorder=4,
    )

    # NO connecting line between Z− and Z+.

    # BOX: β + permutation p ONLY.
    annotation = (
        f"βZ+ = {fit.params['Zplus']:+.3f}\n"
        f"Permutation p = {z_perm:.4f}"
    )

    ax.text(
        0.50,
        0.78,
        annotation,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            alpha=0.92,
            edgecolor="0.5",
        ),
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Z−", "Z+"])

    ax.set_ylabel(
        ylabel,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_title(
        "Daphnia — adjusted Z effect",
        fontsize=13,
        fontweight="bold",
    )

    ax.legend(
        frameon=False,
        loc="upper center",
    )

    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        outdir / f"Daphnia_{metric_slug}_adjusted_Z_effect.png",
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)


def make_plots(
    summaries: pd.DataFrame,
    outdir: Path,
    n_perm: int,
    seed: int,
) -> None:

    specs = [
        (
            "twmean_d15N",
            "Time-weighted mean δ¹⁵N (‰)",
            "d15N",
        ),
        (
            "twmean_d13C",
            "Time-weighted mean δ¹³C (‰)",
            "d13C",
        ),
    ]

    for i, (response, ylabel, slug) in enumerate(specs):

        plot_adjusted_P_effect(
            summaries,
            response,
            ylabel,
            slug,
            outdir,
            n_perm,
            seed + i,
        )

        plot_adjusted_Z_effect(
            summaries,
            response,
            ylabel,
            slug,
            outdir,
            n_perm,
            seed + 100 + i,
        )


# =====================================================================
# MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Daphnia-only Spring 2025 POM isotope analysis."
        )
    )

    parser.add_argument(
        "input_csv",
        nargs="?",
        default=DEFAULT_INPUT_CSV,
    )

    parser.add_argument(
        "--permutations",
        type=int,
        default=N_PERM,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
    )

    args = parser.parse_args()

    input_path = Path(args.input_csv).expanduser().resolve()
    outdir = input_path.parent

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    raw = pd.read_csv(input_path)

    daphnia = prepare_data(raw)

    summaries = calculate_tank_summaries(
        daphnia
    )

    summaries.to_csv(
        outdir / "Daphnia_tank_time_weighted_means.csv",
        index=False,
    )

    results = run_models(
        summaries,
        n_perm=args.permutations,
        seed=args.seed,
    )

    results.to_csv(
        outdir / "Daphnia_model_results.csv",
        index=False,
    )

    make_plots(
        summaries,
        outdir,
        n_perm=args.permutations,
        seed=args.seed,
    )

    print(
        "\nSPRING 2025 — DAPHNIA POM STABLE ISOTOPE ANALYSIS"
    )
    print("=" * 64)
    print(results.to_string(index=False))

    print(
        f"\nAll results saved directly beside the input CSV in:\n{outdir.resolve()}"
    )


if __name__ == "__main__":
    main()
