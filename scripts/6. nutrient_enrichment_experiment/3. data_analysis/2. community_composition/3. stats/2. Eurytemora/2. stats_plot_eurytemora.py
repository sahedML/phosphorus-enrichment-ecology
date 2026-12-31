#!/usr/bin/env python3
"""
Spring 2025 mesocosm — Eurytemora abundance + biomass analysis
=====================================================================

INPUT
-----
Updated mezp.csv

DESIGN
------
Experimental unit: Tank (n = 8)

Continuous phosphorus additions:
    control = 0.000 µM
    64:1    = 0.518 µM
    32:1    = 1.037 µM
    16:1    = 2.074 µM

Primary models:
    Abundance AUC ~ P_added_uM + Zplus
    Biomass AUC   ~ P_added_uM + Zplus

IMPORTANT DATA HANDLING
-----------------------
Phosphorus treatment is derived from "nutrient_ratio", not from the raw
"treatment" text, because the dataset contains an inconsistent raw
treatment label for some Tank G rows.

Abundance and biomass are both summed across all zooplankton categories
within each Tank × Day before calculating tank-level AUC.

OUTPUTS
-------
All files are saved DIRECTLY beside the input CSV.

Abundance:
1. 01_total_abundance_time_series.png
2. 02_adjusted_P_effect.png
3. 03_adjusted_Z_effect.png
4. model_summary_report.csv

Biomass:
5. 04_total_biomass_time_series.png
6. 05_biomass_adjusted_P_effect.png
7. 06_biomass_adjusted_Z_effect.png
8. biomass_model_summary_report.csv

Combined:
9. combined_abundance_biomass_model_summary.csv

INFERENCE
---------
Primary inferential p-values are term-specific Freedman–Lane
residual-permutation p-values (default 9,999 permutations).
Conventional OLS p-values are included as supplementary statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats


# ======================================================================
# CONFIGURATION
# ======================================================================

DEFAULT_INPUT_CSV = "/Users/kanishkwa/Downloads/spring_exp/stats/1. population dynamics/2. eurytemora/1. mezp.csv"

P_MAP = {
    "control": 0.000,
    "64:1": 0.518,
    "32:1": 1.037,
    "16:1": 2.074,
}

P_ORDER = [0.000, 0.518, 1.037, 2.074]

P_COLORS = {
    0.000: "#440154",
    0.518: "#31688E",
    1.037: "#35B779",
    2.074: "#FDE725",
}

Z_MAP = {
    "no": "Z−",
    "yes": "Z+",
}

Z_COLORS = {
    "Z−": "#0072B2",
    "Z+": "#D55E00",
}

FITTED_LINE_COLOR = "#009E73"

N_PERM = 9999
RANDOM_SEED = 20260912


# ======================================================================
# DATA PREPARATION
# ======================================================================

def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize the abundance + biomass dataset."""

    required = {
        "date",
        "day",
        "tank",
        "mezp_addition",
        "nutrient_ratio",
        "category",
        "abundance (ind/L)",
        "biomass (μg/L)",
    }

    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    df = raw.copy()

    for col in [
        "tank",
        "mezp_addition",
        "nutrient_ratio",
        "category",
    ]:
        df[col] = df[col].astype(str).str.strip()

    df["mezp_addition"] = df["mezp_addition"].str.lower()
    df["nutrient_ratio"] = df["nutrient_ratio"].str.lower()

    df["day"] = pd.to_numeric(df["day"], errors="raise")

    df["abundance_ind_l"] = pd.to_numeric(
        df["abundance (ind/L)"],
        errors="raise",
    )

    df["biomass_ind_l"] = pd.to_numeric(
        df["biomass (μg/L)"],
        errors="raise",
    )

    unknown_p = sorted(set(df["nutrient_ratio"]) - set(P_MAP))
    if unknown_p:
        raise ValueError(
            "Unknown nutrient_ratio value(s): " + ", ".join(unknown_p)
        )

    unknown_z = sorted(set(df["mezp_addition"]) - set(Z_MAP))
    if unknown_z:
        raise ValueError(
            "Unknown mezp_addition value(s): " + ", ".join(unknown_z)
        )

    df["P_added_uM"] = df["nutrient_ratio"].map(P_MAP).astype(float)
    df["MeZP"] = df["mezp_addition"].map(Z_MAP)
    df["Zplus"] = (df["MeZP"] == "Z+").astype(int)

    return df


# ======================================================================
# TOTAL ABUNDANCE + BIOMASS BY TANK × DAY
# ======================================================================

def aggregate_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use Eurytemora observations within each tank and sampling day
    for both abundance and biomass.
    """

    total = (
        df.groupby(
            [
                "date",
                "day",
                "tank",
                "P_added_uM",
                "MeZP",
                "Zplus",
            ],
            as_index=False,
            dropna=False,
        )[["abundance_ind_l", "biomass_ind_l"]]
        .sum()
        .rename(
            columns={
                "abundance_ind_l": "total_abundance_ind_l",
                "biomass_ind_l": "total_biomass_ind_l",
            }
        )
        .sort_values(["tank", "day"])
        .reset_index(drop=True)
    )

    return total


# ======================================================================
# TIME-SERIES FIGURE
# ======================================================================

def plot_total_time_series(
    total: pd.DataFrame,
    response_col: str,
    ylabel: str,
    output_path: Path,
):
    """
    Two-panel trajectory figure:
    Z− on the left, Z+ on the right, common P legend at the top.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.5, 7.4),
        sharex=True,
        sharey=True,
    )

    for ax, zlabel in zip(axes, ["Z−", "Z+"]):

        zdata = total[total["MeZP"] == zlabel]

        for p in P_ORDER:
            g = (
                zdata[zdata["P_added_uM"] == p]
                .sort_values("day")
            )

            if g.empty:
                continue

            ax.plot(
                g["day"],
                g[response_col],
                marker="o",
                markersize=7.5,
                linewidth=2.4,
                color=P_COLORS[p],
                label=f"{p:g} µM",
            )

        ax.set_title(
            zlabel,
            fontsize=21,
            fontweight="bold",
            pad=12,
        )

        ax.set_xlabel(
            "Day",
            fontsize=17,
            fontweight="bold",
        )

        ax.tick_params(
            axis="both",
            labelsize=12,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(
        ylabel,
        fontsize=17,
        fontweight="bold",
    )

    handles = [
        plt.Line2D(
            [0],
            [0],
            color=P_COLORS[p],
            marker="o",
            linewidth=2.4,
            markersize=7.5,
            label=f"{p:g} µM",
        )
        for p in P_ORDER
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(0.5, 1.01),
        handlelength=2.2,
        columnspacing=2.0,
    )

    fig.subplots_adjust(
        top=0.80,
        wspace=0.08,
        left=0.08,
        right=0.98,
        bottom=0.12,
    )

    fig.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)


# ======================================================================
# AUC CALCULATION
# ======================================================================

def trapezoid_auc(day, values) -> float:
    order = np.argsort(day)

    x = np.asarray(day, dtype=float)[order]
    y = np.asarray(values, dtype=float)[order]

    return float(np.trapezoid(y, x=x))


def calculate_tank_auc(
    total: pd.DataFrame,
    response_col: str,
    auc_col: str,
) -> pd.DataFrame:
    """Reduce each tank trajectory to one independent AUC value."""

    rows = []

    for tank, g in total.groupby("tank"):

        g = g.sort_values("day")

        p_values = g["P_added_uM"].unique()
        z_values = g["MeZP"].unique()

        if len(p_values) != 1:
            raise ValueError(
                f"Tank {tank} has multiple P values: {p_values}"
            )

        if len(z_values) != 1:
            raise ValueError(
                f"Tank {tank} has multiple Z values: {z_values}"
            )

        rows.append(
            {
                "tank": tank,
                "P_added_uM": float(p_values[0]),
                "MeZP": str(z_values[0]),
                "Zplus": int(g["Zplus"].iloc[0]),
                auc_col: trapezoid_auc(
                    g["day"].to_numpy(),
                    g[response_col].to_numpy(),
                ),
            }
        )

    auc = (
        pd.DataFrame(rows)
        .sort_values(["P_added_uM", "Zplus"])
        .reset_index(drop=True)
    )

    if auc["tank"].nunique() != 8:
        print(
            f"WARNING: expected 8 tanks, found {auc['tank'].nunique()}."
        )

    return auc


# ======================================================================
# PRIMARY ADDITIVE MODEL
# ======================================================================

def fit_additive_model(
    auc: pd.DataFrame,
    auc_col: str,
):
    X = sm.add_constant(
        auc[["P_added_uM", "Zplus"]],
        has_constant="add",
    )

    y = auc[auc_col]

    return sm.OLS(y, X).fit()


# ======================================================================
# FREEDMAN–LANE PERMUTATION TEST
# ======================================================================

def full_model_t(y, P, Z, term):
    X = sm.add_constant(
        pd.DataFrame(
            {
                "P_added_uM": P,
                "Zplus": Z,
            }
        ),
        has_constant="add",
    )

    fit = sm.OLS(y, X).fit()

    if term == "P":
        return float(fit.tvalues["P_added_uM"])

    if term == "Z":
        return float(fit.tvalues["Zplus"])

    raise ValueError("term must be 'P' or 'Z'")


def freedman_lane(
    auc: pd.DataFrame,
    auc_col: str,
    term: str,
    n_perm: int,
    seed: int,
) -> dict:
    """
    Term-specific Freedman–Lane residual permutation test.

    The calculation is algebraically the same as repeatedly fitting the
    full OLS model, but uses a fixed-matrix NumPy implementation inside
    the permutation loop so 9,999 permutations run much faster.
    """

    y = auc[auc_col].to_numpy(float)
    P = auc["P_added_uM"].to_numpy(float)
    Z = auc["Zplus"].to_numpy(float)

    X_full = np.column_stack([
        np.ones(len(y)),
        P,
        Z,
    ])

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

    # Observed full-model t statistic.
    full = sm.OLS(y, X_full).fit()
    observed_t = float(full.tvalues[term_index])

    # Reduced model used by Freedman–Lane.
    reduced = sm.OLS(y, X_reduced).fit()
    fitted = np.asarray(reduced.fittedvalues, dtype=float)
    residuals = np.asarray(reduced.resid, dtype=float)

    # Pre-compute matrices for fast repeated full-model OLS fits.
    xtx_inv = np.linalg.inv(X_full.T @ X_full)
    beta_operator = xtx_inv @ X_full.T
    df_resid = len(y) - X_full.shape[1]
    variance_factor = float(xtx_inv[term_index, term_index])

    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_perm):
        y_perm = fitted + rng.permutation(residuals)

        beta = beta_operator @ y_perm
        resid = y_perm - X_full @ beta
        mse = float((resid @ resid) / df_resid)
        se_term = np.sqrt(mse * variance_factor)
        t_perm = float(beta[term_index] / se_term)

        if abs(t_perm) >= abs(observed_t):
            exceedances += 1

    return {
        "term": term,
        "observed_t": observed_t,
        "permutation_p": (exceedances + 1) / (n_perm + 1),
        "n_permutations": n_perm,
    }


# ======================================================================
# MODEL-BASED PREDICTION CI
# ======================================================================

def linear_prediction_ci(model, vector):
    v = np.asarray(vector, dtype=float)

    params = model.params.to_numpy()
    covariance = model.cov_params().to_numpy()

    estimate = float(v @ params)

    se = float(
        np.sqrt(
            v @ covariance @ v
        )
    )

    critical = stats.t.ppf(
        0.975,
        model.df_resid,
    )

    return (
        estimate,
        se,
        estimate - critical * se,
        estimate + critical * se,
    )


# ======================================================================
# ADJUSTED P-EFFECT FIGURE
# ======================================================================

def plot_adjusted_p_effect(
    auc,
    auc_col,
    model,
    permutation_p,
    ylabel,
    output_path,
):

    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    for zlabel in ["Z−", "Z+"]:

        g = auc[auc["MeZP"] == zlabel]

        ax.scatter(
            g["P_added_uM"],
            g[auc_col],
            marker="o",
            s=90,
            color=Z_COLORS[zlabel],
            label=zlabel,
            zorder=3,
        )

    x = np.linspace(
        auc["P_added_uM"].min(),
        auc["P_added_uM"].max(),
        250,
    )

    mean_z = auc["Zplus"].mean()

    fitted = (
        model.params["const"]
        + model.params["P_added_uM"] * x
        + model.params["Zplus"] * mean_z
    )

    ax.plot(
        x,
        fitted,
        linewidth=2.4,
        color=FITTED_LINE_COLOR,
        label="Adjusted P effect",
        zorder=2,
    )

    box_text = (
        f"βP = {model.params['P_added_uM']:.2f}\n"
        f"SE = {model.bse['P_added_uM']:.2f}\n"
        f"pperm = {permutation_p:.3f}\n"
        f"R² = {model.rsquared:.3f}"
    )

    ax.text(
        0.50,
        0.79,
        box_text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            alpha=0.90,
            edgecolor="0.65",
        ),
    )

    ax.set_xlabel(
        "Phosphorus addition (µM)",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_ylabel(
        ylabel,
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks(P_ORDER)
    ax.set_xticklabels(
        ["0", "0.518", "1.037", "2.074"]
    )

    ax.tick_params(
        axis="both",
        labelsize=11,
    )

    ax.legend(
        frameon=False,
        fontsize=10,
        ncol=3,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)


# ======================================================================
# ADJUSTED Z-EFFECT FIGURE
# ======================================================================

def plot_adjusted_z_effect(
    auc,
    auc_col,
    model,
    permutation_p,
    ylabel,
    output_path,
):

    mean_p = auc["P_added_uM"].mean()

    zminus = linear_prediction_ci(
        model,
        [1, mean_p, 0],
    )

    zplus = linear_prediction_ci(
        model,
        [1, mean_p, 1],
    )

    fig, ax = plt.subplots(figsize=(6.6, 6.2))

    for pos, zlabel in [
        (0, "Z−"),
        (1, "Z+"),
    ]:

        values = auc.loc[
            auc["MeZP"] == zlabel,
            auc_col,
        ].to_numpy()

        jitter = np.linspace(
            -0.045,
            0.045,
            len(values),
        )

        ax.scatter(
            np.full(len(values), pos) + jitter,
            values,
            marker="o",
            s=85,
            color=Z_COLORS[zlabel],
            zorder=3,
        )

    # Model-adjusted means with 95% CI.
    # No connecting/fitted line because Z is categorical.
    for pos, zlabel, result in [
        (0, "Z−", zminus),
        (1, "Z+", zplus),
    ]:

        estimate, _, lower, upper = result

        ax.errorbar(
            pos,
            estimate,
            yerr=[
                [estimate - lower],
                [upper - estimate],
            ],
            fmt="_",
            markersize=25,
            capsize=5,
            linewidth=2.0,
            color=Z_COLORS[zlabel],
            zorder=4,
        )

    beta_z = model.params["Zplus"]
    sign = "+" if beta_z >= 0 else ""

    box_text = (
        f"βZ+ = {sign}{beta_z:.2f}\n"
        f"SE = {model.bse['Zplus']:.2f}\n"
        f"pperm = {permutation_p:.3f}\n"
        f"R² = {model.rsquared:.3f}"
    )

    ax.text(
        0.50,
        0.79,
        box_text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            alpha=0.90,
            edgecolor="0.65",
        ),
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Z−", "Z+"])

    ax.set_xlabel(
        "MeZP treatment",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_ylabel(
        ylabel,
        fontsize=13,
        fontweight="bold",
    )

    ax.tick_params(
        axis="both",
        labelsize=11,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)


# ======================================================================
# MODEL SUMMARY
# ======================================================================

def build_model_summary(
    model,
    p_test,
    z_test,
    response_label,
):
    """
    Return a compact two-row model report.
    No tank-level AUC values are written.
    """

    ci = model.conf_int(alpha=0.05)

    shapiro = stats.shapiro(model.resid)

    rows = [
        {
            "response": response_label,
            "term": "P added (µM)",
            "beta": model.params["P_added_uM"],
            "SE": model.bse["P_added_uM"],
            "t": model.tvalues["P_added_uM"],
            "parametric_p": model.pvalues["P_added_uM"],
            "permutation_p": p_test["permutation_p"],
            "CI95_low": ci.loc["P_added_uM", 0],
            "CI95_high": ci.loc["P_added_uM", 1],
            "n_tanks": int(model.nobs),
            "R_squared": model.rsquared,
            "adjusted_R_squared": model.rsquared_adj,
            "F_statistic": model.fvalue,
            "overall_parametric_p": model.f_pvalue,
            "AIC": model.aic,
            "BIC": model.bic,
            "Shapiro_W": shapiro.statistic,
            "Shapiro_p": shapiro.pvalue,
            "model": "AUC ~ P_added_uM + Zplus",
        },
        {
            "response": response_label,
            "term": "Z+ vs Z−",
            "beta": model.params["Zplus"],
            "SE": model.bse["Zplus"],
            "t": model.tvalues["Zplus"],
            "parametric_p": model.pvalues["Zplus"],
            "permutation_p": z_test["permutation_p"],
            "CI95_low": ci.loc["Zplus", 0],
            "CI95_high": ci.loc["Zplus", 1],
            "n_tanks": int(model.nobs),
            "R_squared": model.rsquared,
            "adjusted_R_squared": model.rsquared_adj,
            "F_statistic": model.fvalue,
            "overall_parametric_p": model.f_pvalue,
            "AIC": model.aic,
            "BIC": model.bic,
            "Shapiro_W": shapiro.statistic,
            "Shapiro_p": shapiro.pvalue,
            "model": "AUC ~ P_added_uM + Zplus",
        },
    ]

    return pd.DataFrame(rows)


# ======================================================================
# ONE COMPLETE RESPONSE ANALYSIS
# ======================================================================

def run_response_analysis(
    total,
    response_col,
    auc_col,
    response_label,
    time_series_ylabel,
    auc_ylabel,
    time_series_file,
    p_effect_file,
    z_effect_file,
    summary_file,
    n_perm,
    seed,
    outdir,
):
    """Run the full existing workflow for one response."""

    plot_total_time_series(
        total,
        response_col=response_col,
        ylabel=time_series_ylabel,
        output_path=outdir / time_series_file,
    )

    auc = calculate_tank_auc(
        total,
        response_col=response_col,
        auc_col=auc_col,
    )

    model = fit_additive_model(
        auc,
        auc_col=auc_col,
    )

    p_test = freedman_lane(
        auc,
        auc_col=auc_col,
        term="P",
        n_perm=n_perm,
        seed=seed,
    )

    z_test = freedman_lane(
        auc,
        auc_col=auc_col,
        term="Z",
        n_perm=n_perm,
        seed=seed + 1,
    )

    plot_adjusted_p_effect(
        auc,
        auc_col=auc_col,
        model=model,
        permutation_p=p_test["permutation_p"],
        ylabel=auc_ylabel,
        output_path=outdir / p_effect_file,
    )

    plot_adjusted_z_effect(
        auc,
        auc_col=auc_col,
        model=model,
        permutation_p=z_test["permutation_p"],
        ylabel=auc_ylabel,
        output_path=outdir / z_effect_file,
    )

    summary = build_model_summary(
        model,
        p_test,
        z_test,
        response_label=response_label,
    )

    summary.to_csv(
        outdir / summary_file,
        index=False,
    )

    return auc, model, p_test, z_test, summary


# ======================================================================
# PRINT RESULTS
# ======================================================================

def print_model_results(
    heading,
    model,
    p_test,
    z_test,
):
    print(f"\n{heading}")
    print("=" * 70)

    print("\nPrimary additive model:")
    print(
        f"AUC = {model.params['const']:.3f}"
        f" + ({model.params['P_added_uM']:.3f}) × P"
        f" + ({model.params['Zplus']:.3f}) × Zplus"
    )

    print("\nP effect:")
    print(
        f"β = {model.params['P_added_uM']:.3f}; "
        f"SE = {model.bse['P_added_uM']:.3f}; "
        f"t = {model.tvalues['P_added_uM']:.3f}; "
        f"parametric p = {model.pvalues['P_added_uM']:.4f}; "
        f"permutation p = {p_test['permutation_p']:.4f}"
    )

    print("\nZ+ effect:")
    print(
        f"β = {model.params['Zplus']:.3f}; "
        f"SE = {model.bse['Zplus']:.3f}; "
        f"t = {model.tvalues['Zplus']:.3f}; "
        f"parametric p = {model.pvalues['Zplus']:.4f}; "
        f"permutation p = {z_test['permutation_p']:.4f}"
    )

    print("\nModel fit:")
    print(
        f"R² = {model.rsquared:.3f}; "
        f"adjusted R² = {model.rsquared_adj:.3f}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Eurytemora abundance + biomass analysis with "
            "time-series plots, adjusted-effect plots, and model summaries."
        )
    )

    parser.add_argument(
        "input_csv",
        nargs="?",
        default=DEFAULT_INPUT_CSV,
        help=(
            "Path to mezp.csv "
            f"(default: {DEFAULT_INPUT_CSV})"
        ),
    )

    parser.add_argument(
        "--permutations",
        type=int,
        default=N_PERM,
        help="Number of Freedman–Lane permutations (default: 9999)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for permutation tests",
    )

    args = parser.parse_args()

    input_path = Path(args.input_csv)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # Save all outputs directly beside the input CSV.
    outdir = input_path.resolve().parent

    raw = pd.read_csv(input_path)
    df = prepare_data(raw)

    # Eurytemora only
    df = df[
        df["category"].astype(str).str.strip().str.lower() == "eurytemora"
    ].copy()

    if df.empty:
        raise ValueError("No Eurytemora observations were found in the input CSV.")

    total = aggregate_totals(df)

    # --------------------------------------------------------------
    # ABUNDANCE — existing analysis preserved
    # --------------------------------------------------------------
    (
        abundance_auc,
        abundance_model,
        abundance_p_test,
        abundance_z_test,
        abundance_summary,
    ) = run_response_analysis(
        total=total,
        response_col="total_abundance_ind_l",
        auc_col="AUC_abundance_ind_day_L",
        response_label="Eurytemora abundance",
        time_series_ylabel="Eurytemora abundance (ind/L)",
        auc_ylabel="Eurytemora abundance AUC (ind·day/L)",
        time_series_file="01_eurytemora_abundance_time_series.png",
        p_effect_file="02_eurytemora_abundance_adjusted_P_effect.png",
        z_effect_file="03_eurytemora_abundance_adjusted_Z_effect.png",
        summary_file="eurytemora_abundance_model_summary_report.csv",
        n_perm=args.permutations,
        seed=args.seed,
        outdir=outdir,
    )

    # --------------------------------------------------------------
    # BIOMASS — same analysis added
    # --------------------------------------------------------------
    (
        biomass_auc,
        biomass_model,
        biomass_p_test,
        biomass_z_test,
        biomass_summary,
    ) = run_response_analysis(
        total=total,
        response_col="total_biomass_ind_l",
        auc_col="AUC_biomass_day_L",
        response_label="Eurytemora biomass",
        time_series_ylabel="Eurytemora biomass (μg/L)",
        auc_ylabel="Eurytemora biomass AUC (μg·day/L)",
        time_series_file="04_eurytemora_biomass_time_series.png",
        p_effect_file="05_eurytemora_biomass_adjusted_P_effect.png",
        z_effect_file="06_eurytemora_biomass_adjusted_Z_effect.png",
        summary_file="eurytemora_biomass_model_summary_report.csv",
        n_perm=args.permutations,
        seed=args.seed + 100,
        outdir=outdir,
    )

    # Combined summary for convenience.
    combined_summary = pd.concat(
        [abundance_summary, biomass_summary],
        ignore_index=True,
    )

    combined_summary.to_csv(
        outdir / "eurytemora_combined_abundance_biomass_model_summary.csv",
        index=False,
    )

    print_model_results(
        "SPRING 2025 — EURYTEMORA ABUNDANCE",
        abundance_model,
        abundance_p_test,
        abundance_z_test,
    )

    print_model_results(
        "SPRING 2025 — EURYTEMORA BIOMASS",
        biomass_model,
        biomass_p_test,
        biomass_z_test,
    )

    print("\nSaved directly to:")
    print(outdir.resolve())

    print("\nFiles:")
    print("  01_total_abundance_time_series.png")
    print("  02_adjusted_P_effect.png")
    print("  03_adjusted_Z_effect.png")
    print("  model_summary_report.csv")
    print("  04_total_biomass_time_series.png")
    print("  05_biomass_adjusted_P_effect.png")
    print("  06_biomass_adjusted_Z_effect.png")
    print("  biomass_model_summary_report.csv")
    print("  combined_abundance_biomass_model_summary.csv")


if __name__ == "__main__":
    main()
