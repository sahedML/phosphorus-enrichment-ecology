#!/usr/bin/env python3
"""
Spring 2025 mesocosm — POM / mesozooplankton stoichiometry analysis
===================================================================

Purpose
-------
Analyze POC, PON, POP, C:N, C:P, and N:P for each size class in pom.csv:

    Meso
    Micro
    Nano+Pico

Experimental unit
-----------------
Tank (8 tanks total).

IMPORTANT phosphorus mapping
----------------------------
P addition is derived ONLY from nutrient_ratio, because the raw
`treatment` column in pom.csv is not reliable for this purpose.

Correct mapping:
    Control = 0.000 µM
    64:1    = 0.518 µM
    32:1    = 1.037 µM
    16:1    = 2.074 µM

MeZP:
    Z− = no (reference)
    Z+ = yes

Responses
---------
Concentrations:
    POC (µg/L)
    PON (µg/L)
    POP (µg/L)

Elemental ratios:
    C:N
    C:P
    N:P

Workflow
--------
1. Read pom.csv.
2. Derive continuous P treatment from nutrient_ratio.
3. Keep the three size classes separately: Meso, Micro, Nano+Pico.
4. Perform ratio quality control:
      - raw POC/PON/POP concentrations are retained, including measured zeros;
      - C:N is set to NA when C:N <= 0, POC <= 0, or PON <= 0;
      - C:P is set to NA when C:P <= 0, POC <= 0, or POP <= 0;
      - N:P is set to NA when N:P <= 0, PON <= 0, or POP <= 0.
5. Reduce repeated sampling to one time-weighted mean per Tank × size class
   using the actual observation days.
6. For every size class and response, fit:
       time-weighted mean ~ P_added_uM + Zplus
7. Use term-specific Freedman–Lane residual permutation p-values
   as the primary inference.
8. Create adjusted-effect plots ONLY for C:N, C:P, and N:P:
      - P plot: observed tank points + one adjusted fitted P line;
      - Z plot: observed tank points + P-adjusted means ± 95% CI;
      - no connecting line between Z− and Z+.
9. Plot annotation boxes show ONLY β and permutation p.
10. Save all CSV and PNG outputs directly beside the input pom.csv.

Interpretation note
-------------------
The "Meso" fraction is a bulk mesozooplankton/community fraction, not a
species-specific POM food fraction. Its elemental ratios should therefore
be interpreted as community-level stoichiometry rather than species-level
homeostasis.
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

DEFAULT_INPUT_CSV = "/Users/kanishkwa/Downloads/spring_exp/stats/3. elemental stoichiometry/1. pom.csv"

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

SIZE_CLASSES = ["Meso", "Micro", "Nano+Pico"]

Z_COLORS = {
    "Z−": "#0072B2",
    "Z+": "#D55E00",
}

ADJUSTED_LINE_COLOR = "#009E73"

N_PERM = 9999
RANDOM_SEED = 20260913


# =====================================================================
# DATA PREPARATION
# =====================================================================

def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    required = {
        "date",
        "day",
        "tank",
        "treatment",
        "mezp_addition",
        "nutrient_ratio",
        "size_fraction",
        "POC (ug/L)",
        "PON (ug/L)",
        "POP (ug/L)",
        "C:N",
        "C:P",
        "N:P",
    }

    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = raw.copy()

    for col in [
        "tank",
        "treatment",
        "mezp_addition",
        "nutrient_ratio",
        "size_fraction",
    ]:
        df[col] = df[col].astype(str).str.strip()

    df["nutrient_ratio"] = df["nutrient_ratio"].str.lower()
    df["mezp_addition"] = df["mezp_addition"].str.lower()

    for col in [
        "day",
        "POC (ug/L)",
        "PON (ug/L)",
        "POP (ug/L)",
        "C:N",
        "C:P",
        "N:P",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Standardize size-class capitalization safely.
    size_lookup = {
        "meso": "Meso",
        "micro": "Micro",
        "nano+pico": "Nano+Pico",
    }
    df["size_fraction"] = (
        df["size_fraction"]
        .str.lower()
        .map(size_lookup)
    )

    if df["size_fraction"].isna().any():
        bad = raw.loc[df["size_fraction"].isna(), "size_fraction"].astype(str).unique()
        raise ValueError(f"Unknown size_fraction labels: {list(bad)}")

    unknown_p = sorted(set(df["nutrient_ratio"]) - set(P_MAP))
    if unknown_p:
        raise ValueError(f"Unknown nutrient_ratio labels: {unknown_p}")

    unknown_z = sorted(set(df["mezp_addition"]) - set(Z_MAP))
    if unknown_z:
        raise ValueError(f"Unknown MeZP labels: {unknown_z}")

    # CRITICAL: derive P from nutrient_ratio, NOT the raw treatment column.
    df["P_added_uM"] = df["nutrient_ratio"].map(P_MAP).astype(float)
    df["MeZP"] = df["mezp_addition"].map(Z_MAP)
    df["Zplus"] = (df["MeZP"] == "Z+").astype(int)

    # Convenient internal response names.
    df["POC"] = df["POC (ug/L)"]
    df["PON"] = df["PON (ug/L)"]
    df["POP"] = df["POP (ug/L)"]
    df["CN"] = df["C:N"]
    df["CP"] = df["C:P"]
    df["NP"] = df["N:P"]

    # -------------------------------------------------------------
    # Ratio quality control
    # -------------------------------------------------------------
    # Concentrations remain untouched, including measured zeros.
    # Ratios are undefined / biologically uninterpretable if the
    # supplied ratio is non-positive or either constituent is <= 0.
    df.loc[
        (df["CN"] <= 0) | (df["POC"] <= 0) | (df["PON"] <= 0),
        "CN",
    ] = np.nan

    df.loc[
        (df["CP"] <= 0) | (df["POC"] <= 0) | (df["POP"] <= 0),
        "CP",
    ] = np.nan

    df.loc[
        (df["NP"] <= 0) | (df["PON"] <= 0) | (df["POP"] <= 0),
        "NP",
    ] = np.nan

    return df


# =====================================================================
# TIME-WEIGHTED MEANS
# =====================================================================

def time_weighted_mean(day: np.ndarray, y: np.ndarray) -> float:
    day = np.asarray(day, dtype=float)
    y = np.asarray(y, dtype=float)

    keep = np.isfinite(day) & np.isfinite(y)
    x = day[keep]
    v = y[keep]

    if len(x) < 2:
        return np.nan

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


def response_coverage(day: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    day = np.asarray(day, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(day) & np.isfinite(y)

    if keep.sum() == 0:
        return np.nan, np.nan, 0

    x = np.unique(day[keep])
    return float(x.min()), float(x.max()), int(len(x))


def calculate_tank_summaries(df: pd.DataFrame) -> pd.DataFrame:
    responses = ["POC", "PON", "POP", "CN", "CP", "NP"]
    rows = []

    for (size_class, tank), g in df.groupby(["size_fraction", "tank"]):
        row = {
            "size_class": size_class,
            "tank": tank,
            "P_added_uM": float(g["P_added_uM"].iloc[0]),
            "MeZP": g["MeZP"].iloc[0],
            "Zplus": int(g["Zplus"].iloc[0]),
        }

        for response in responses:
            start, end, n_days = response_coverage(
                g["day"].to_numpy(float),
                g[response].to_numpy(float),
            )
            row[f"{response}_start_day"] = start
            row[f"{response}_end_day"] = end
            row[f"{response}_n_days"] = n_days
            row[f"twmean_{response}"] = time_weighted_mean(
                g["day"].to_numpy(float),
                g[response].to_numpy(float),
            )

        rows.append(row)

    order = pd.CategoricalDtype(SIZE_CLASSES, ordered=True)
    out = pd.DataFrame(rows)
    out["size_class"] = out["size_class"].astype(order)

    return (
        out.sort_values(["size_class", "P_added_uM", "Zplus"])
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

    if len(use) < 4:
        raise ValueError(
            f"Too few independent tanks ({len(use)}) for response {response}."
        )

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


def safe_shapiro(residuals):
    residuals = np.asarray(residuals, dtype=float)
    if len(residuals) < 3:
        return np.nan, np.nan
    s = stats.shapiro(residuals)
    return float(s.statistic), float(s.pvalue)


def run_models(
    summaries: pd.DataFrame,
    n_perm: int,
    seed: int,
) -> pd.DataFrame:

    response_specs = {
        "twmean_POC": ("POC", "µg/L"),
        "twmean_PON": ("PON", "µg/L"),
        "twmean_POP": ("POP", "µg/L"),
        "twmean_CN": ("C:N", "molar ratio"),
        "twmean_CP": ("C:P", "molar ratio"),
        "twmean_NP": ("N:P", "molar ratio"),
    }

    rows = []
    counter = 0

    for size_class in SIZE_CLASSES:
        sub = summaries[summaries["size_class"].astype(str) == size_class].copy()

        for response, (metric, unit) in response_specs.items():
            fit, use = fit_model(sub, response)

            ptest = freedman_lane(
                use,
                response,
                "P",
                n_perm,
                seed + counter,
            )

            ztest = freedman_lane(
                use,
                response,
                "Z",
                n_perm,
                seed + 1000 + counter,
            )

            shapiro_w, shapiro_p = safe_shapiro(fit.resid)

            rows.append({
                "size_class": size_class,
                "metric": metric,
                "unit": unit,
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
                "overall_model_F": fit.fvalue,
                "overall_model_p": fit.f_pvalue,
                "Shapiro_W": shapiro_w,
                "Shapiro_p": shapiro_p,
            })

            counter += 1

    return pd.DataFrame(rows)


# =====================================================================
# PLOTS
# =====================================================================

def plot_adjusted_P_effect(
    sub: pd.DataFrame,
    size_class: str,
    response: str,
    metric_label: str,
    ylabel: str,
    slug: str,
    outdir: Path,
    n_perm: int,
    seed: int,
) -> None:

    fit, use = fit_model(sub, response)
    p_perm = freedman_lane(
        use, response, "P", n_perm, seed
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

    x = np.linspace(min(P_LEVELS), max(P_LEVELS), 250)

    # Adjusted P effect evaluated at the mean Z coding.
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

    annotation = (
        f"βP = {fit.params['P_added_uM']:+.3f}\n"
        f"Permutation p = {p_perm:.4f}"
    )

    # Place the box low enough that it is less likely to hide points.
    ax.text(
        0.50,
        0.12,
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
        zorder=5,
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
        f"{size_class} — adjusted P effect ({metric_label})",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks(P_LEVELS)
    ax.set_xticklabels(["0", "0.518", "1.037", "2.074"])

    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        outdir / f"{size_class.replace('+', '_plus_')}_{slug}_adjusted_P_effect.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_adjusted_Z_effect(
    sub: pd.DataFrame,
    size_class: str,
    response: str,
    metric_label: str,
    ylabel: str,
    slug: str,
    outdir: Path,
    n_perm: int,
    seed: int,
) -> None:

    fit, use = fit_model(sub, response)
    z_perm = freedman_lane(
        use, response, "Z", n_perm, seed
    )["permutation_p"]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))

    rng = np.random.default_rng(12345)

    for xpos, zgroup in enumerate(["Z−", "Z+"]):
        g = use[use["MeZP"] == zgroup]
        jitter = rng.uniform(-0.055, 0.055, len(g))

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

    p_mean = float(use["P_added_uM"].mean())

    Xnew = pd.DataFrame({
        "const": [1.0, 1.0],
        "P_added_uM": [p_mean, p_mean],
        "Zplus": [0, 1],
    })

    pred = fit.get_prediction(Xnew).summary_frame(alpha=0.05)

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

    # Intentionally NO connecting line between Z− and Z+.

    annotation = (
        f"βZ+ = {fit.params['Zplus']:+.3f}\n"
        f"Permutation p = {z_perm:.4f}"
    )

    ax.text(
        0.50,
        0.12,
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
        zorder=5,
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Z−", "Z+"])

    ax.set_ylabel(
        ylabel,
        fontsize=12,
        fontweight="bold",
    )
    ax.set_title(
        f"{size_class} — adjusted Z effect ({metric_label})",
        fontsize=13,
        fontweight="bold",
    )

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        outdir / f"{size_class.replace('+', '_plus_')}_{slug}_adjusted_Z_effect.png",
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

    # Plot ONLY the elemental-ratio responses requested.
    # POC, PON, and POP are still analyzed statistically and retained
    # in the model-results CSV, but no figures are produced for them.
    specs = [
        ("twmean_CN", "C:N", "Time-weighted mean C:N", "C_N"),
        ("twmean_CP", "C:P", "Time-weighted mean C:P", "C_P"),
        ("twmean_NP", "N:P", "Time-weighted mean N:P", "N_P"),
    ]

    counter = 0

    for size_class in SIZE_CLASSES:
        sub = summaries[summaries["size_class"].astype(str) == size_class].copy()

        for response, metric_label, ylabel, slug in specs:
            plot_adjusted_P_effect(
                sub,
                size_class,
                response,
                metric_label,
                ylabel,
                slug,
                outdir,
                n_perm,
                seed + counter,
            )

            plot_adjusted_Z_effect(
                sub,
                size_class,
                response,
                metric_label,
                ylabel,
                slug,
                outdir,
                n_perm,
                seed + 1000 + counter,
            )

            counter += 1


# =====================================================================
# MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Spring 2025 POC/PON/POP and elemental-ratio analysis "
            "for Meso, Micro, and Nano+Pico size classes."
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
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw = pd.read_csv(input_path)
    data = prepare_data(raw)

    summaries = calculate_tank_summaries(data)
    summaries.to_csv(
        outdir / "POM_all_size_classes_tank_time_weighted_means.csv",
        index=False,
    )

    results = run_models(
        summaries,
        n_perm=args.permutations,
        seed=args.seed,
    )
    results.to_csv(
        outdir / "POM_all_size_classes_model_results.csv",
        index=False,
    )

    make_plots(
        summaries,
        outdir,
        n_perm=args.permutations,
        seed=args.seed,
    )

    print("\nSPRING 2025 — POM / MESO STOICHIOMETRY ANALYSIS")
    print("=" * 72)
    print(results.to_string(index=False))

    print(
        f"\nAll CSV and PNG outputs saved directly beside the input CSV in:\n"
        f"{outdir.resolve()}"
    )


if __name__ == "__main__":
    main()
