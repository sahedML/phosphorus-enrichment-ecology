#!/usr/bin/env python3
"""
MeZP diversity: Shannon H', taxonomic richness S, and Pielou evenness J'.

ONE script performs:
  1. Daily community diversity calculations from raw taxon abundance.
  2. Time-weighted means (trapezoidal integration) for each tank.
  3. Two-sided Welch independent-samples t-tests: Z− versus Z+.
  4. One three-panel figure (PNG only) and three CSV files.

Input:  1. mezp.csv (in the same directory as this script)
Output: 3. MeZP_daily_diversity.csv
        5. MeZP_tank_diversity_TWM.csv
        6. MeZP_diversity_Welch_results.csv
        7. MeZP_diversity_three_panel.png

No phosphorus-effect model, paired tests, permutation tests, or PDF.
P is retained only as metadata in the daily/tank CSVs.

IMPORTANT: Pielou J' = H'/ln(S) is undefined for S=1.
For consistency with the previous richness/evenness workflow,
J'=0 is assigned to single-taxon samples. Report this convention.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ------------------------------------------------------------
# 1. Paths and experimental metadata
# ------------------------------------------------------------
HERE = Path(__file__).resolve().parent
INPUT = HERE / "1. mezp.csv"
DAILY_CSV = HERE / "3. MeZP_daily_diversity.csv"
TANK_CSV = HERE / "5. MeZP_tank_diversity_TWM.csv"
STATS_CSV = HERE / "6. MeZP_diversity_Welch_results.csv"
FIGURE_PNG = HERE / "7. MeZP_diversity_three_panel.png"

P_MAP = {"control": 0.0, "64:1": 0.518, "32:1": 1.037, "16:1": 2.074}
Z_MAP = {"no": "Z−", "yes": "Z+"}
METRICS = [
    ("Shannon_H", "Shannon diversity (H′)", "Shannon diversity"),
    ("Richness", "Taxonomic richness (S)", "Taxonomic richness"),
    ("Pielou_J", "Pielou evenness (J′)", "Pielou evenness"),
]

# ------------------------------------------------------------
# 2. Load and validate raw data
# ------------------------------------------------------------
if not INPUT.is_file():
    raise FileNotFoundError(f"Raw data file not found: {INPUT}")

raw = pd.read_csv(INPUT)
required = [
    "tank", "mezp_addition", "nutrient_ratio", "category",
    "day", "abundance (ind/L)"
]
missing = set(required) - set(raw.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

for col in ["tank", "mezp_addition", "nutrient_ratio", "category"]:
    raw[col] = raw[col].astype("string").str.strip()

raw["Z"] = raw["mezp_addition"].str.lower().map(Z_MAP)
raw["P_added_uM"] = raw["nutrient_ratio"].str.lower().map(P_MAP)
raw["day"] = pd.to_numeric(raw["day"], errors="coerce")
raw["abundance"] = pd.to_numeric(raw["abundance (ind/L)"], errors="coerce")
raw["taxon"] = raw["category"]

needed = ["tank", "Z", "P_added_uM", "day", "taxon", "abundance"]
if raw[needed].isna().any().any():
    raise ValueError("Missing/invalid values in tank, treatments, day, taxon, or abundance.")
if (raw["abundance"] < 0).any():
    raise ValueError("Negative abundance detected.")
if (raw.groupby("tank")[["Z", "P_added_uM"]].nunique() > 1).any().any():
    raise ValueError("Inconsistent treatment assignment within a tank.")

# ------------------------------------------------------------
# 3. Daily Shannon, richness, and Pielou evenness
# ------------------------------------------------------------
long = raw.groupby(
    ["tank", "P_added_uM", "Z", "day", "taxon"], as_index=False
)["abundance"].sum()

daily_rows = []
for (tank_id, p_added, z, day), group in long.groupby(
    ["tank", "P_added_uM", "Z", "day"]
):
    abundance = group["abundance"].to_numpy(float)
    positive = abundance[abundance > 0]
    if positive.size == 0:
        raise ValueError(f"Zero total abundance: tank {tank_id}, day {day}")
    proportions = positive / positive.sum()
    H = float(-np.sum(proportions * np.log(proportions)))
    S = int(positive.size)
    J = float(H / np.log(S)) if S > 1 else 0.0
    daily_rows.append({
        "tank": tank_id, "P_added_uM": p_added, "Z": z,
        "day": day, "Shannon_H": H, "Richness": S, "Pielou_J": J
    })

daily = pd.DataFrame(daily_rows).sort_values(["tank", "day"]).reset_index(drop=True)
if daily.duplicated(["tank", "day"]).any():
    raise ValueError("Duplicate tank/day in daily output.")

# ------------------------------------------------------------
# 4. Time-weighted means: one observation per tank
# ------------------------------------------------------------
tank_rows = []
for (tank_id, p_added, z), group in daily.groupby(["tank", "P_added_uM", "Z"]):
    group = group.sort_values("day")
    days = group["day"].to_numpy(float)
    if len(days) < 2 or np.any(np.diff(days) <= 0):
        raise ValueError(f"Invalid sampling dates for tank {tank_id}")
    duration = days[-1] - days[0]
    row = {
        "tank": tank_id, "P_added_uM": p_added, "Z": z,
        "n_days": len(days), "first_day": days[0], "last_day": days[-1]
    }
    for metric, _, _ in METRICS:
        values = group[metric].to_numpy(float)
        row[f"{metric}_TWM"] = float(np.trapezoid(values, days) / duration)
    tank_rows.append(row)

tank = pd.DataFrame(tank_rows).sort_values(["Z", "tank"]).reset_index(drop=True)
if tank[["first_day", "last_day"]].drop_duplicates().shape[0] != 1:
    raise ValueError("Tank sampling windows differ; do not compare TWM directly.")
counts = tank.groupby("Z").size().to_dict()
if counts != {"Z+": 4, "Z−": 4}:
    raise ValueError(f"Expected four independent tanks per Z treatment, found {counts}")

# ------------------------------------------------------------
# 5. Independent Welch t-tests, ignoring phosphorus
# ------------------------------------------------------------
result_rows = []
for metric, _, description in METRICS:
    col = f"{metric}_TWM"
    minus = tank.loc[tank["Z"] == "Z−", col].to_numpy(float)
    plus = tank.loc[tank["Z"] == "Z+", col].to_numpy(float)
    test = stats.ttest_ind(plus, minus, equal_var=False, alternative="two-sided")
    ci = test.confidence_interval(confidence_level=0.95)
    result_rows.append({
        "metric": metric, "description": description,
        "test": "Welch independent two-sample t-test",
        "n_Zminus": len(minus), "n_Zplus": len(plus),
        "mean_Zminus": minus.mean(), "mean_Zplus": plus.mean(),
        "sd_Zminus": minus.std(ddof=1), "sd_Zplus": plus.std(ddof=1),
        "mean_difference_Zplus_minus_Zminus": plus.mean() - minus.mean(),
        "t_statistic": test.statistic, "degrees_of_freedom": test.df,
        "p_value": test.pvalue, "CI95_lower": ci.low, "CI95_upper": ci.high
    })
results = pd.DataFrame(result_rows)

# ------------------------------------------------------------
# 6. One publication-style three-panel figure (PNG only)
# ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.labelsize": 14, "xtick.labelsize": 13,
    "ytick.labelsize": 11, "axes.linewidth": 1.1
})
colors = ["#0072B2", "#E69F00"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
for panel, (ax, (metric, ylabel, _)) in enumerate(zip(axes, METRICS)):
    col = f"{metric}_TWM"
    groups = [tank.loc[tank["Z"] == z, col].to_numpy(float)
              for z in ["Z−", "Z+"]]
    bp = ax.boxplot(
        groups, positions=[1, 2], widths=0.48, patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 2},
        whiskerprops={"color": "black", "linewidth": 1.4},
        capprops={"color": "black", "linewidth": 1.4}
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set(facecolor=color, edgecolor=color, alpha=0.25, linewidth=1.7)
    for i, (values, color) in enumerate(zip(groups, colors), start=1):
        ax.scatter(
            i + np.linspace(-0.09, 0.09, len(values)), values,
            s=80, color=color, edgecolor="white", linewidth=0.9, zorder=5
        )
    p = float(results.loc[results["metric"] == metric, "p_value"].iloc[0])
    p_label = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.text(
        0.5, 1.025, f"Welch's t-test\n{p_label}",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=12, clip_on=False
    )
    ax.set_xticks([1, 2], ["Z−", "Z+"])
    ax.set_xlim(0.5, 2.5)
    ax.set_ylabel(f"Time-weighted {ylabel[0].lower() + ylabel[1:]}")
    values = np.concatenate(groups)
    span = float(values.max() - values.min()) or 0.1
    ax.set_ylim(values.min() - 0.09 * span, values.max() + 0.18 * span)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=5, width=1.1)
    ax.text(-0.11, 1.04, "ABC"[panel], transform=ax.transAxes,
            fontsize=18, fontweight="bold", va="top")

fig.tight_layout(w_pad=3.2, rect=[0, 0, 1, 0.89])

# Save CSVs and PNG in the same directory as the script.
daily.to_csv(DAILY_CSV, index=False)
tank.to_csv(TANK_CSV, index=False)
results.to_csv(STATS_CSV, index=False)
fig.savefig(FIGURE_PNG, dpi=600, bbox_inches="tight")
plt.close(fig)

print("\nTANK-LEVEL DIVERSITY:\n", tank.to_string(index=False))
print("\nWELCH TEST RESULTS:\n", results.to_string(index=False))
print("\nSaved outputs:")
for path in [DAILY_CSV, TANK_CSV, STATS_CSV, FIGURE_PNG]:
    print(" -", path.name)
print("\nNote: Pielou evenness is set to zero when richness = 1.")
