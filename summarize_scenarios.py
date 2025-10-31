# summarize_scenarios.py
# Builds SCN_final_summary.csv and SCN_final_bars.png (colored bars, 95% CI)

from pathlib import Path
import matplotlib
import math
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OUTROOT = Path("data/outputs")
INDEX_CSV = OUTROOT / "scenarios_index.csv"
SUMMARY_CSV = OUTROOT / "SCN_final_summary.csv"
BARS_PNG = OUTROOT / "SCN_final_bars.png"

# Preferred display order (fallback to alphabetical for anything not listed)
PREFERRED_ORDER = [
    "baseline",
    "policy_on",
    "cooldown3_sat05",
    "strict_feasibility",
    "pessimistic_constraints",
]

def load_final_share(run_outdir: str) -> float:
    traj_path = Path(run_outdir) / "baseline_trajectory.csv"
    df = pd.read_csv(traj_path)
    return float(df["adoption_share"].iloc[-1])

def main():
    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"Missing {INDEX_CSV}")

    idx = pd.read_csv(INDEX_CSV)

    # Compute final adoption for every run (robust to re-runs)
    finals = []
    for _, row in idx.iterrows():
        outdir = Path(row["outdir"])
        traj = outdir / "baseline_trajectory.csv"
        if not traj.exists():
            # Skip if a run folder was created but trajectory not written
            continue
        final_share = load_final_share(str(outdir))
        finals.append({
            "scenario": row["scenario"],
            "run_id": row["run_id"],
            "final_share": final_share,
        })

    if not finals:
        raise RuntimeError("No runs with baseline_trajectory.csv found.")

    df_final = pd.DataFrame(finals)

    # Aggregate per scenario
    agg = df_final.groupby("scenario").agg(
        n_runs=("final_share", "count"),
        final_mean=("final_share", "mean"),
        final_sd=("final_share", "std"),
    ).reset_index()

    # Replace NaN SD (n=1) with 0
    agg["final_sd"] = agg["final_sd"].fillna(0.0)

    # 95% CI (normal approx): mean ± 1.96 * sd / sqrt(n)
    agg["final_se"] = agg["final_sd"] / np.sqrt(agg["n_runs"].clip(lower=1))
    agg["final_ci95"] = 1.96 * agg["final_se"]
    agg["ci_low"] = agg["final_mean"] - agg["final_ci95"]
    agg["ci_high"] = agg["final_mean"] + agg["final_ci95"]

    # Order scenarios: preferred first, then any others alphabetically
    present = list(agg["scenario"])
    preferred_present = [s for s in PREFERRED_ORDER if s in present]
    others = sorted([s for s in present if s not in PREFERRED_ORDER])
    order = preferred_present + others
    agg["order"] = agg["scenario"].apply(lambda s: order.index(s))
    agg = agg.sort_values("order").drop(columns=["order"])

    # Write summary CSV
    agg.to_csv(SUMMARY_CSV, index=False)


    # Custom labels for display
    LABEL_MAP = {
        "baseline": "Baseline",
        "policy_on": "Policy ON",
        "cooldown3_sat05": "Cooldown + Sat 0.5",
        "strict_feasibility": "Strict Feasibility",
        "pessimistic_constraints": "Pessimistic Case",
    }

        # Apply friendly names
    agg["label"] = agg["scenario"].map(LABEL_MAP).fillna(agg["scenario"])


    # --- Plot colored bars with 95% CI ---
    scenarios = agg["scenario"].tolist()
    means = agg["final_mean"].values
    cis = agg["final_ci95"].values
    nruns = agg["n_runs"].values

    # Colors: use tab10 cycling
    cmap = matplotlib.colormaps.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(scenarios))]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(agg))
    bars = ax.bar(
        x, agg["final_mean"], yerr=agg["final_ci95"],
        capsize=6, color=colors, edgecolor="black", linewidth=0.8, alpha=0.95
    )
    ax.set_xticks(x, agg["label"], rotation=15, ha="right")
    ax.set_ylabel("Final adoption share (month 120)")
    ax.set_title("Final adoption by scenario — mean ± 95% CI")

    # --- Adjust y-limit and add "n=" labels above error bars ---
    pad = 0.02  # small vertical padding above error bars
    ax.set_ylim(0, (means + cis).max() + 3*pad)

    # Annotate n just above each top whisker
    for xi, m, ci, n in zip(x, means, cis, nruns):
        ax.text(
            xi, m + ci + pad, f"n={n}",
            ha="center", va="bottom", fontsize=9, clip_on=False
        )

    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(BARS_PNG, dpi=200)
    plt.close(fig)

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {BARS_PNG}")

if __name__ == "__main__":
    main()
