# validate_sobol.py
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- SALib ----
from SALib.sample import saltelli
from SALib.analyze import sobol

# ---- Your model ----
from model.core1 import Params, run

OUTDIR = Path("data/outputs")
OUTDIR.mkdir(parents=True, exist_ok=True)

# --- Choose inputs (continuous ranges work best) ---
# Keep ranges tight around your baseline so results are meaningful.
problem = {
    "num_vars": 6,
    "names": [
        "alpha0",           # intercept in adoption logit
        "alpha1",           # slope in adoption logit
        "I_min",            # infra feasibility threshold
        "EF_min",           # effective finance feasibility threshold
        "sat_strength",     # saturation drag
        "p_innovators",     # fraction of innovators (exogenous adopters)
    ],
    "bounds": [
        (-3.6, -3.0),       # alpha0
        (2.6, 3.4),         # alpha1
        (0.25, 0.40),       # I_min
        (0.15, 0.35),       # EF_min
        (0.3, 0.8),         # sat_strength
        (0.002, 0.015),     # p_innovators
    ],
}

# How many samples? (N * (2D + 2) model runs)
N_BASE = 512  # 256 for a quick draft; 512–1024 for paper-quality
N_SEEDS_PER_SAMPLE = 2  # average across a couple seeds for stability

def evaluate_sample(theta: np.ndarray) -> float:
    """Run the ABM for a single parameter vector and return final adoption share."""
    # Unpack parameters
    alpha0, alpha1, I_min, EF_min, sat_strength, p_innovators = theta
    # Average over a couple of seeds for robustness
    finals = []
    for j in range(N_SEEDS_PER_SAMPLE):
        p = Params()
        p.alpha0 = float(alpha0)
        p.alpha1 = float(alpha1)
        p.I_min = float(I_min)
        p.EF_min = float(EF_min)
        p.sat_strength = float(sat_strength)
        p.p_innovators = float(p_innovators)

        # Keep everything else as in your baseline; just vary the seed
        p.seed = 42 + j

        traj, _ = run(p, track_individuals=True, return_factors=False)
        finals.append(float(traj[-1]))
    return float(np.mean(finals))

def main():
    # 1) Generate Saltelli samples
    X = saltelli.sample(problem, N_BASE, calc_second_order=False)  # second-order often not needed
    print(f"Running {len(X)} model evaluations...")

    # 2) Run model for each sample
    Y = np.array([evaluate_sample(x) for x in X], dtype=float)

    # 3) Analyze with Sobol
    Si = sobol.analyze(problem, Y, calc_second_order=False, print_to_console=False)

    # 4) Save CSV
    df = pd.DataFrame({
        "param": problem["names"],
        "S1": Si["S1"],
        "S1_conf": Si["S1_conf"],
        "ST": Si["ST"],
        "ST_conf": Si["ST_conf"],
    })
    csv_path = OUTDIR / "VALID_Sobol.csv"
    df.to_csv(csv_path, index=False)

    # 5) Plot: total-order (bars) + first-order (markers)
    order = np.argsort(df["ST"].values)[::-1]
    params_sorted = df["param"].values[order]
    ST = df["ST"].values[order]
    STc = df["ST_conf"].values[order]
    S1 = df["S1"].values[order]
    S1c = df["S1_conf"].values[order]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(params_sorted))

    bars = ax.bar(x, ST, yerr=STc, capsize=5, alpha=0.9,
                  color=plt.cm.Set2(range(len(x))), edgecolor="black", linewidth=0.7,
                  label="Total-order (ST)")
    ax.errorbar(x, S1, yerr=S1c, fmt="o", ms=6, lw=1.2, color="black",
                label="First-order (S1)")

    ax.set_xticks(x, params_sorted, rotation=20, ha="right")
    ax.set_ylabel("Sobol sensitivity index")
    ax.set_ylim(0, max(0.02 + np.nanmax(ST + STc), 0.5))
    ax.set_title("Global sensitivity — final adoption (month 120)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    png_path = OUTDIR / "VALID_Sobol.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    print(f"Wrote {csv_path}")
    print(f"Wrote {png_path}")

if __name__ == "__main__":
    main()
