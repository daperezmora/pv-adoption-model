# sweep_sensitivity.py — one-factor-at-a-time sensitivity with replicates
# Saves CSV + line plots + a tornado bar chart.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---- import your model engine ----
from model.core1 import Params, run

# ---------------- user knobs ----------------
OUTDIR = Path("data/outputs/sensitivity")
T       = 120                 # months
N       = 200                 # agents (if your Params has it; else ignored)
REPS    = 5                   # replicates per parameter value
BASE_SEED = 1000              # deterministic and reproducible

# Baseline to compare against (matches your current tuned baseline-ish)
BASELINE = dict(
    I_min=0.30,
    EF_min=0.25,
    alpha0=-3.0,
    alpha1=3.2,
    review_cooldown_months=3,
    sat_strength=0.5,
)

# Sweep grids (OFAT)
GRIDS = {
    "I_min":                     [0.20, 0.25, 0.30, 0.35, 0.40],
    "EF_min":                    [0.20, 0.25, 0.30, 0.35, 0.40],
    "alpha0":                    [-3.6, -3.2, -3.0, -2.8, -2.5],
    "alpha1":                    [2.2, 2.6, 3.0, 3.4, 3.8],
    "review_cooldown_months":    [1, 2, 3, 6, 12],
    "sat_strength":              [0.3, 0.4, 0.5, 0.6, 0.7],
}
# -------------------------------------------

def run_once(overrides: dict, seed: int):
    p = Params()
    # set baseline first
    for k, v in BASELINE.items():
        setattr(p, k, v)
    # override the single factor
    for k, v in overrides.items():
        setattr(p, k, v)
    # other common fields if needed:
    if hasattr(p, "T"): p.T = T
    if hasattr(p, "n_agents"): p.n_agents = N
    p.seed = seed

    # run model; expect traj as first return
    res = run(p, track_individuals=False, return_factors=False)
    traj = res[0] if isinstance(res, (list, tuple)) else res
    final_share = float(traj[-1])
    return final_share

def ofat(param: str, values: list):
    rows = []
    for v in values:
        finals = []
        for r in range(REPS):
            seed = BASE_SEED + r
            finals.append(run_once({param: v}, seed))
        rows.append({
            "parameter": param,
            "value": v,
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "n_reps": REPS
        })
    return pd.DataFrame(rows)

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Baseline reference (mean over REPS)
    base_finals = []
    for r in range(REPS):
        base_finals.append(run_once({}, BASE_SEED + 10_000 + r))
    base_mean = float(np.mean(base_finals))

    all_df = []
    for param, vals in GRIDS.items():
        df = ofat(param, vals)
        df["delta_vs_base"] = df["final_mean"] - base_mean
        df["baseline_mean"] = base_mean
        df.to_csv(OUTDIR / f"sens_{param}.csv", index=False)
        all_df.append(df)

        # line plot for this parameter
        plt.figure(figsize=(7,4.2))
        x = list(range(len(vals)))
        plt.plot(vals, df["final_mean"], lw=2)
        plt.fill_between(vals,
                         df["final_mean"] - df["final_std"],
                         df["final_mean"] + df["final_std"],
                         alpha=0.2)
        plt.axhline(base_mean, color="gray", lw=1, ls="--", label="Baseline mean")
        plt.xlabel(param)
        plt.ylabel("Final adoption share")
        plt.title(f"Sensitivity: {param} (OFAT, n={REPS} reps)")
        plt.legend(frameon=False, loc="best")
        plt.tight_layout()
        plt.savefig(OUTDIR / f"sens_{param}.png", dpi=300)
        plt.close()

    df_all = pd.concat(all_df, ignore_index=True)
    df_all.to_csv(OUTDIR / "sensitivity_all.csv", index=False)

    # Tornado: effect size at a representative 'high' vs 'low' around baseline
    tornado_rows = []
    for param, vals in GRIDS.items():
        # pick the lowest and highest points in the grid
        low = df_all[(df_all["parameter"]==param) & (df_all["value"]==vals[0])]["final_mean"].values[0]
        high = df_all[(df_all["parameter"]==param) & (df_all["value"]==vals[-1])]["final_mean"].values[0]
        effect = high - low
        tornado_rows.append({"parameter": param, "effect_high_minus_low": effect})

    tor = pd.DataFrame(tornado_rows).sort_values("effect_high_minus_low", ascending=True)

    # tornado bar chart
    plt.figure(figsize=(7,4.8))
    plt.barh(tor["parameter"], tor["effect_high_minus_low"], alpha=0.8)
    plt.axvline(0, color="k", lw=1)
    plt.xlabel("Δ Final adoption (high − low)")
    plt.title("Global effect size by parameter (OFAT range)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "tornado_ofat.png", dpi=300)
    plt.close()

    # Print quick summary
    print(f"Baseline mean final adoption over {REPS} reps: {base_mean:.3f}")
    print("\nTop drivers by OFAT range (high-low):")
    print(tor.sort_values("effect_high_minus_low", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
