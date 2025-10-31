# figs_baseline.py — Baseline replicates mean±SD and summary table
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTROOT = Path("data/outputs")

def find_runs(prefix="BL_"):
    return sorted([p for p in OUTROOT.iterdir() if p.is_dir() and p.name.startswith(prefix)])

def load_traj(run_dir: Path):
    df = pd.read_csv(run_dir / "baseline_trajectory.csv")
    return df["month"].values, df["adoption_share"].values

def crossing(series, thr=0.1):
    arr = np.asarray(series)
    idx = np.where(arr >= thr)[0]
    return int(idx[0]) if len(idx) else None

def main():
    runs = find_runs("BL_")
    if not runs:
        print("No BL_ runs found in data/outputs."); return

    # Stack replicates
    all_traj = []
    for rd in runs:
        m, s = load_traj(rd)
        all_traj.append(s)
    arr = np.vstack(all_traj)  # reps x T
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)

    # Save summary CSV
    final_vals = [float(x[-1]) for x in all_traj]
    df_sum = pd.DataFrame({
        "run": [r.name for r in runs],
        "final_share": final_vals,
        "t10": [crossing(x, 0.10) for x in all_traj],
        "t25": [crossing(x, 0.25) for x in all_traj],
        "t50": [crossing(x, 0.50) for x in all_traj],
    })
    df_sum.loc["mean"] = ["—", np.mean(final_vals), np.mean(df_sum["t10"]), np.mean(df_sum["t25"]), np.mean(df_sum["t50"])]
    df_sum.to_csv(OUTROOT / "BL_summary.csv", index=True)

    # Plot mean ± SD
    plt.figure(figsize=(6.2, 4.0))
    months = np.arange(mean.size)
    plt.plot(months, mean, lw=2, label="Baseline (mean)")
    plt.fill_between(months, mean-std, mean+std, alpha=0.2, label="±1 SD")
    plt.xlabel("Month"); plt.ylabel("Adoption share")
    plt.title("Baseline adoption (replicates: mean ± SD)")
    plt.grid(True, alpha=0.3); plt.legend(frameon=False, loc="lower right")
    plt.tight_layout(); plt.savefig(OUTROOT / "BL_mean_sd.png", dpi=300); plt.close()
    print("Saved:", OUTROOT / "BL_mean_sd.png")
    print("Saved:", OUTROOT / "BL_summary.csv")

if __name__ == "__main__":
    main()
