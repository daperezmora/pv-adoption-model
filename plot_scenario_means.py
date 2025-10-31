from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import matplotlib

OUTROOT = Path("data/outputs")
INDEX = OUTROOT / "scenarios_index.csv"
OUTPNG = OUTROOT / "SCN_means_overlay.png"

def load_traj(outdir):
    p = Path(outdir) / "baseline_trajectory.csv"
    df = pd.read_csv(p)
    return df["adoption_share"].to_numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="Subset of scenario names to plot (default: all present).")
    args = ap.parse_args()

    idx = pd.read_csv(INDEX)
    if args.scenarios:
        idx = idx[idx["scenario"].isin(args.scenarios)]
    scenarios = sorted(idx["scenario"].unique())

    cmap = matplotlib.colormaps.get_cmap("tab10")
    plt.figure(figsize=(12,6))

    legend_labels = []
    for si, sc in enumerate(scenarios):
        outdirs = idx[idx["scenario"] == sc]["outdir"].tolist()
        trajs = []
        for od in outdirs:
            p = Path(od) / "baseline_trajectory.csv"
            if p.exists():
                trajs.append(load_traj(od))
        if not trajs: 
            continue
        A = np.vstack(trajs)
        m = A.mean(axis=0)
        t = np.arange(len(m))
        plt.plot(t, m, color=cmap(si % 10), linewidth=2.5)
        legend_labels.append(f"{sc} (n={A.shape[0]})")

    plt.title("PV Adoption — scenario means (replicate-averaged)")
    plt.xlabel("Month"); plt.ylabel("Adoption share")
    plt.legend(legend_labels, frameon=False, ncol=1)
    plt.grid(axis="y", alpha=0.25, linestyle="--")
    plt.tight_layout(); plt.savefig(OUTPNG, dpi=200); plt.close()
    print(f"Wrote {OUTPNG}")

if __name__ == "__main__":
    main()
