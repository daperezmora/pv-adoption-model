# figs_external.py — External factors + INF_t timelines per scenario
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUTROOT = Path("data/outputs")
PREFS = ["BL_", "PO_", "CD3S05_", "SF_", "PES_"]

def find_first(prefix):
    cands = sorted([p for p in OUTROOT.iterdir() if p.is_dir() and p.name.startswith(prefix)])
    return cands[0] if cands else None

def plot_factors(folder: Path):
    fac = pd.read_csv(folder / "external_factors.csv")
    fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True)
    ax[0].plot(fac["month"], fac["A_FI"], lw=1.8, label="A_FI")
    ax[0].plot(fac["month"], fac["A_GUp"], lw=1.8, label="A_GUp")
    ax[0].plot(fac["month"], fac["A_Peer"], lw=1.8, label="A_Peer")
    ax[0].set_ylabel("Activation (yearly -> monthly)")
    ax[0].legend(frameon=False, ncol=3)
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(fac["month"], fac["V_FI"], lw=1.8, label="V_FI")
    ax[1].plot(fac["month"], fac["V_GUp"], lw=1.8, label="V_GUp")
    ax[1].plot(fac["month"], fac["V_Peer"], lw=1.8, label="V_Peer")
    ax[1].plot(fac["month"], fac["INF_t"], lw=1.8, label="INF_t")
    ax[1].set_xlabel("Month"); ax[1].set_ylabel("Values")
    ax[1].legend(frameon=False, ncol=4)
    ax[1].grid(True, alpha=0.3)

    fig.suptitle(f"External factors — {folder.name}", y=0.98)
    fig.tight_layout()
    fig.savefig(folder / "external_factors_plot.png", dpi=300)
    plt.close(fig)

def main():
    for pref in PREFS:
        d = find_first(pref)
        if d and (d / "external_factors.csv").exists():
            plot_factors(d)
            print("Saved:", d / "external_factors_plot.png")
        else:
            print(f"⚠️ Missing external factors for {pref}")

if __name__ == "__main__":
    main()
