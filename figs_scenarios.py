# figs_scenarios.py — Overlay and bar chart for main scenarios
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTROOT = Path("data/outputs")

SCEN_PREFIX = {
    "Baseline": "BL_",
    "Policy ON": "PO_",
    "Cooldown+Sat0.5": "CD3S05_",
    "Strict Feas.": "SF_",
    "Pessimistic": "PES_",
}

COLORS = {
    "Baseline": "black",
    "Policy ON": "tab:green",
    "Cooldown+Sat0.5": "tab:blue",
    "Strict Feas.": "tab:red",
    "Pessimistic": "tab:orange",
}

def find_first(prefix):
    cands = sorted([p for p in OUTROOT.iterdir() if p.is_dir() and p.name.startswith(prefix)])
    return cands[0] if cands else None

def load_traj(run_dir: Path):
    df = pd.read_csv(run_dir / "baseline_trajectory.csv")
    return df["month"].values, df["adoption_share"].values

def main():
    # --- overlay ---
    plt.figure(figsize=(6.8, 4.4))
    rows = []
    for label, pref in SCEN_PREFIX.items():
        d = find_first(pref)
        if not d:
            print(f"⚠️ Missing scenario folder for {label} (prefix {pref})")
            continue
        m, y = load_traj(d)
        plt.plot(m, y, lw=2, label=label, color=COLORS.get(label, None))
        rows.append({"scenario": label, "folder": d.name, "final_share": float(y[-1])})
    plt.xlabel("Month"); plt.ylabel("Adoption share")
    plt.title("PV Adoption — Main Scenarios")
    plt.legend(frameon=False, loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTROOT / "SCN_overlay.png", dpi=300); plt.close()

    # --- bars of final share ---
    if rows:
        df = pd.DataFrame(rows).set_index("scenario")
        df.to_csv(OUTROOT / "SCN_final_summary.csv")
        plt.figure(figsize=(6.0, 3.8))
        df["final_share"].reindex(SCEN_PREFIX.keys()).plot(kind="bar", color=[COLORS.get(k, "gray") for k in SCEN_PREFIX.keys()])
        plt.ylabel("Final adoption share (month 120)")
        plt.title("Final adoption by scenario")
        plt.xticks(rotation=0)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout(); plt.savefig(OUTROOT / "SCN_final_bars.png", dpi=300); plt.close()
        print("Saved:", OUTROOT / "SCN_overlay.png")
        print("Saved:", OUTROOT / "SCN_final_bars.png")
        print("Saved:", OUTROOT / "SCN_final_summary.csv")

if __name__ == "__main__":
    main()
