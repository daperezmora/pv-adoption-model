# run_scenarios.py — batch runner with short folder names and --force overwrite
import sys, json, itertools, time, platform, shutil, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- import your model ----------
from model.core1 import Params, run


# ---------- helpers ----------
def cartesian_product(grid: dict):
    keys = list(grid.keys())
    vals = [v if isinstance(v, list) else [v] for v in grid.values()]
    for combo in itertools.product(*vals):
        yield dict(zip(keys, combo))


def load_config(path: str):
    """Load JSON or dict-keyed scenarios.json safely."""
    data = json.load(open(path, "r"))
    if isinstance(data, list):
        return data
    if "scenarios" in data:
        return data["scenarios"]
    # dict keyed by scenario name
    return [{"name": k, **v} for k, v in data.items() if isinstance(v, dict)]


def _abbr_from_name(name: str) -> str:
    letters = "".join([c for c in name if c.isalpha()])
    caps = "".join([c for c in letters if c.isupper()])
    if caps:
        return caps[:6]
    return (letters[:6] or "SCN").upper()


def _paramstamp(ps: dict) -> str:
    parts = []
    if "review_cooldown_months" in ps:
        parts.append(f"rc{int(ps['review_cooldown_months'])}")
    if "sat_strength" in ps:
        try:
            parts.append(f"sat{int(round(float(ps['sat_strength']) * 100))}")
        except Exception:
            parts.append(f"sat{ps['sat_strength']}")
    if "I_min" in ps:
        parts.append(f"I{int(round(float(ps['I_min']) * 100))}")
    if "EF_min" in ps:
        parts.append(f"EF{int(round(float(ps['EF_min']) * 100))}")
    return "_".join(parts)[:32]


def scenario_id(name, code, params, seed, rep=None):
    code = (code or _abbr_from_name(name)).upper()
    stamp = _paramstamp(params) if params else ""
    base = code + (f"_{stamp}" if stamp else "") + f"_s{seed}"
    if rep is not None:
        base += f"_r{rep}"
    return base[:64]


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def t50(series: pd.Series, threshold=0.5):
    arr = series.values
    idx = np.where(arr >= threshold)[0]
    return int(idx[0]) if len(idx) else None


def write_outputs(outdir: Path, traj, panel, calendars, INF_t, meta):
    ensure_dir(outdir)
    pd.DataFrame({"month": np.arange(len(traj)), "adoption_share": traj}) \
        .to_csv(outdir / "baseline_trajectory.csv", index=False)
    panel.to_csv(outdir / "baseline_panel.csv", index=False)
    months = np.arange(len(traj))
    years = months // 12
    fac = pd.DataFrame({
        "month": months,
        "A_FI": calendars.A_FI[years],
        "V_FI": calendars.V_FI[years],
        "A_GUp": calendars.A_GUp[years],
        "V_GUp": calendars.V_GUp[years],
        "A_Peer": calendars.A_Peer[years],
        "V_Peer": calendars.V_Peer[years],
        "INF_t": INF_t,
    })
    fac.to_csv(outdir / "external_factors.csv", index=False)
    meta.update({
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    json.dump(meta, open(outdir / "experiment_meta.json", "w"), indent=2)


def plot_overlay(index_df: pd.DataFrame, outpath: Path):
    plt.figure(figsize=(8, 5))
    for _, row in index_df.iterrows():
        traj = pd.read_csv(Path(row["outdir"]) / "baseline_trajectory.csv")
        plt.plot(traj["month"], traj["adoption_share"],
                 label=row["run_id"], lw=2)
    plt.xlabel("Month")
    plt.ylabel("Adoption share")
    plt.title("Scenario comparison")
    plt.legend(fontsize=7, ncol=1, frameon=False)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="data/scenarios.json")
    ap.add_argument("--outroot", type=str, default="data/outputs")
    ap.add_argument("--only", type=str, nargs="*", default=None,
                    help="Run only these scenarios (match 'name').")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing folders.")
    args = ap.parse_args()

    scenarios = load_config(args.config)
    if args.only:
        scenarios = [s for s in scenarios if s.get("name") in args.only]

    if not scenarios:
        print("No scenarios found. Check your JSON or --only names.")
        sys.exit(0)

    print("Scenarios to run:")
    for s in scenarios:
        print("  -", s.get("name"), "(code:", s.get("code", _abbr_from_name(s.get('name', ''))), ")")

    outroot = Path(args.outroot)
    ensure_dir(outroot)
    index_rows = []

    for sc in scenarios:
        name = sc["name"]
        code = sc.get("code")
        base_seed = int(sc.get("base_seed", 42))
        reps = int(sc.get("replicates", 1))
        single_params = sc.get("params", {})
        grid = sc.get("grid")
        param_sets = [single_params] if grid is None else list(cartesian_product(grid))

        for ps in param_sets:
            for r in range(reps):
                seed = base_seed + r
                p = Params()
                for k, v in ps.items():
                    setattr(p, k, v)
                p.seed = seed

                res = run(p, track_individuals=True, return_factors=True)
                if len(res) == 5:
                    traj, panel, calendars, INF_t, _ = res
                else:
                    traj, panel, calendars, INF_t = res

                run_name = scenario_id(name, code, ps, seed, r if reps > 1 else None)
                outdir = outroot / run_name
                if args.force and outdir.exists():
                    shutil.rmtree(outdir)

                write_outputs(outdir, traj, panel, calendars, INF_t, {
                    "scenario": name,
                    "code": code,
                    "params": ps,
                    "seed": seed,
                    "replicate": r if reps > 1 else 0,
                })

                index_rows.append({
                    "scenario": name,
                    "code": code or _abbr_from_name(name),
                    "run_id": run_name,
                    "outdir": str(outdir),
                    "seed": seed,
                    "replicate": r if reps > 1 else 0,
                    "final_share": float(traj[-1]),
                    "t50": t50(pd.Series(traj)),
                })

    index_df = pd.DataFrame(index_rows)
    index_path = outroot / "scenarios_index.csv"
    index_df.to_csv(index_path, index=False)
    print(f"Wrote index: {index_path}")

    try:
        if not index_df.empty:
            plot_overlay(index_df.head(12), outroot / "scenarios_overlay.png")
            print(f"Overlay plot: {outroot/'scenarios_overlay.png'}")
    except Exception as e:
        print("Overlay plot failed:", e)


if __name__ == "__main__":
    main()
