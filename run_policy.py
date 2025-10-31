import numpy as np, pandas as pd
from pathlib import Path
from model.core import run, Params

outdir = Path("data/outputs"); outdir.mkdir(parents=True, exist_ok=True)
p = Params(T=60, seed=42)

# baseline
traj0 = run(n_agents=200, p=p, subsidy_effect=0.0, k=6, beta=0.1)
pd.DataFrame({"month": np.arange(len(traj0)), "adoption_share": traj0}).to_csv(outdir/"traj_baseline.csv", index=False)

# subsidy scenario
traj1 = run(n_agents=200, p=p, subsidy_effect=0.2, k=6, beta=0.1)
pd.DataFrame({"month": np.arange(len(traj1)), "adoption_share": traj1}).to_csv(outdir/"traj_subsidy.csv", index=False)

print("Saved baseline and subsidy trajectories to", outdir)
