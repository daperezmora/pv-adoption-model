# run_baseline.py — Baseline experiment runner (with CLI + metadata)
import argparse
import os, sys, platform, json
import numpy as np
import pandas as pd

from core1 import Params, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--T', type=int, default=120)
    parser.add_argument('--n_agents', type=int, default=200)
    parser.add_argument('--state_update_mode', action='store_true')
    parser.add_argument('--peer_learning', action='store_true')
    parser.add_argument('--soc_drift', action='store_true')
    parser.add_argument('--weighted_peers', action='store_true')
    parser.add_argument('--log_intermediates', action='store_true')
    parser.add_argument('--use_adopt_states', action='store_true')
    parser.add_argument('--outdir', type=str, default='data/outputs')
    args = parser.parse_args()

    # Params
    p = Params()
    p.seed = args.seed
    p.T = args.T
    p.n_agents = args.n_agents
    p.state_update_mode = args.state_update_mode
    p.peer_learning = args.peer_learning
    p.soc_drift = args.soc_drift
    p.weighted_peers = args.weighted_peers
    p.log_intermediates = args.log_intermediates
    p.use_adopt_states = args.use_adopt_states

    os.makedirs(args.outdir, exist_ok=True)

    # Run
    res = run(p, track_individuals=True, return_factors=True)
    if len(res) == 5:
        traj, panel, calendars, INF_t, df_inter = res
    else:
        traj, panel, calendars, INF_t = res
        df_inter = None

    # Save outputs
    traj_df = pd.DataFrame({
        "month": np.arange(len(traj), dtype=int),
        "adoption_share": traj
    })
    traj_df.to_csv(os.path.join(args.outdir, "baseline_trajectory.csv"), index=False)
    panel.to_csv(os.path.join(args.outdir, "baseline_panel.csv"), index=False)

    # External factors timeline (expanded monthly for convenience)
    months = np.arange(p.T, dtype=int)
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
    fac.to_csv(os.path.join(args.outdir, "external_factors.csv"), index=False)

    if df_inter is not None:
        df_inter.to_csv(os.path.join(args.outdir, "baseline_intermediates.csv"), index=False)

    meta = {
        'seed': p.seed,
        'T': p.T,
        'n_agents': p.n_agents,
        'state_update_mode': p.state_update_mode,
        'peer_learning': p.peer_learning,
        'soc_drift': p.soc_drift,
        'weighted_peers': p.weighted_peers,
        'log_intermediates': p.log_intermediates,
        'use_adopt_states': p.use_adopt_states,
        'python': sys.version,
        'platform': platform.platform(),
    }
    with open(os.path.join(args.outdir, 'experiment_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Final adoption share @ T={p.T}: {traj_df['adoption_share'].iloc[-1]:.2f}")
    print(f"Outputs written to: {args.outdir}")
