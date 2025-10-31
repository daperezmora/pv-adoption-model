# validate_bass_fit.py
# Compare simulated adoption with Bass diffusion model

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# ---- Bass function ----
def bass_model(t, p, q, m):
    """Bass diffusion model cumulative adoption."""
    exp_term = np.exp(-(p + q) * t)
    return m * (1 - exp_term) / (1 + (q / p) * exp_term)

# ---- Load baseline ----
OUTROOT = Path("data/outputs")
traj_path = list(OUTROOT.glob("BL_*/baseline_trajectory.csv"))[0]
df = pd.read_csv(traj_path)
t = df["month"].values
y = df["adoption_share"].values

# ---- Fit Bass model ----
# Initial guesses (p: innovation, q: imitation, m: max adoption)
p0 = [0.01, 0.4, 1.0]
params, _ = curve_fit(bass_model, t, y, p0=p0, bounds=([-0.05, -0.05, 0], [1, 1, 1]))
p, q, m = params
y_fit = bass_model(t, p, q, m)
r2 = r2_score(y, y_fit)

# ---- Plot ----
plt.figure(figsize=(7, 5))
plt.plot(t, y, label="Simulated (Baseline)", color="black", lw=2)
plt.plot(t, y_fit, label=f"Bass fit (p={p:.3f}, q={q:.3f}, R²={r2:.3f})",
         color="tab:red", ls="--", lw=2)
plt.xlabel("Month")
plt.ylabel("Cumulative adoption share")
plt.title("Model validation — Bass diffusion fit")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTROOT / "VALID_BassFit.png", dpi=300)
plt.show()

print(f"Fitted Bass parameters: p={p:.4f}, q={q:.4f}, m={m:.3f}, R²={r2:.3f}")
