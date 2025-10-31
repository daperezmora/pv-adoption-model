# model/core.py — PV adoption ABM (Python 3.11)
# Compatible with: numpy, pandas, matplotlib, networkx
# New features: weighted peers, annual state updates, peer learning / SoC drift,
# intermediates logging, optional adopt_state categories.

from __future__ import annotations
import numpy as np
import networkx as nx
from dataclasses import dataclass

# =========================
# Parameters
# =========================
class Params:
    # --- core simulation ---
    seed: int = 42
    n_agents: int = 200
    T: int = 120                  # months
    k: int = 4                    # WS neighbors
    beta: float = 0.1             # WS rewiring
    # decision weights (for utility U = wS*ΓS + wF*ΓF + wK*ΓK)
    wS: float = 0.33
    wF: float = 0.33
    wK: float = 0.34
    alpha0: float = -3.5
    alpha1: float = 3.0
    review_cooldown_months: int = 3
    p_innovators: float = 0.005

    # --- feasibility thresholds for adoption ---
    I_min: float = 0.30            # infrastructure
    EF_min: float = 0.25           # effective finance
    sat_strength: float = 0.5   # 0.0 = none; 0.3–0.7 = mild plateau; >1 = strong cap

    # --- calendars (per-year) ---
    Y: int = 10                   # number of years for calendars
    p_FI: float = 0.4             # prob incentives present by year
    p_GUp: float = 0.4            # prob grid upgrades present by year
    p_Peer: float = 0.5           # prob peer program present by year
    V_FI_low_high: tuple[float, float] = (1.0, 1.5)   # intensity ranges
    V_GUp_low_high: tuple[float, float] = (1.0, 1.5)
    V_Peer_low_high: tuple[float, float] = (0.0, 1.0)

    # --- NEW: feature flags (all False by default to preserve baseline) ---
    netlogo_mode: bool = False            # placeholder (kept off; no fuzzy logic)
    state_update_mode: bool = False       # annual persistent state changes (E↑, O↓)
    peer_learning: bool = False           # monthly K awareness nudges
    soc_drift: bool = False               # monthly SoC drift with peer exposure
    soc_drift_prob: float = 0.5
    soc_drift_scale: float = 0.05         # small nudge in [0,1] space
    weighted_peers: bool = False          # use per-edge weights for peer share
    log_intermediates: bool = False       # write baseline_intermediates.csv
    use_adopt_states: bool = False        # track mg/prosumer categories

    # thresholds for adopt_state categories (0..1 scale)
    ai_thr: float = 0.5
    dc_thr: float = 0.5
    mg_thr: float = 0.5

    # NL-ish scale helpers (unused unless you want them later)
    nl_min: float = 0.1
    nl_max: float = 4.0
    nl_low_thr: float = 1.9
    nl_high_thr: float = 2.7
    nl_and: str = "prod"
    nl_defuzz: str = "centroid"


# =========================
# Agent
# =========================
@dataclass
class Agent:
    # Attributes on [0,1]
    P: float      # price sensitivity / tariff salience
    Inf: float    # inflation sensitivity
    O: float      # outage/reliability concern
    GUp: float    # responsiveness to grid upgrades
    I: float      # available infrastructure (local readiness)
    E: float      # debt/finance capacity
    FI: float     # responsiveness to financial incentives
    K: float      # prior knowledge
    SoC: float    # sense of community
    Peer: float   # responsiveness to peer program
    adopted: bool = False
    adopt_state: int | None = None  # 0: none, 1: mg, 2: prosumer (if enabled)
    next_review_t: int = 0   # first review allowed at t=0; will be bumped by cooldown thereafter



# =========================
# Calendars (per-year presence & intensity)
# =========================
class YearCalendars:
    def __init__(self, p: Params):
        rng = np.random.default_rng(p.seed + 7)

        # presence arrays (Y,)
        self.A_FI  = (rng.random(p.Y) < p.p_FI).astype(np.int8)
        self.A_GUp = (rng.random(p.Y) < p.p_GUp).astype(np.int8)
        self.A_Peer = (rng.random(p.Y) < p.p_Peer).astype(np.int8)

        # intensities (Y,) within configured ranges
        self.V_FI  = rng.uniform(*p.V_FI_low_high, size=p.Y)
        self.V_GUp = rng.uniform(*p.V_GUp_low_high, size=p.Y)
        self.V_Peer = rng.uniform(*p.V_Peer_low_high, size=p.Y)


# =========================
# Helpers — peer mechanics (NEW)
# =========================
def build_agents(p: Params):
    """Initialize heterogeneous agents (10 attributes in [0,1])."""
    rng = np.random.default_rng(p.seed)
    X = rng.beta(2, 2, size=(p.n_agents, 10))  # P,Inf,O,GUp,I,E,FI,K,SoC,Peer
    return [Agent(*row) for row in X]


def build_network(p: Params):
    G = nx.watts_strogatz_graph(n=p.n_agents, k=p.k, p=p.beta, seed=p.seed)
    if p.weighted_peers:
        rng = np.random.default_rng(p.seed)
        for u, v in G.edges():
            G[u][v]['w'] = float(np.round(rng.uniform(0.0, 1.0), 3))
    return G


def compute_peer_share(agents: list[Agent], G: nx.Graph, p: Params):
    share = np.zeros(p.n_agents, dtype=np.float32)
    for i in range(p.n_agents):
        nbrs = list(G.neighbors(i))
        if not nbrs:
            share[i] = 0.0
        elif p.weighted_peers:
            ws = 0.0; tot = 0.0
            for j in nbrs:
                w = G[i][j].get('w', 1.0)
                ws += w * (1.0 if agents[j].adopted else 0.0)
                tot += w
            share[i] = (ws / tot) if tot > 0 else 0.0
        else:
            share[i] = np.mean([agents[j].adopted for j in nbrs])
    return share


def monthly_peer_updates(agents: list[Agent], G: nx.Graph, peer_share: np.ndarray, p: Params, rng):
    # Optional legacy-like diffusion effects; off by default
    if not (p.peer_learning or p.soc_drift):
        return
    for i, ag in enumerate(agents):
        if p.peer_learning and peer_share[i] > 0 and ag.K < 0.5:
            ag.K = float(min(1.0, ag.K * (1.0 + 0.05)))
        if p.soc_drift and peer_share[i] > 0 and rng.random() < p.soc_drift_prob:
            delta = p.soc_drift_scale * (0.7 * peer_share[i] + 0.3 * rng.random())
            ag.SoC = float(np.clip(ag.SoC + delta, 0.0, 1.0))


def apply_annual_state_updates(agents: list[Agent], cal: YearCalendars, t: int, p: Params, rng):
    # Apply on the first month of each year if enabled
    if not p.state_update_mode:
        return
    year_idx = t // 12
    # Incentives → bump debt capacity E
    if cal.A_FI[year_idx] == 1:
        u = rng.uniform(0.10, 0.50)
        for ag in agents:
            ag.E = float(min(1.0, ag.E * (1.0 + u)))
    # Grid upgrades → reduce outages O
    if cal.A_GUp[year_idx] == 1:
        u = rng.uniform(0.10, 0.50)
        for ag in agents:
            ag.O = float(max(0.0, ag.O * (1.0 - u)))


# =========================
# Decision blocks (linear, interpretable)
# =========================
def supply_block(ag: Agent, t: int, cal: YearCalendars, i: int, p: Params, INF_t: np.ndarray):
    # ΓS ∈ [0,1] combining price/inflation and reliability/upgrade:
    # (P * Inf * INF_t) + (O * (GUp * GUp_t))
    year = t // 12
    INF = float(INF_t[t])  # monthly inflation factor (>=0)
    GUp_t = float(cal.V_GUp[year] if cal.A_GUp[year] == 1 else 0.0)

    part_price = ag.P * ag.Inf * INF
    part_reliab = ag.O * (ag.GUp * GUp_t)

    ΓS = (part_price + part_reliab) / (1.0 + 1.0)  # normalize ~[0,1]
    return float(np.clip(ΓS, 0.0, 1.0))


def finance_block(ag: Agent, t: int, cal: YearCalendars, i: int, p: Params):
    year = t // 12
    FI_t = float(cal.V_FI[year] if cal.A_FI[year] == 1 else 0.0)

    # incentives act as a multiplier on available debt capacity (baseline = 1.0)
    debt_mult = 1.0 + ag.FI * FI_t          # ∈ [1, 1 + FI_max]
    eff_debt  = np.clip(ag.E * debt_mult, 0.0, 1.0)

    part_infra = ag.I
    part_debt  = eff_debt                    # use boosted debt term in ΓF

    ΓF = (part_infra + part_debt) / 2.0
    eff_fin = eff_debt                       # gate on effective debt, not on FI presence
    return float(ΓF), float(eff_fin)



def community_block(ag: Agent, peer_share_i: float, t: int, cal: YearCalendars, i: int, p: Params):
    # ΓK ∈ [0,1] combining knowledge via peers and community sense via Peer program
    year = t // 12
    Peer_t = float(cal.V_Peer[year] if cal.A_Peer[year] == 1 else 0.0)

    part_knowledge = ag.K * float(peer_share_i)
    part_soc = ag.SoC * (ag.Peer * Peer_t)

    ΓK = (part_knowledge + part_soc) / 2.0
    return float(np.clip(ΓK, 0.0, 1.0))


def adopt_prob(U: float, p: Params):
    # Logistic adoption probability
    return float(1.0 / (1.0 + np.exp(-(p.alpha0 + p.alpha1 * U))))



# =========================
# One monthly step
# =========================
def step(agents: list[Agent], G: nx.Graph, calendars: YearCalendars, p: Params,
         t: int, INF_t: np.ndarray, rng: np.random.Generator):
    """Monthly re-evaluation for all non-adopters."""
    # compute peer adoption shares
    peer_share = compute_peer_share(agents, G, p)

    # optional peer learning / SoC drift (if enabled)
    monthly_peer_updates(agents, G, peer_share, p, rng)

    # yearly state updates (optional, persistent)
    if (t % 12) == 0:
        apply_annual_state_updates(agents, calendars, t, p, rng)

    # decisions
    for i, ag in enumerate(agents):
        if ag.adopted or t < ag.next_review_t:
            continue
        # compute blocks
        ΓS = supply_block(ag, t, calendars, i, p, INF_t)
        ΓF, eff_fin = finance_block(ag, t, calendars, i, p)
        ΓK = community_block(ag, peer_share[i], t, calendars, i, p)

        # Optional feasibility gates (keep permissive defaults)
        if ag.I < p.I_min:
            ag.next_review_t = t + p.review_cooldown_months
            continue
        if eff_fin < p.EF_min:
            ag.next_review_t = t + p.review_cooldown_months
            continue

        # base utility
        U = p.wS * ΓS + p.wF * ΓF + p.wK * ΓK


    # --- Natural plateau (saturation): subtract s * A(t) from utility ---
        A = float(np.mean([a.adopted for a in agents]))   # current adoption share
        U_eff = U - p.sat_strength * A

        # adoption draw with saturated utility
        if rng.random() < adopt_prob(U_eff, p):
            ag.adopted = True
            if getattr(p, "use_adopt_states", False):
                ag.adopt_state = 2 if (ag.I >= p.ai_thr and ag.E >= p.dc_thr and ag.SoC >= p.mg_thr) else 1
            # adopters are skipped in future loops; no need to set next_review_t
        else:
            # did not adopt this month -> next evaluation after cooldown
            ag.next_review_t = t + p.review_cooldown_months


# =========================
# Inflation path & calendars
# =========================
def make_inflation_path(p: Params):
    # simple nonnegative monthly inflation factor path
    rng = np.random.default_rng(p.seed + 99)
    base = rng.uniform(0.0, 0.02, size=p.T)  # 0–2% monthly
    return base.astype(np.float32)


# =========================
# Simulation
# =========================
def run(p: Params, track_individuals: bool = True, return_factors: bool = True):
    G = build_network(p)
    agents = build_agents(p)
    calendars = YearCalendars(p)
    INF_t = make_inflation_path(p)
    rng = np.random.default_rng(p.seed)

    history = []
    panel = [] if track_individuals else None
    inter = [] if p.log_intermediates else None

    # --- seed innovators at t=0 (Bass-style 'p' term) ---
    if p.p_innovators > 0:
        n = len(agents)
        k = max(1, int(round(p.p_innovators * n)))
        idx = rng.choice(np.arange(n), size=k, replace=False)
        for i in idx:
            agents[i].adopted = True

    # --- main monthly loop ---
    for t in range(p.T):
        step(agents, G, calendars, p, t, INF_t, rng)
        history.append(np.mean([ag.adopted for ag in agents]))

        if track_individuals:
            for i, ag in enumerate(agents):
                panel.append((t, i, int(ag.adopted)))

        if inter is not None:
            peer_share = compute_peer_share(agents, G, p)
            for i, ag in enumerate(agents):
                ΓS = supply_block(ag, t, calendars, i, p, INF_t)
                ΓF, eff_fin = finance_block(ag, t, calendars, i, p)
                ΓK = community_block(ag, peer_share[i], t, calendars, i, p)
                inter.append((
                    t, i, float(ΓS), float(ΓF), float(ΓK),
                    float(peer_share[i]), float(INF_t[t]),
                    float(ag.I), float(ag.E), float(ag.SoC), float(ag.K)
                ))

    traj = np.array(history)

    # --- assemble outputs ---
    import pandas as pd
    df_panel = pd.DataFrame(panel, columns=["month", "household_id", "adopted"]) if track_individuals else None
    if inter is not None:
        df_inter = pd.DataFrame(inter, columns=[
            "month", "household_id", "Gamma_S", "Gamma_F", "Gamma_K",
            "peer_share", "INF_t", "I", "E", "SoC", "K"
        ])
        if return_factors:
            return traj, df_panel, calendars, INF_t, df_inter
        return traj, df_panel, df_inter

    if return_factors:
        return traj, df_panel, calendars, INF_t
    return traj, df_panel
