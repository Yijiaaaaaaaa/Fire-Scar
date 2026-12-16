"""Simplified fire-regime + fire-scar recording simulator.

Based on the cellular model of Roos, Williamson & Bowman (2019, Fire 2:42; code at
doi:10.5281/zenodo.3233290).  In that model each grid cell holds one tree and, in a fire year,
each cell burns INDEPENDENTLY with probability FIRE_PROB (the grid is not used for spread), and a
burnt tree that is already a "recorder" forms a scar with probability
0.75 * logistic(time since fire; 20.7, 9.5).  We keep that structure but, instead of simulating
tree birth, death and cat-face initiation, we CONDITION ON THE OBSERVED RECORDING WINDOWS of the
sampled trees (the at-risk matrix R).

For each year t in the analysis window:
    F_t ~ Bernoulli(q)                           a fire occurs somewhere in the study area
    A_t = a                       (extent="fixed", as published)
        ~ Beta(a*k, (1-a)*k)      (extent="beta": fire sizes vary; k = concentration)
    exposure: unit="tree"  each tree burns independently with prob A_t   (published model)
              unit="plot"  each PLOT burns with prob A_t, all its trees together
    scar_{t,i} ~ Bernoulli(s * h(TSF_{t,i}))  if tree i burns AND is at risk (R[t, i])
        h = 1                                    (tsf_effect=False)
        h = logistic((TSF - 20.7) / 9.5)         (tsf_effect=True, published curve)

Time since fire (TSF)
    TSF is the time since the tree last BURNED IN THE SIMULATION, not since its last observed scar.
    Every simulated burn resets it, including burns that left no scar (probability 1 - s*h) and
    burns in years when the tree was not recording.  It is therefore a latent quantity: the data
    show scars, and a scar implies a burn, but a year without a scar does not imply no burn.
    All trees start with TSF = 30 years at the beginning of a `burn_in`-year spin-up (default 50)
    before the analysis window; the start value matters little after the spin-up.

Parameters
    q  annual probability of a fire year
    a  mean fraction of trees (or plots) burned in a fire year
    s  probability that an exposed recording tree forms a scar (the maximum, if tsf_effect)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load(first=1650, last=1880):
    """Observed matrices for the analysis window.

    Returns a dict with
        years       the years of the window
        trees       tree table (rows match the columns of R and S)
        R           at-risk matrix, years x trees, bool
        S           scar matrix, years x trees, bool (scars in at-risk years only)
        plot        plot index (0 .. n_plots-1) of each tree
        plot_codes  plot names, in index order
        plot_xy     plot locations, n_plots x 2, km east and north of the south-west corner of the plots' bounding box
                    (mean location of the plot's sampled trees)
        plot_elev   plot elevation (m)
    """
    trees = pd.read_csv(DATA / "bom_trees.csv")
    ty = pd.read_csv(DATA / "bom_tree_years.csv")
    ty = ty[(ty.year >= first) & (ty.year <= last)]
    years = np.arange(first, last + 1)
    R = (ty.pivot_table(index="year", columns="id", values="at_risk", aggfunc="any")
           .reindex(index=years, columns=trees.id).fillna(False).to_numpy(bool))
    S = (ty.assign(s=ty.scar & ty.at_risk)
           .pivot_table(index="year", columns="id", values="s", aggfunc="any")
           .reindex(index=years, columns=trees.id).fillna(False).to_numpy(bool))
    keep = R.any(0)                                    # trees recording at some point in window
    trees = trees[keep].reset_index(drop=True)
    plot_codes, plot_idx = np.unique(trees["plot"], return_inverse=True)
    P = trees.groupby(plot_idx).agg(x=("x", "mean"), y=("y", "mean"), elev=("elevation", "first"))
    xy = P[["x", "y"]].to_numpy() / 1000
    return dict(years=years, trees=trees, R=R[:, keep], S=S[:, keep], plot=plot_idx,
                plot_codes=plot_codes, plot_xy=xy - xy.min(0), plot_elev=P["elev"].to_numpy())


def h_tsf(tsf):
    """Published scar-formation curve (without the 0.75 maximum)."""
    return 1.0 / (1.0 + np.exp(-(tsf - 20.7) / 9.5))


def simulate(R, rng, q=0.3, a=0.1, s=0.75, extent="fixed", k=2.0, unit="tree", plot=None,
             tsf_effect=False, burn_in=50, return_truth=False):
    """Simulate a scar matrix with the same shape and at-risk pattern as R."""
    nY, nT = R.shape
    if unit == "plot":
        if plot is None:
            raise ValueError("unit='plot' needs the plot index of each tree")
        nU = plot.max() + 1
    else:
        nU, plot = nT, np.arange(nT)
    tsf = np.full(nT, 30.0)
    S = np.zeros((nY, nT), bool)
    fire = np.zeros(nY, bool)
    A = np.zeros(nY)
    for t in range(-burn_in, nY):
        tsf += 1
        if rng.uniform() >= q:
            continue
        At = a if extent == "fixed" else rng.beta(a * k, (1 - a) * k)
        burned = (rng.uniform(size=nU) < At)[plot]
        if t >= 0:
            fire[t], A[t] = True, At
            p = s * (h_tsf(tsf) if tsf_effect else 1.0)
            S[t] = burned & R[t] & (rng.uniform(size=nT) < p)
        tsf[burned] = 0
    return (S, dict(fire=fire, A=A)) if return_truth else S
