"""Patient-level POETIC contrasts for Tables S24 and S27."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm


def _treated_ratio(x, y, draws, rng):
    """Intercept divided by the raw treated mean, at a fixed pooled reference."""
    raw = y.mean()
    point = np.clip(np.polyfit(x, y, 1)[1] / raw, -2, 2) if abs(raw) >= .02 else np.nan
    ratios = []
    # Mirror pandas.DataFrame.sample with one integer random_state per draw.
    # Batch the draws to bound memory when patient numbers increase.
    for start in range(0, draws, 256):
        seeds = rng.integers(10**9, size=min(draws - start, 256))
        idx = np.array([np.random.RandomState(int(s)).choice(len(x), len(x)) for s in seeds])
        xb, yb = x[idx], y[idx]
        mx, my = xb.mean(1), yb.mean(1)
        dx = xb - mx[:, None]
        den = (dx * dx).sum(1)
        ok = (abs(my) >= .02) & (den > 0)
        slope = (dx * (yb - my[:, None])).sum(1)[ok] / den[ok]
        ratios.extend(np.clip((my[ok] - mx[ok] * slope) / my[ok], -2, 2))
    bounds = np.percentile(ratios, [2.5, 97.5]) if len(ratios) > 20 else (np.nan, np.nan)
    return point, *bounds, len(ratios)


def fit_contrasts(pairs, arms, n_boot=1000, seed=42):
    """Return S27 and S24 summaries. Require one row per patient across both arms."""
    if "patient" in pairs and (pairs.patient.isna().any() or pairs.patient.duplicated().any()):
        raise ValueError("A unique arm-qualified identifier is required for each patient")
    if not pairs.treated.isin([True, False]).all() or n_boot < 0:
        raise ValueError("Use binary treatment and a nonnegative number of bootstrap draws")
    rng = np.random.default_rng(seed)
    treatment = pairs.treated.to_numpy(dtype=int)
    change = pairs.d_stroma.to_numpy(dtype=float)
    results, residuals = [], []
    for arm in arms:
        y = pairs["d_" + arm].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(change)
        t, v, y = treatment[valid], change[valid], y[valid]
        if len(y) < 20 or np.bincount(t, minlength=2).min() < 3:
            raise ValueError(f"{arm}: insufficient complete observations in both arms")
        x = v - v.mean()
        design = np.column_stack([np.ones(len(y)), t, x, t*x])
        if np.linalg.matrix_rank(design) != 4:
            raise ValueError(f"{arm}: treatment interaction is not estimable")
        q, r = np.linalg.qr(design)
        weights = np.linalg.solve(r, q.T)
        beta = weights @ y
        scale = 1 - (q**2).sum(axis=1)
        if (scale < 1e-12).any():
            raise ValueError(f"{arm}: HC3 is undefined for unit leverage")
        se = np.sqrt((weights**2) @ (((y - design @ beta) / scale)**2))
        if np.any(se[[1, 3]] <= 0):
            raise ValueError(f"{arm}: zero standard error")
        prob = 2 * norm.sf(abs(beta[[1, 3]] / se[[1, 3]]))
        lower, upper = beta[1] + np.array([-1, 1]) * norm.ppf(.975) * se[1]
        treated = t == 1
        ratio, lo, hi, count = _treated_ratio(x[treated], y[treated], n_boot, rng)
        results.append(dict(signature=arm, treatment_coef=beta[1], treatment_ci_low=lower,
                            treatment_ci_high=upper, treatment_p=prob[0], interaction_coef=beta[3],
                            interaction_p=prob[1], treated_ratio_ci_low=lo, treated_ratio_ci_high=hi,
                            n=len(y), treated_ratio=ratio, valid_resamples=count))
        # S24 uses a pooled regression with no treatment term.
        resid = y - np.polyval(np.polyfit(v, y, 1), v)
        gap = resid[treated].mean() - resid[~treated].mean()
        raw = y[treated].mean()
        fraction = np.clip(gap/raw, -2, 2) if abs(raw) >= .05 else np.nan
        residuals.append(dict(score=arm, delta_treated=raw, delta_control=y[~treated].mean(),
                              delta_adjusted=gap, fraction_retained=fraction))
    if not results:
        raise ValueError("No signature arms supplied")
    estimates = pd.DataFrame(results)
    estimates.insert(10, "treatment_q_bh", false_discovery_control(estimates.treatment_p))
    return estimates, pd.DataFrame(residuals)
