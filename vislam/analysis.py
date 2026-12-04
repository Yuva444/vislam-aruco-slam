"""Estimator diagnostics beyond plain error: filter consistency (NEES) and heading (yaw) observability."""
import numpy as np
from scipy.stats import chi2


def yaw_of(R):
    """Heading of the body x-axis in the world frame [rad] for (N,3,3) rotations."""
    R = np.asarray(R, float)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def heading_error_deg(tr, ds):
    """Signed heading error over time [deg] (NaN where the method has no estimate).  None without rotation ground truth."""
    if ds.gt_R is None or ds.meta.get("gt_has_rotation") is False:
        return None
    d = yaw_of(tr.R) - yaw_of(ds.gt_R)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return np.where(tr.ok, np.degrees(d), np.nan)


def nees(tr, ds):
    """Normalised estimation error squared of the position, e^T P^-1 e, per frame (3 dof).

    A consistent filter has mean NEES ~ 3 and ~95 % of samples inside the chi^2(3) 95 % band.  Larger values mean the
    filter is over-confident (its covariance is too small for the error it actually makes)."""
    if tr.pos_cov is None or ds.gt_p is None:
        return None
    out = np.full(len(tr.p), np.nan)
    e = tr.p - ds.gt_p
    ok = tr.ok & np.isfinite(e).all(1) & np.isfinite(tr.pos_cov).all((1, 2))
    if ok.any():
        out[ok] = np.einsum("ni,nij,nj->n", e[ok], np.linalg.inv(tr.pos_cov[ok]), e[ok])
    return out


def consistency(tr, ds, conf=0.95):
    """Summary of the NEES test: mean NEES, share of samples inside the chi^2 band and a verdict."""
    q = nees(tr, ds)
    if q is None or not np.isfinite(q).any():
        return None
    q = q[np.isfinite(q)]
    lo, hi = chi2.ppf((1 - conf) / 2, 3), chi2.ppf(1 - (1 - conf) / 2, 3)
    inside = float(np.mean((q >= lo) & (q <= hi)))
    mean = float(np.mean(q))
    verdict = ("consistent" if 1.5 <= mean <= 6 else
               f"over-confident (errors ≈ {np.sqrt(mean / 3):.1f}× larger than the filter believes)" if mean > 6 else
               "under-confident (the filter is more pessimistic than needed)")
    return {"mean_nees": mean, "inside_band": inside, "band": (float(lo), float(hi)), "verdict": verdict}


def cov_ellipse(C2, n_sigma=3.0, n=40):
    """Points (n,2) of the n-sigma ellipse of a 2x2 covariance, centred at the origin."""
    w, V = np.linalg.eigh(np.asarray(C2, float))
    w = np.sqrt(np.maximum(w, 0)) * n_sigma
    a = np.linspace(0, 2 * np.pi, n)
    return (V @ np.vstack([w[0] * np.cos(a), w[1] * np.sin(a)])).T
