"""Gaia DR4 extension for Lab 4 (DR4 public on 2 Dec 2026).

What changes from DR3: DR4 publishes the individual (per-CCD) astrometric measurements, so instead of
compressing each star into RUWE we fit the photocentre orbit to every measurement. Most of the machinery
is reused from lab4_utils: Kepler solver, Thiele-Innes orbit, "residual maker" for the 5 linear
astrometric parameters, priors, emcee, posterior summaries.

Pieces
    1. explode_epoch_astrometry / load_epoch_file : read ESA's epoch_astrometry format (one row per
       field-of-view transit, per-CCD values packed as arrays) into flat per-CCD arrays
    2. make_epoch_setup        : design matrix (5 or 6 linear parameters), weights, residual maker
    3. epoch_periodogram       : grid over (P, e, phase), Thiele-Innes constants solved linearly at each
                                 grid point -> best orbit, parallax and a starting point for the MCMC
    4. log_posterior_epoch / run_emcee_epoch : full orbit likelihood on the epoch data (+ optional RVs)
    5. DR4 archive helpers     : table discovery, positional cross-match of the paper's DR3 candidates,
                                 NSS / mass / black-hole table lookups, DataLink epoch downloads

Conventions follow gaiamock and ESA's gaiasupdate:
    time   = years from the DR4 reference epoch J2017.5 (TCB), from obs_time_tcb [ns since 2010.0 TCB]
             + obs_time_bary_corr [ns]
    angle  = scan_pos_angle [deg]; sin(angle) multiplies the RA* terms, cos(angle) the Dec terms
    orbit  = photocentre Thiele-Innes constants A, B, F, G (dark companion, a0 = a_tot q / (1+q))
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import lab4_utils as lu

DR4_SCHEMA = "gaiadr4"
DR4_REF_JYEAR = 2017.5
TCB_ZERO_JYEAR = 2010.0            # obs_time_tcb counts ns from 2010-01-01T00:00:00 TCB = J2010.0
NS_PER_YEAR = 365.25 * 86400e9
DR3_REF_JYEAR = 2016.0

BH3_LIT = dict(name="Gaia BH3", source_id=4318465066420528000, mstar=0.76, parallax=1.68,
               m_bh=32.70, P_days=4253.1)   # Gaia Collaboration (2024); verify values before quoting


# =============================================================== 1. reading epoch astrometry
_PER_CCD = ["centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "colour_factor_al",
            "obs_time_tcb", "used_by_agis_al", "ipd_error_al"]


def _as_array(v):
    """A per-CCD cell -> float array. Handles numpy/masked arrays, lists, and the string form
    '(1.0, NaN, ...)' / '(true, false, ...)' used in ESA's sample parquet files."""
    if isinstance(v, (str, bytes)):
        s = v.decode() if isinstance(v, bytes) else v
        s = s.strip().strip("()[]")
        if not s:
            return np.array([])
        toks = [t.strip().lower() for t in s.split(",")]
        return np.array([1.0 if t == "true" else 0.0 if t == "false" else float(t) for t in toks])
    if np.ma.isMaskedArray(v):
        return np.asarray(v.astype(float).filled(np.nan))
    return np.atleast_1d(np.asarray(v, dtype=float))


def load_epoch_file(path):
    """Read an epoch_astrometry file (parquet, csv, ecsv, fits or VOTable) -> list of row dicts."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    from astropy.table import Table
    fmt = "votable" if path.suffix.lower() in (".xml", ".vot", ".vo") else None
    t = Table.read(path, format=fmt) if fmt else Table.read(path)
    return [{c: r[c] for c in t.colnames} for r in t]


def explode_epoch_astrometry(rows, source_id=None):
    """Transit rows -> flat per-CCD arrays for one source.

    Returns dict(source_id, t_yr, psi, plx_f, colour_f, y, err, used, excess_noise, transit)
    where y = centroid_pos_al [mas], err = centroid_pos_error_al [mas], used = used_by_agis_al.
    """
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    if source_id is not None:
        rows = [r for r in rows if int(r["source_id"]) == int(source_id)]
    if not rows:
        raise ValueError(f"no epoch rows for source_id={source_id}")
    out = {k: [] for k in ["t_yr", "psi", "plx_f", "colour_f", "y", "err", "used", "transit"]}
    for j, r in enumerate(rows):
        y = _as_array(r["centroid_pos_al"])
        n = len(y)
        t_ns = _as_array(r["obs_time_tcb"]) + float(r.get("obs_time_bary_corr", 0.0) or 0.0)
        bc = lambda key, default=np.nan: (np.broadcast_to(_as_array(r[key]), (n,)) if key in r
                                          else np.full(n, default))
        out["t_yr"].append(TCB_ZERO_JYEAR + t_ns / NS_PER_YEAR - DR4_REF_JYEAR)
        out["psi"].append(np.deg2rad(bc("scan_pos_angle")))
        out["plx_f"].append(bc("parallax_factor_al"))
        out["colour_f"].append(bc("colour_factor_al", 0.0))
        out["y"].append(y)
        out["err"].append(bc("centroid_pos_error_al"))
        out["used"].append(bc("used_by_agis_al", 1.0))
        out["transit"].append(np.full(n, j))
    ep = {k: np.concatenate(v) for k, v in out.items()}
    ep["used"] = ep["used"] > 0.5
    ep["source_id"] = int(rows[0]["source_id"])
    ex = rows[0].get("agis_source_excess_noise", 0.0)
    ep["excess_noise"] = float(ex) if ex is not None and np.isfinite(float(ex)) else 0.0
    return ep


def prerelease_files(data_dir):
    """DR4 pre-release epoch-astrometry files, however they were saved: the zip (extracted on first use),
    an extracted folder, or the XML dropped straight into data/."""
    import glob
    import zipfile
    data_dir = Path(data_dir)
    z = data_dir / "gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip"
    pre_dir = data_dir / "dr4_prerelease"
    if z.exists() and not pre_dir.exists():
        zipfile.ZipFile(z).extractall(pre_dir)
    cands = glob.glob(str(pre_dir / "**" / "*"), recursive=True) + glob.glob(str(data_dir / "*PRERELEASE*.xml")) \
        + glob.glob(str(data_dir / "*prerelease*.xml"))
    return sorted({f for f in cands if f.lower().endswith((".xml", ".vot", ".csv", ".ecsv", ".parquet", ".fits"))})


# =============================================================== 2. setup for the likelihood
def make_epoch_setup(ep, use_colour=True, add_excess_noise=False, only_used=True):
    """Weights, design matrix and residual maker for the linear astrometric parameters.

    Linear parameters: RA*/Dec offsets, parallax, two proper motions (+ a chromatic term if
    use_colour, as in DR4's 6-parameter 'constrained colour' model). Their best fit is removed
    analytically: r = R (y - orbit), with R = I - A (A^T W A)^-1 A^T W. For flat priors on the linear
    parameters this equals marginalising them, up to a constant.

    add_excess_noise stays False for orbit fitting: agis_source_excess_noise is the extra scatter Gaia's
    SINGLE-star solution needed, i.e. for a binary it is the orbit itself (6.6 mas for Gaia BH3, against
    0.085 mas per-CCD errors). Adding it to the errors would hide the signal we are fitting. ESA's own
    BH3 notebook uses centroid_pos_error_al alone.
    """
    m = np.isfinite(ep["y"]) & np.isfinite(ep["err"]) & np.isfinite(ep["t_yr"]) & np.isfinite(ep["psi"])
    if only_used:
        m &= ep["used"]
    t, psi = ep["t_yr"][m], ep["psi"][m]
    sp, cp = np.sin(psi), np.cos(psi)
    cols = [sp, cp, ep["plx_f"][m], t * sp, t * cp]
    names = ["ra_offset", "dec_offset", "parallax", "pmra", "pmdec"]
    if use_colour and np.any(ep["colour_f"][m] != 0):
        cols.append(ep["colour_f"][m]); names.append("colour")
    A = np.column_stack(cols)
    sig2 = ep["err"][m] ** 2 + (ep["excess_noise"] ** 2 if add_excess_noise else 0.0)
    w = 1.0 / sig2
    Minv = np.linalg.inv(A.T @ (A * w[:, None]))
    Pmat = Minv @ (A * w[:, None]).T                   # (p, n): linear-parameter solution operator
    y = ep["y"][m]
    beta = Pmat @ y
    # Same thing without the parallax column: in the orbit fit parallax is a sampled parameter, because it
    # both moves the star (parallax x factor) and sets the orbit's angular size (a0 = a_AU x parallax).
    keep = [i for i, nm in enumerate(names) if nm != "parallax"]
    A_np = A[:, keep]
    Pmat_np = np.linalg.inv(A_np.T @ (A_np * w[:, None])) @ (A_np * w[:, None]).T
    return dict(t_yr=t, t_day=t * 365.25, sinpsi=sp, cospsi=cp, A=A, w=w, Pmat=Pmat, n=len(t),
                y=y, y_r=y - A @ beta, beta_5p=dict(zip(names, beta)), lin_names=names,
                plx_f=ep["plx_f"][m], A_np=A_np, Pmat_np=Pmat_np, y_r_np=y - A_np @ (Pmat_np @ y),
                chi2_5p=float(np.sum(w * (y - A @ beta) ** 2)), n_transits=len(np.unique(ep["transit"][m])))


def _resid_op(su, S):
    """Apply the residual maker to signals S (k, n) without forming the n x n matrix."""
    return S - (S @ su["Pmat"].T) @ su["A"].T


def uwe(su):
    """Unit-weight error of the single-star fit: sqrt(chi2 / (n - p)). RUWE-like (not renormalised)."""
    return np.sqrt(su["chi2_5p"] / (su["n"] - su["A"].shape[1]))


# =============================================================== orbit geometry helpers
def thiele_innes(a, cosi, Om, om):
    cO, sO, co, so = np.cos(Om), np.sin(Om), np.cos(om), np.sin(om)
    A = a * (co * cO - so * sO * cosi)
    B = a * (co * sO + so * cO * cosi)
    F = -a * (so * cO + co * sO * cosi)
    G = -a * (so * sO - co * cO * cosi)
    return A, B, F, G


def campbell_from_ti(A, B, F, G):
    """Thiele-Innes -> (a, cos i, Omega, omega). Omega, omega are only defined up to a joint +pi
    from astrometry alone; the companion mass does not depend on that choice."""
    u = (A**2 + B**2 + F**2 + G**2) / 2
    v = A * G - B * F
    a = np.sqrt(u + np.sqrt(max((u + v) * (u - v), 0.0)))
    s = np.arctan2(B - F, A + G)          # omega + Omega
    d = np.arctan2(-B - F, A - G)         # omega - Omega
    om, Om = (s + d) / 2, (s - d) / 2
    cosi = (A * G - B * F) / a**2
    return a, float(np.clip(cosi, -1, 1)), np.mod(Om, 2 * np.pi), np.mod(om, 2 * np.pi)


def companion_mass_from_a0(a0_mas, parallax, P_days, mstar):
    """Solve a0 = a_tot * M_CO / (M_* + M_CO) * parallax for M_CO (dark companion). Bisection in log M."""
    target = a0_mas
    lo, hi = -3.0, 3.0   # log10 M_CO search range
    f = lambda lm: lu.photocenter_semimajor_axis_mas(P_days, mstar, 10**lm, parallax) - target
    if f(hi) < 0:
        return np.inf
    if f(lo) > 0:
        return 10**lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 10 ** (0.5 * (lo + hi))


# =============================================================== 3. periodogram start
def epoch_periodogram(su, P_grid=None, e_grid=(0.0, 0.3, 0.6, 0.85), n_phase=8, chunk=512):
    """For each (P, e, phase) solve the 4 Thiele-Innes constants by weighted least squares (they enter
    linearly), jointly with the linear astrometric parameters. Returns the chi2 curve vs P (min over e,
    phase) and the best solution, including the parallax from the joint fit (unbiased by the orbit)."""
    if P_grid is None:
        P_grid = np.logspace(*lu.LOGP_RANGE, 1500)
    t_day, sp, cp, w = su["t_day"], su["sinpsi"], su["cospsi"], su["w"]
    yr = su["y_r"]
    E_list = [(P, e, ph) for P in P_grid for e in e_grid for ph in np.arange(n_phase) / n_phase]
    chi2 = np.empty(len(E_list))
    for s0 in range(0, len(E_list), chunk):
        grid = np.array(E_list[s0:s0 + chunk])
        P, e, ph = grid[:, 0:1], grid[:, 1:2], grid[:, 2:3]
        E = lu.solve_kepler(2 * np.pi * (t_day[None, :] / P - ph), e)
        X, Y = np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)
        C = np.stack([X * cp, X * sp, Y * cp, Y * sp], axis=-1)        # (b, n, 4) columns for A, B, F, G
        Cr = C - np.einsum("np,bpq->bnq", su["A"], np.einsum("pn,bnq->bpq", su["Pmat"], C))   # residual maker
        CtW = Cr.transpose(0, 2, 1) * w[None, None, :]
        beta = np.linalg.solve(CtW @ Cr + 1e-12 * np.eye(4), (CtW @ yr)[..., None])[..., 0]
        res = yr[None, :] - np.einsum("bnq,bq->bn", Cr, beta)
        chi2[s0:s0 + chunk] = np.sum(w * res**2, axis=1)
    chi2 = chi2.reshape(len(P_grid), len(e_grid) * n_phase)
    k = np.unravel_index(np.argmin(chi2), chi2.shape)
    P_best = P_grid[k[0]]
    e_best, ph_best = E_list[k[0] * len(e_grid) * n_phase + k[1]][1:]

    # Joint linear solve at the best (P, e, phase): 5/6 astrometric parameters + A, B, F, G
    E = lu.solve_kepler(2 * np.pi * (t_day / P_best - ph_best), e_best)
    X, Y = np.cos(E) - e_best, np.sqrt(1 - e_best**2) * np.sin(E)
    D = np.column_stack([su["A"], X * cp, X * sp, Y * cp, Y * sp])
    sol = np.linalg.solve(D.T @ (D * w[:, None]), D.T @ (w * su["y"]))
    p = su["A"].shape[1]
    lin = dict(zip(su["lin_names"], sol[:p]))
    a0, cosi, Om, om = campbell_from_ti(*sol[p:])
    return dict(P_grid=P_grid, chi2_vs_P=chi2.min(axis=1), P=P_best, e=e_best, phi_p=ph_best,
                a0_mas=a0, cos_i=cosi, Omega=Om, omega=om, parallax=lin["parallax"], linear=lin,
                chi2_best=float(chi2[k]), chi2_single=su["chi2_5p"], delta_chi2=su["chi2_5p"] - float(chi2[k]))


# =============================================================== 4. likelihood and sampler
# Epoch-fit parameters: the 7 orbit parameters of the DR3 model + parallax [mas]
EPOCH_PARAM_NAMES = lu.PARAM_NAMES + ["parallax"]
NDIM_E = len(EPOCH_PARAM_NAMES)
# The paper's companion-mass prior stops at 30 Msun, which would EXCLUDE Gaia BH3 (32.7 Msun).
# For epoch fits we extend it to 100 Msun.
LOGMCO_RANGE_EPOCH = (np.log10(0.05), np.log10(100.0))
_LO_E = np.array([lu.LOGP_RANGE[0], LOGMCO_RANGE_EPOCH[0], -1.0, 0.0, 0.0, 0.0, 0.0, 0.01])
_HI_E = np.array([lu.LOGP_RANGE[1], LOGMCO_RANGE_EPOCH[1], 1.0, lu.E_RANGE[1], 2 * np.pi, 2 * np.pi, 1.0, 100.0])


def log_prior_epoch(theta):
    """Same priors as the DR3 model, except (a) cos i in [-1, 1]: epoch astrometry sees the direction
    of motion on the sky, so prograde and retrograde orbits differ; (b) parallax uniform in (0.01, 100) mas."""
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    ok = np.all((th >= _LO_E) & (th <= _HI_E), axis=1) & (th[:, 3] < lu.E_RANGE[1])
    out = np.where(ok, 0.0, -np.inf)
    return out[0] if np.ndim(theta) == 1 else out


def orbit_signal(thetas, star, parallax=None):
    """Along-scan photocentre displacement (k, n) [mas] at each epoch. parallax: array (k,) or None
    (then star['parallax'])."""
    su = star["_epoch"]
    P, m_co, cosi, e, Om, om, ph = lu._unpack(np.atleast_2d(thetas)[:, :7])
    plx = star["parallax"] if parallax is None else parallax
    a = lu.photocenter_semimajor_axis_mas(P, star["mstar"], m_co, plx)
    E = lu.solve_kepler(2 * np.pi * (su["t_day"][None, :] / P[:, None] - ph[:, None]), e[:, None])
    X, Y = np.cos(E) - e[:, None], np.sqrt(1 - e[:, None] ** 2) * np.sin(E)
    TA, TB, TF, TG = thiele_innes(a, cosi, Om, om)
    d_ra = TB[:, None] * X + TG[:, None] * Y
    d_dec = TA[:, None] * X + TF[:, None] * Y
    return d_ra * su["sinpsi"] + d_dec * su["cospsi"]


def log_likelihood_epoch(thetas, star, rv_omega_offset=0.0):
    """ln L = -chi2/2 of the epoch astrometry, after removing the best-fitting offsets, proper motions
    (and colour term) analytically; parallax is theta[7]. Plus, if star['_rv'] exists, the epoch RVs
    with the systemic velocity solved analytically.
    rv_omega_offset: 0 follows gaiamock's convention; try pi if a joint fit with real RVs disagrees."""
    su = star["_epoch"]
    th = np.atleast_2d(np.asarray(thetas, dtype=float))
    plx = th[:, 7]
    S = orbit_signal(th, star, parallax=plx) + plx[:, None] * su["plx_f"][None, :]
    S_r = S - (S @ su["Pmat_np"].T) @ su["A_np"].T
    r = su["y_r_np"][None, :] - S_r
    ll = -0.5 * np.sum(su["w"] * r**2, axis=1)
    rv = star.get("_rv")
    if rv is not None:
        P, m_co, cosi, e, Om, om, ph = lu._unpack(th[:, :7])
        K = lu.semi_amplitude(star["mstar"], m_co, P, e, np.arccos(np.clip(np.abs(cosi), 0, 1)))
        v = lu.rv_curve(rv["t_day"][None, :], P[:, None], e[:, None], (om + rv_omega_offset)[:, None],
                        ph[:, None], K[:, None])
        wv = 1.0 / rv["err"] ** 2
        d = rv["v"][None, :] - v
        vz = np.sum(wv * d, axis=1) / np.sum(wv)
        ll = ll - 0.5 * np.sum(wv * (d - vz[:, None]) ** 2, axis=1)
    return ll[0] if np.ndim(thetas) == 1 else ll


def log_posterior_epoch(theta, star):
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    lp = np.atleast_1d(log_prior_epoch(th))
    out = np.full(len(th), -np.inf)
    g = np.isfinite(lp)
    if g.any():
        out[g] = lp[g] + np.atleast_1d(log_likelihood_epoch(th[g], star))
    return out[0] if np.ndim(theta) == 1 else out


def theta_from_solution(P, e, phi_p, a0_mas, cos_i, Om, om, parallax, mstar):
    m = companion_mass_from_a0(a0_mas, parallax, P, mstar)
    m = float(np.clip(m, 10 ** LOGMCO_RANGE_EPOCH[0] * 1.01, 10 ** LOGMCO_RANGE_EPOCH[1] * 0.99))
    P = float(np.clip(P, 10 ** lu.LOGP_RANGE[0] * 1.01, 10 ** lu.LOGP_RANGE[1] * 0.99))
    return np.array([np.log10(P), np.log10(m), cos_i, min(e, 0.9), Om, om, phi_p, max(parallax, 0.02)])


def periodogram_starts(su, pg, mstar, n_starts=4, min_ratio=1.3):
    """Starting points from the deepest distinct minima of chi2(P) (periods differing by > min_ratio),
    each refined by a joint linear solve. Long-period, partially covered orbits have several."""
    order = np.argsort(pg["chi2_vs_P"])
    picked = []
    for i in order:
        P = pg["P_grid"][i]
        if all(max(P, q) / min(P, q) > min_ratio for q in picked):
            picked.append(P)
        if len(picked) == n_starts:
            break
    starts = []
    for P in picked:
        sub = epoch_periodogram(su, P_grid=P * np.linspace(0.97, 1.03, 7), e_grid=(0.0, 0.2, 0.4, 0.6, 0.75, 0.9),
                                n_phase=24)
        starts.append(theta_from_solution(sub["P"], sub["e"], sub["phi_p"], sub["a0_mas"], sub["cos_i"],
                                          sub["Omega"], sub["omega"], sub["parallax"], mstar))
    return starts


def _ball(theta0, n, rng, scale=None):
    scale = np.array([0.01, 0.02, 0.05, 0.02, 0.05, 0.05, 0.01, 0.01]) if scale is None else scale
    p0 = theta0 + scale * rng.standard_normal((n, NDIM_E))
    p0[:, 3] = np.clip(np.abs(p0[:, 3]), 0, 0.94)
    p0[:, 2] = np.clip(p0[:, 2], -0.999, 0.999)
    p0[:, 4:6] = np.mod(p0[:, 4:6], 2 * np.pi)
    p0[:, 6] = np.mod(p0[:, 6], 1.0)
    p0[:, 0] = np.clip(p0[:, 0], lu.LOGP_RANGE[0] + 1e-6, lu.LOGP_RANGE[1] - 1e-6)
    p0[:, 1] = np.clip(p0[:, 1], LOGMCO_RANGE_EPOCH[0] + 1e-6, LOGMCO_RANGE_EPOCH[1] - 1e-6)
    p0[:, 7] = np.clip(p0[:, 7], 0.011, 99.0)
    return p0


def run_emcee_epoch(star, rng, starts, n_walkers=32, n_steps=3000, n_scout=300, progress=False):
    """emcee on the epoch likelihood. The posterior is far too narrow to find from prior draws, so walkers
    start in small balls around periodogram solutions: a short scouting run from each start, then the
    full run continues from the best one (highest median log-posterior)."""
    import emcee
    best = None
    for th0 in np.atleast_2d(starts):
        s = emcee.EnsembleSampler(n_walkers, NDIM_E, log_posterior_epoch, args=(star,), vectorize=True)
        s.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()
        s.run_mcmc(_ball(th0, n_walkers, rng), n_scout)
        score = np.median(s.get_log_prob()[-1])
        if best is None or score > best[0]:
            best = (score, s)
    s = best[1]
    s.run_mcmc(None, n_steps, progress=progress)
    return s.get_chain()[n_scout:], s.get_log_prob()[n_scout:]


def summarize_epoch(chain, n_burn):
    """lu.summarize_posterior on the orbit parameters + parallax summary."""
    out = lu.summarize_posterior(chain[..., :7], n_burn=n_burn)
    plx = chain[n_burn:, ..., 7].ravel()
    out.update(parallax_50=float(np.median(plx)), parallax_std=float(np.std(plx)),
               cos_i_50=float(np.median(chain[n_burn:, ..., 2])), e_50=float(np.median(chain[n_burn:, ..., 3])))
    return out


def fit_epoch_star(ep, mstar, rng=None, n_steps=3000, use_colour=False, rv=None, P_grid=None, mcmc=True,
                   n_starts=4, add_excess_noise=False):
    """Whole DR4 fit for one star: setup -> periodogram -> multi-start MCMC -> summary dict.
    use_colour=False matches ESA's BH3 notebook (5 linear parameters)."""
    rng = rng if rng is not None else np.random.default_rng(int(ep["source_id"]) % (2**32))
    su = make_epoch_setup(ep, use_colour=use_colour, add_excess_noise=add_excess_noise)
    pg = epoch_periodogram(su, P_grid=P_grid)
    star = dict(source_id=ep["source_id"], mstar=mstar, _epoch=su, _rv=rv, parallax=pg["parallax"])
    starts = periodogram_starts(su, pg, mstar, n_starts=n_starts)
    out = dict(source_id=ep["source_id"], n_ccd=su["n"], n_transits=su["n_transits"], uwe=uwe(su),
               delta_chi2=pg["delta_chi2"], P_pgram=pg["P"], a0_mas=pg["a0_mas"], parallax_pgram=pg["parallax"],
               Mco_pgram=10 ** starts[0][1])
    if mcmc:
        chain, lp = run_emcee_epoch(star, rng, starts, n_steps=n_steps)
        out.update(summarize_epoch(chain, n_burn=n_steps // 3))
        out["max_logpost"] = float(lp.max())
        out["_chain"] = chain
    out["_star"], out["_pgram"], out["_starts"] = star, pg, starts
    return out


# =============================================================== 5. DR4 archive helpers
def fetch_dr4_bh_table(cache_path, table=None, overwrite=False):
    """Gaia DR4's own dormant-black-hole table (a few dozen rows) joined to gaia_source for positions.
    One small synchronous query, no upload: the cheapest DR4 request there is. Cached to cache_path."""
    from astropy.table import Table
    cache_path = Path(cache_path)
    if cache_path.exists() and not overwrite:
        return Table.read(cache_path)
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    table = table or f"{DR4_SCHEMA}.bh_two_body_orbit"
    q = (f"SELECT b.*, g.ra AS ra_dr4, g.dec AS dec_dr4, g.phot_g_mean_mag AS g_dr4 "
         f"FROM {table} AS b JOIN {DR4_SCHEMA}.gaia_source AS g ON g.source_id = b.source_id")
    res = _busy_retry(lambda: Gaia.launch_job(q).get_results(), "black-hole table")
    for c in res.colnames:                     # astropy can't write some masked object columns
        if res[c].dtype == object:
            res[c] = [str(v) for v in res[c]]
    res.write(cache_path, overwrite=True)
    return res


def match_to_catalogue(bh, cat, radius_arcsec=1.0):
    """Match DR4 positions (epoch J2017.5) to the paper's DR3 catalogue (J2016.0, moved forward 1.5 yr
    with its proper motions). Returns indices (i_bh, i_cat) and separations [arcsec]."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    dt = 1.5
    cosd = np.cos(np.radians(np.asarray(cat["dec"], float)))
    ra = np.asarray(cat["ra"], float) + np.nan_to_num(np.asarray(cat["pmra"], float)) * dt / 3.6e6 / cosd
    dec = np.asarray(cat["dec"], float) + np.nan_to_num(np.asarray(cat["pmdec"], float)) * dt / 3.6e6
    c_cat = SkyCoord(ra * u.deg, dec * u.deg)
    c_bh = SkyCoord(np.asarray(bh["ra_dr4"], float) * u.deg, np.asarray(bh["dec_dr4"], float) * u.deg)
    idx, sep, _ = c_bh.match_to_catalog_sky(c_cat)
    ok = sep.arcsec < radius_arcsec
    return np.where(ok)[0], idx[ok], sep.arcsec[ok]


def dr4_tables(keyword="", schema=DR4_SCHEMA):
    """Names of archive tables in the DR4 schema(s) containing keyword (run on release day to find
    e.g. the performance-verification black-hole table)."""
    from astroquery.gaia import Gaia
    names = [t.get_qualified_name() for t in Gaia.load_tables(only_names=True)]
    out = sorted(n for n in names if schema in n.lower() and keyword.lower() in n.lower())
    if not out and not any(schema in n.lower() for n in names):
        print(f"no '{schema}' schema found; schemas with 'dr4' in the name:",
              sorted({n.split('.')[0] for n in names if 'dr4' in n.lower()}))
    return out


def dr4_columns(table):
    """Column names of a DR4 table, e.g. dr4_columns('gaiadr4.nss_masses')."""
    from astroquery.gaia import Gaia
    return [c.name for c in Gaia.load_table(table).columns]


def propagate_to_dr4_epoch(ra, dec, pmra, pmdec, dt_yr=DR4_REF_JYEAR - DR3_REF_JYEAR):
    """Move DR3 positions (J2016.0) to J2017.5 with the proper motion, for the cross-match."""
    dec_r = np.deg2rad(dec)
    ra2 = ra + pmra * dt_yr / 3.6e6 / np.cos(dec_r)
    dec2 = dec + pmdec * dt_yr / 3.6e6
    return ra2, dec2


def build_xmatch_query(upload_name="cands", radius_arcsec=1.0, table=f"{DR4_SCHEMA}.gaia_source",
                       columns="g.*"):
    """Positional cross-match of an uploaded table (columns: dr3_source_id, ra_dr4, dec_dr4) to DR4.
    Robust to DR3 -> DR4 source_id changes. Upload with lu-independent astroquery:
        Gaia.launch_job_async(q, upload_resource=votable_path, upload_table_name=upload_name)"""
    r = radius_arcsec / 3600.0
    return (f"SELECT u.dr3_source_id, "
            f"DISTANCE(POINT('ICRS', u.ra_dr4, u.dec_dr4), POINT('ICRS', g.ra, g.dec)) * 3600 AS sep_arcsec, "
            f"{columns}\n"
            f"FROM tap_upload.{upload_name} AS u\n"
            f"JOIN {table} AS g\n"
            f"  ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra_dr4, u.dec_dr4, {r:.8f}))")


BUSY_WAITS_S = (20, 40, 80, 160, 300)       # back-off when the archive answers 429 / 503 (busy)


def _busy_retry(fn, what="archive call"):
    """Call fn(); if the archive says it is overloaded (HTTP 429 Too Many Requests, 502/503/504),
    wait and try again with growing pauses (about 10 minutes in all), then give up."""
    import time
    for k, wait in enumerate((0,) + tuple(BUSY_WAITS_S)):
        if wait:
            print(f"  archive busy -> waiting {wait} s before retry {k}/{len(BUSY_WAITS_S)} ({what})")
            time.sleep(wait)
        try:
            return fn()
        except Exception as err:
            msg = f"{type(err).__name__}: {err}"
            if not any(code in msg for code in ("429", "502", "503", "504", "Too Many")) or k == len(BUSY_WAITS_S):
                raise
    return None


def gaia_login(credentials_file="~/gaia_credentials.txt"):
    """Log in to the Gaia archive as a registered user (higher limits, and ESA asks for it on busy days).
    The file holds two lines: username, then password. Keep it outside the project folder."""
    from astroquery.gaia import Gaia
    Gaia.login(credentials_file=str(Path(credentials_file).expanduser()))


def _keyed(cache_path, ids):
    """Cache file name tied to the exact source list, so changing MAX_PRIORITY never reads a stale file."""
    import hashlib
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    h = hashlib.md5(ids.tobytes()).hexdigest()[:8]
    cache_path = Path(cache_path)
    return cache_path.with_name(f"{cache_path.stem}_n{len(ids)}_{h}{cache_path.suffix}")


def xmatch_to_dr4(cat, cache_path, radius_arcsec=1.0, overwrite=False):
    """Cross-match a DR3 catalogue (source_id, ra, dec, pmra, pmdec) to DR4 gaia_source, cached.
    Keeps the nearest DR4 source per DR3 source."""
    from astropy.table import Table
    cache_path = _keyed(cache_path, cat["source_id"])
    if cache_path.exists() and not overwrite:
        return Table.read(cache_path)
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    ra2, dec2 = propagate_to_dr4_epoch(np.asarray(cat["ra"], float), np.asarray(cat["dec"], float),
                                       np.nan_to_num(np.asarray(cat["pmra"], float)),
                                       np.nan_to_num(np.asarray(cat["pmdec"], float)))
    up = Table(dict(dr3_source_id=np.asarray(cat["source_id"], dtype=np.int64), ra_dr4=ra2, dec_dr4=dec2))
    up_path = cache_path.with_suffix(".upload.xml")
    up.write(up_path, format="votable", overwrite=True)
    job = _busy_retry(lambda: Gaia.launch_job_async(build_xmatch_query(radius_arcsec=radius_arcsec),
                                                    upload_resource=str(up_path), upload_table_name="cands"),
                      "cross-match upload")
    res = job.get_results()
    res.sort(["dr3_source_id", "sep_arcsec"])
    keep = np.r_[True, res["dr3_source_id"][1:] != res["dr3_source_id"][:-1]] if len(res) else []
    res = res[keep]
    res.write(cache_path, overwrite=True)
    print(f"{len(res)} of {len(up)} DR3 sources matched within {radius_arcsec}\"")
    return res


def as_bool(col):
    """Boolean column from a CSV that may hold True/False, true/false, 1/0 or real booleans."""
    a = np.asarray(col)
    if a.dtype == bool:
        return a
    return np.isin(np.char.lower(a.astype(str)), ["true", "t", "1", "yes", "1.0"])


def lookup_dr4(table, source_ids, cache_path, overwrite=False, columns="*"):
    """SELECT columns FROM table WHERE source_id IN (...), chunked and cached. Use for
    nss_two_body_orbit, nss_masses, nss_acceleration_astro and the black-hole table."""
    from astropy.table import Table, vstack
    cache_path = _keyed(cache_path, source_ids)
    if cache_path.exists() and not overwrite:
        return Table.read(cache_path)
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    ids = [int(s) for s in source_ids]
    parts = []
    for i in range(0, len(ids), 2000):
        q = f"SELECT {columns} FROM {table} WHERE source_id IN ({', '.join(map(str, ids[i:i + 2000]))})"
        parts.append(_busy_retry(lambda: Gaia.launch_job_async(q).get_results(), table))
    res = vstack(parts) if parts else Table()
    if "source_id" not in res.colnames:            # empty result: keep a source_id column for later cells
        res = Table(dict(source_id=np.array([], dtype=np.int64)))
    res.write(cache_path, overwrite=True)
    print(f"{table}: {len(res)} rows for {len(ids)} sources")
    return res


def save_epoch(ep, path):
    np.savez(path, **{k: np.asarray(v) for k, v in ep.items()})


def load_epoch(path):
    """Per-CCD arrays saved by fetch_epoch_astrometry -> the dict explode_epoch_astrometry returns."""
    z = np.load(path)
    ep = {k: z[k] for k in z.files}
    ep["source_id"], ep["excess_noise"] = int(ep["source_id"]), float(ep["excess_noise"])
    ep["used"] = ep["used"].astype(bool)
    return ep


def fetch_epoch_astrometry(source_ids, out_dir, retrieval_type="EPOCH_ASTROMETRY",
                           data_release="Gaia DR4", chunk=250):
    """Download DR4 epoch data via DataLink (at most 5000 sources per call), skipping sources already
    on disk. EPOCH_ASTROMETRY is unpacked straight away and saved per source as .npz (per-CCD arrays);
    other retrieval types (e.g. EPOCH_PARAMETERS_RVS_SINGLE for per-transit RVs) are saved as VOTables. Returns {source_id: path}.
    If the archive rejects data_release / retrieval_type on release day, update astroquery and check
    Gaia.VALID_DATALINK_RETRIEVAL_TYPES and the archive's DataLink help page."""
    from astroquery.gaia import Gaia
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    is_ast = retrieval_type.upper() == "EPOCH_ASTROMETRY"
    ext = ".npz" if is_ast else ".vot"
    path_of = lambda s: out_dir / f"{retrieval_type.lower()}_{int(s)}{ext}"
    paths, todo = {}, []
    for s in map(int, source_ids):
        (paths.__setitem__(s, path_of(s)) if path_of(s).exists() else todo.append(s))
    failed = []
    for i in range(0, len(todo), chunk):
        ids = todo[i:i + chunk]
        try:
            res = _busy_retry(lambda: Gaia.load_data(ids=ids, data_release=data_release,
                                                     retrieval_type=retrieval_type,
                                                     data_structure="INDIVIDUAL", format="votable"), "DataLink")
        except Exception as err:
            print(f"DataLink call failed after {len(paths)} sources on disk: {repr(err)[:200]}\n"
                  "Re-run the cell to resume (finished sources are skipped). If it says the release or "
                  "retrieval type is invalid: pip install -U astroquery, then restart the kernel.")
            break
        for key, tables in res.items():
            for t in tables:
                t = t.to_table() if hasattr(t, "to_table") else t
                sids = np.asarray(t["source_id"], dtype=np.int64)
                for s in np.unique(sids):
                    sub = t[sids == s]
                    try:
                        if is_ast:
                            rows = [{c: r[c] for c in sub.colnames} for r in sub]
                            save_epoch(explode_epoch_astrometry(rows), path_of(s))
                        else:
                            sub.write(path_of(s), format="votable", overwrite=True)
                        paths[int(s)] = path_of(s)
                    except Exception as err:          # keep going; report at the end
                        failed.append((int(s), repr(err)[:120]))
    print(f"{len(paths)} sources with {retrieval_type} on disk ({len(todo)} requested this call)")
    if failed:
        print(f"{len(failed)} failed to parse, first: {failed[0]}")
    return paths
