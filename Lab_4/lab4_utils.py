"""DR3 method for Lab 4: dormant black-hole candidates from Gaia DR3 summary statistics.

Replicates Muller-Horn et al. (A&A 709, A62, 2026; arXiv:2510.05982): infer the mass of an unseen
companion from two numbers Gaia publishes for every star, the astrometric RUWE and the radial-velocity
scatter (radial_velocity_error), with a forward model + MCMC.

Pipeline:
    1. parent_from_paper_catalogue: forward-model inputs for the paper's 21,028 giants (Zenodo CSV)
    2. make_obs_setup / row_to_star: per-star simulated observing setup (scan times, scan angles,
       parallax factors, RV epochs) and FIXED noise draws, so the likelihood is deterministic
    3. predict_ruwe / predict_sigma_rv: forward models, vectorised over many thetas at once
    4. log-likelihood in log space, uniform priors, emcee (run_emcee) + our own Metropolis-Hastings
    5. injection-recovery (make_mock_star) and resumable batch runs (run_batch)

Deviations from the paper:
    - scanning law: no gaiamock. Each star's observing pattern is simulated from its own DR3 statistics
      (scan="dr3stats"; the catalogue route lacks them, so it falls back to scan="synthetic"), with
      parallax factors computed analytically
    - astrometric_n_good_obs_al ~ phot_g_n_obs, grvs_mag ~ G - 1.3 (not in the paper's catalogue)
    - per-epoch RV noise vs grvs_mag: our assumption (the paper does not quote one)
    - parallax: fixed at the catalogue value here; the paper samples it (lab4_dr4's epoch fit does too)

Conventions
    theta    = MCMC parameter vector, ordered as PARAM_NAMES below
    star     = dict (or table row) of one star's Gaia columns + its primary mass "mstar"
    P        = orbital period [days]
    m_co     = companion (compact object) mass [Msun]
    mstar    = primary (visible star) mass [Msun]
    inc      = inclination [rad], 0 = face-on, pi/2 = edge-on
    e        = eccentricity
    Omega    = longitude of ascending node [rad]
    omega    = argument of periastron [rad]
    phi_p    = periastron phase, Tp / P in [0, 1)
    rng      = np.random.Generator
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

# =============================================================== config (from the paper)
DATA_DIR = Path(__file__).resolve().parent / "data"

# Likelihood: fractional scatter of the forward model, in log space (paper Sect. 3)
EPS_RUWE = 0.14          # scatter of ln(ruwe_pred / ruwe_obs), calibrated on 158,690 known orbits
EPS_SIGRV = 0.15         # scatter of ln(sigma_pred / sigma_obs), calibrated on SB1s
SIGRV_FLOOR = 0.113      # km/s, systematic floor in the radial_velocity_error model
SIGRV_SB1_SCALE = 1.07   # empirical rescaling of predicted sigma_RV found on SB1 systems

# Priors (paper Table: priors)
LOGP_RANGE = (1.0, 4.0)        # log10(P / day), uniform -> P in [10, 10^4] d
LOGMCO_RANGE = (np.log10(0.05), np.log10(30.0))   # log10(M_CO / Msun), uniform
E_RANGE = (0.0, 0.95)

# Sampler (paper Sect. 5)
N_WALKERS = 32
N_STEPS = 2500
N_BURN = 500

# Selection cuts (paper Sect. 6)
CUTS_PAPER = dict(
    abs_g_max=3.0,             # M_G = G + 5 log10(parallax/100) < 3  (giants)
    bp_rp_min=1.0,
    ruwe_min=1.4,
    rv_amp_min=20.0,           # km/s, rv_amplitude_robust
    grvs_max=12.0,
    teff_max=6000.0,           # paper uses Zhang+2023 Teff; we substitute GSP-Phot (deviation)
)
M_CO_THRESHOLD = 3.0           # Msun: candidate if the posterior MEDIAN M_CO >= 3. The paper's catalogue
                               # value (fit_companion_mass) is the median: our medians match it to ~4%,
                               # while our posterior means come out ~2x higher (long high-mass tail).

# Funnel numbers reported in the paper
PAPER_FUNNEL = {"step1_giants": 3_375_482, "step2_ruwe_rvamp": 37_421, "step3_zhang": 21_028,
                "mco_ge_3": 1_088, "final_published": 389}

PARAM_NAMES = ["logP", "logMco", "cos_i", "e", "Omega", "omega", "phi_p"]
NDIM = len(PARAM_NAMES)

# Known Gaia black holes for validation. Verify IDs against the discovery papers.
# BH1 is a main-sequence (Sun-like) star, so it does NOT pass the giant cut; run it directly.
KNOWN_BHS = {
    "Gaia BH1": 4373465352415301632,
    "Gaia BH2": 5870569352746779008,
    "Gaia BH3": 4318465066420528000,
}

G_SI = 6.674e-11
MSUN = 1.989e30
DAY = 86400.0
AU_M = 1.496e11

# =============================================================== the sample (paper's catalogue)


def parent_from_paper_catalogue(cat):
    """Build the replication sample directly from the paper's Zenodo catalogue: no archive needed.

    The CSV already holds what the forward model uses for each of the 21,028 stars (position,
    parallax, RUWE, RV error, RV amplitude, number of RV transits, magnitudes) plus the paper's own
    primary masses and radii. Three inputs are NOT in it and are approximated (state this):
      - astrometric_n_good_obs_al: phot_g_n_obs (both count CCD observations of the star)
      - grvs_mag: G - 1.3 (typical for red giants; only sets the assumed per-epoch RV noise)
      - per-star scan statistics: absent, so the scan pattern falls back to scan="synthetic"."""
    from astropy.table import Table
    t = Table()
    for c in ["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "ruwe", "rv_amplitude_robust",
              "radial_velocity", "radial_velocity_error", "rv_nb_transits", "phot_g_mean_mag",
              "phot_bp_mean_mag", "phot_g_mean_flux_over_error", "phot_g_n_obs"]:
        t[c] = cat[c]
    t["bp_rp"] = np.asarray(cat["phot_bp_mean_mag"], float) - np.asarray(cat["phot_rp_mean_mag"], float)
    t["astrometric_n_good_obs_al"] = np.asarray(cat["phot_g_n_obs"], float)
    t["grvs_mag"] = np.asarray(cat["phot_g_mean_mag"], float) - 1.3
    t["rv_method_used"] = 1
    t["non_single_star"] = np.asarray([str(x).lower() in ("true", "1") for x in cat["flag_nss"]], int)
    t["paper_mass"] = cat["mass"]
    t["radius_gspphot"] = cat["radius"]           # the paper's radius
    t.meta.update(sample="paper_catalogue", gaia_service="paper CSV (no archive)", ap_included=False)
    return t


# =============================================================== small helpers
MEDIAN_GIANT_MASS = 1.3     # Msun, median of the paper's sample (fallback only)


def _val(x, default=np.nan):
    """Scalar from a table cell / masked value / None."""
    if x is None or np.ma.is_masked(x):
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


# =============================================================== Keplerian physics
def solve_kepler(M, e, tol=1e-10, maxiter=50):
    """Eccentric anomaly E from mean anomaly M (M = E - e sin E), Newton-Raphson, vectorised.

    Start E0 = M + 0.85 e sign(sin M), which converges for every e < 1.
    """
    M = np.asarray(M, dtype=float)
    e = np.asarray(e, dtype=float)
    E = M + 0.85 * e * np.sign(np.sin(M))
    for _ in range(maxiter):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def true_anomaly(E, e):
    """nu = 2 arctan( sqrt((1+e)/(1-e)) tan(E/2) ), written with arctan2 for the quadrant."""
    return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2), np.sqrt(1.0 - e) * np.cos(E / 2))


def semi_amplitude(mstar, m_co, P, e, inc):
    """RV semi-amplitude of the visible star [km/s]:
        K_* = M_CO / (M_* + M_CO)^(2/3) * (2 pi G / P)^(1/3) * sin i / sqrt(1 - e^2)
    """
    mstar, m_co, P, e = (np.asarray(x, dtype=float) for x in (mstar, m_co, P, e))
    k = (m_co * MSUN) / ((mstar + m_co) * MSUN) ** (2 / 3) * (2 * np.pi * G_SI / (P * DAY)) ** (1 / 3)
    return k * np.sin(inc) / np.sqrt(1.0 - e**2) / 1e3


def rv_curve(t, P, e, omega, phi_p, K, vz=0.0):
    """Keplerian RV at times t [days]: v(t) = vz + K [cos(omega + nu(t)) + e cos(omega)].
    Mean anomaly M = 2 pi (t / P - phi_p). Broadcasts over any matching shapes."""
    E = solve_kepler(2 * np.pi * (t / P - phi_p), e)
    nu = true_anomaly(E, e)
    return vz + K * (np.cos(omega + nu) + e * np.cos(omega))


def photocenter_semimajor_axis_mas(P, mstar, m_co, parallax):
    """Angular semi-major axis of the visible star's orbit [mas] for a dark companion (f = 0):
        a_tot = (G (M_* + M_CO) P^2 / 4 pi^2)^(1/3),  a_* = a_tot M_CO / (M_* + M_CO),
        a_* [mas] = a_* [AU] * parallax [mas]
    (gaiamock's al_bias_binary gives the same photocentre shift, q/(1+q), when f = 0.)"""
    P, mstar, m_co = (np.asarray(x, dtype=float) for x in (P, mstar, m_co))
    mtot = mstar + m_co
    a_tot_au = (G_SI * mtot * MSUN * (P * DAY) ** 2 / (4 * np.pi**2)) ** (1 / 3) / AU_M
    return a_tot_au * (m_co / mtot) * parallax


# =============================================================== observing setup
DR3_JD_RANGE = (2456891.5, 2457902.0)   # same window gaiamock uses for DR3
DR3_REF_JD = 2457389.0                  # DR3 reference epoch J2016.0
DR4_JD_RANGE = (2456863.9375, 2458869.4167)   # 25 Jul 2014 10:30 UTC - 20 Jan 2020 22:00 UTC (66 months)
DR4_REF_JD = 2457936.875                # DR4 reference epoch J2017.5
RELEASES = {"dr3": (DR3_JD_RANGE, DR3_REF_JD), "dr4": (DR4_JD_RANGE, DR4_REF_JD)}
N_CCD = 8                               # CCD measurements averaged per field-of-view transit
VISIT_GAP_D = 106.5 / 60 / 24           # the two fields of view are 106.5 min apart

# Per-CCD along-scan uncertainty vs G (mas), from gaiamock (Fig. 3 of arXiv:2206.05439)
_G_TAB = [4, 5, 6, 7, 8.2, 8.4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
_SIG_CCD_TAB = [0.4, 0.35, 0.15, 0.17, 0.23, 0.13, 0.13, 0.135, 0.125, 0.13, 0.15, 0.23, 0.36,
                0.63, 1.05, 2.05, 4.1]

# Per-epoch RV noise vs grvs_mag [km/s]. OUR ASSUMPTION (the paper doesn't quote one).
_GRVS_TAB = [6.0, 8.0, 10.0, 11.0, 12.0]
_SIG_EPOCH_TAB = [0.4, 0.5, 0.9, 1.3, 2.0]


def al_uncertainty_per_ccd(G):
    return np.interp(G, _G_TAB, _SIG_CCD_TAB)


def rv_epoch_noise(grvs_mag):
    return np.interp(grvs_mag, _GRVS_TAB, _SIG_EPOCH_TAB)


def observer_position_au(jd):
    """Barycentric position of the observer (Gaia ~ Earth) in equatorial coords [AU].
    Low-precision solar ephemeris (good to ~0.01 deg): plenty for parallax factors."""
    d = np.asarray(jd) - 2451545.0
    L = np.deg2rad(280.460 + 0.9856474 * d)
    g = np.deg2rad(357.528 + 0.9856003 * d)
    lam = L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)
    R = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    eps = np.deg2rad(23.439)
    x, y = -R * np.cos(lam), -R * np.sin(lam)            # observer = minus the Sun's direction
    return x, y * np.cos(eps), y * np.sin(eps)


def parallax_factor_along_scan(jd, ra_deg, dec_deg, psi):
    """Along-scan parallax factor: displacement per mas of parallax projected on the scan.
        d(alpha*) = X sin a - Y cos a,  d(delta) = X cos a sin d + Y sin a sin d - Z cos d
        AL factor = d(alpha*) sin psi + d(delta) cos psi    (same psi convention as gaiamock)"""
    X, Y, Z = observer_position_au(jd)
    a, dd = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    f_a = X * np.sin(a) - Y * np.cos(a)
    f_d = X * np.cos(a) * np.sin(dd) + Y * np.sin(a) * np.sin(dd) - Z * np.cos(dd)
    return f_a * np.sin(psi) + f_d * np.cos(psi)


SCAN_STAT_COLS = ["astrometric_matched_transits", "visibility_periods_used"] + \
    [f"scan_direction_strength_k{k}" for k in range(1, 5)] + [f"scan_direction_mean_k{k}" for k in range(1, 5)]
MIN_VISIT_SEP_D = 4.0          # a "visibility period" is a group of transits >= 4 days from the next
SPIN_PERIOD_D = 0.25           # Gaia spins every 6 h; a visit is a few consecutive spins


def scan_angle_density(strengths, means_deg, n_grid=3600, n_iter=300):
    """Density of scan position angles on a grid, rebuilt from DR3's per-star scan statistics.

    DR3 gives, for k = 1..4, the strength s_k = |<exp(i k theta)>| and mean angle
    theta_k = arg<exp(i k theta)> / k of the scan directions over all transits: the first four
    Fourier moments of the angle distribution. Start from p(theta) ~ 1 + 2 sum_k s_k cos(k(theta - theta_k)),
    clip it at zero (the truncated series can dip negative for strongly concentrated scans), then
    adjust the Fourier coefficients until the clipped density reproduces the published moments."""
    th = (np.arange(n_grid) + 0.5) * 2 * np.pi / n_grid
    K = np.arange(1, 5)
    target = np.array([sk * np.exp(1j * k * np.deg2rad(mk)) if np.isfinite(sk) and np.isfinite(mk) else 0.0
                       for k, sk, mk in zip(K, strengths, means_deg)], dtype=complex)
    E = np.exp(1j * np.outer(K, th))                       # (4, n_grid)
    c = target.copy()
    for _ in range(n_iter):
        p = np.clip(1 + 2 * np.real(np.conj(c) @ E), 0, None)
        p /= p.sum()
        got = E @ p
        if np.max(np.abs(got - target)) < 1e-4:
            break
        c = c + (target - got)
    return th, p


def sample_scan_angles(n, strengths, means_deg, rng):
    th, p = scan_angle_density(strengths, means_deg)
    return rng.choice(th, size=n, p=p) + rng.uniform(-0.5, 0.5, n) * (th[1] - th[0])


def _visit_times(n_vis, jd_range, rng, min_sep=MIN_VISIT_SEP_D):
    """n_vis visit start times in jd_range, at least min_sep days apart (rejection sampling)."""
    span = jd_range[1] - jd_range[0]
    n_vis = int(max(1, min(n_vis, span // min_sep)))
    for _ in range(200):
        t = np.sort(rng.uniform(*jd_range, n_vis))
        if n_vis == 1 or np.min(np.diff(t)) >= min_sep:
            return t
    return np.linspace(jd_range[0], jd_range[1] - 1, n_vis)       # fallback: evenly spaced


def epochs_to_transits(ep, jd_range=None):
    """Real per-transit observing pattern from DR4 epoch astrometry (lab4_dr4.explode_epoch_astrometry
    output): one (time, scan angle, parallax factor, number of good CCDs) per field-of-view transit,
    optionally cut to a release window (e.g. DR3's first 34 months)."""
    used = ep["used"] & np.isfinite(ep["t_yr"]) & np.isfinite(ep["psi"])
    tr = ep["transit"][used]
    ids = np.unique(tr)
    jd = np.array([np.median(ep["t_yr"][used][tr == i]) for i in ids]) * 365.25 + DR4_REF_JD
    psi = np.array([np.median(ep["psi"][used][tr == i]) for i in ids])
    plx = np.array([np.median(ep["plx_f"][used][tr == i]) for i in ids])
    nccd = np.array([np.sum(tr == i) for i in ids])
    if jd_range is not None:
        m = (jd >= jd_range[0]) & (jd <= jd_range[1])
        jd, psi, plx, nccd = jd[m], psi[m], plx[m], nccd[m]
    return jd, psi, plx, nccd


def make_obs_setup(star, seed=None, scan="dr3stats", data_release="dr3", epochs=None):
    """Everything about HOW a star was observed, plus fixed noise draws.

    Fixing these per star (common random numbers) makes the likelihood a smooth, deterministic
    function of theta, which is what an MCMC needs. Without it every likelihood call would
    re-draw noise and the chain would chase noise.

    scan="dr3stats" (default): the star's own DR3 observing statistics drive the simulation:
        astrometric_matched_transits field-of-view transits, grouped into visibility_periods_used
        visits >= 4 days apart (transits within a visit spaced by Gaia's 6 h spin), with each visit's
        scan angle drawn from the angle distribution rebuilt from scan_direction_strength/mean_k1..k4.
        Parallax factors are computed for each time and angle. Falls back to "synthetic" if the
        columns are missing.
    scan="epochs": the REAL transit times, scan angles and parallax factors from DR4 epoch astrometry
        (pass epochs=lab4_dr4 exploded dict), cut to the release window. Exact, from 2 Dec 2026.
    scan="synthetic": no star-specific information: astrometric_n_good_obs_al / 8 transits in pairs
        106.5 min apart at random times, uniformly random scan angles.
    data_release: "dr3" (34 months, J2016.0) or "dr4" (66 months, J2017.5). With dr3stats + dr4 the
        transit and visit counts are scaled by the longer baseline. For DR4 summary statistics also
        re-calibrate EPS_RUWE / EPS_SIGRV (measured on DR3) and check the DR4 sigma_RV recipe.
    """
    sid = int(_val(star.get("source_id"), 0))
    rng = np.random.default_rng(seed if seed is not None else [20261129, sid % (2**32)])
    G = _val(star.get("phot_g_mean_mag"), 11.0)
    ra, dec = _val(star.get("ra"), 0.0), _val(star.get("dec"), 0.0)
    jd_range, ref_jd = RELEASES[data_release]
    n_obs = _val(star.get("astrometric_n_good_obs_al"), 300.0)

    if scan == "dr3stats" and not all(np.isfinite(_val(star.get(c))) for c in SCAN_STAT_COLS):
        scan = "synthetic"

    if scan == "epochs":
        if epochs is None:
            raise ValueError("scan='epochs' needs epochs=<lab4_dr4.explode_epoch_astrometry(...) output>")
        jd, psi, plx_f, nccd = epochs_to_transits(epochs, jd_range)
        n_ccd = float(np.mean(nccd))
    elif scan == "dr3stats":
        scale = (jd_range[1] - jd_range[0]) / (DR3_JD_RANGE[1] - DR3_JD_RANGE[0])
        n_tr = int(max(12, round(_val(star["astrometric_matched_transits"]) * scale)))
        n_vis = int(max(3, round(_val(star["visibility_periods_used"]) * scale)))
        t_vis = _visit_times(n_vis, jd_range, rng)
        n_vis = len(t_vis)
        per = np.full(n_vis, n_tr // n_vis)
        per[rng.choice(n_vis, n_tr - per.sum(), replace=False)] += 1           # spread the remainder
        offsets = np.array([0.0, VISIT_GAP_D])                                  # preceding / following FOV
        jd, psi = [], []
        ang_vis = sample_scan_angles(n_vis, [_val(star[f"scan_direction_strength_k{k}"]) for k in range(1, 5)],
                                     [_val(star[f"scan_direction_mean_k{k}"]) for k in range(1, 5)], rng)
        for tv, m, a in zip(t_vis, per, ang_vis):
            j = np.arange(m)
            jd.append(tv + (j // 2) * SPIN_PERIOD_D + offsets[j % 2])
            psi.append(a + rng.normal(0, 0.01, m))       # angle ~constant within a visit
        jd, psi = np.concatenate(jd), np.concatenate(psi)
        plx_f = parallax_factor_along_scan(jd, ra, dec, psi)
        n_ccd = n_obs / max(_val(star["astrometric_matched_transits"]), 1.0)
    elif scan == "synthetic":
        n_tr = int(max(12, round(n_obs / N_CCD * (jd_range[1] - jd_range[0]) / (DR3_JD_RANGE[1] - DR3_JD_RANGE[0]))))
        n_vis = (n_tr + 1) // 2
        jd_vis = rng.uniform(*jd_range, n_vis)
        psi_vis = rng.uniform(0, 2 * np.pi, n_vis)
        jd = np.concatenate([jd_vis, jd_vis + VISIT_GAP_D])[:n_tr]
        psi = np.concatenate([psi_vis, psi_vis + rng.normal(0, 0.02, n_vis)])[:n_tr]
        plx_f = parallax_factor_along_scan(jd, ra, dec, psi)
        n_ccd = float(N_CCD)
    else:
        raise ValueError("scan must be 'dr3stats', 'epochs' or 'synthetic'")

    t_day = jd - ref_jd
    t_yr = t_day / 365.25
    n = len(t_day)

    # Astrometric noise: per-transit error (n_ccd CCDs averaged) + a small unmodelled extra term for
    # bright stars (as gaiamock does: uniform 0-0.04 mas for G < 13)
    sig_tr = al_uncertainty_per_ccd(G) / np.sqrt(n_ccd)
    extra = rng.uniform(0, 0.04) if G < 13 else 0.0
    noise = sig_tr * rng.standard_normal(n) + extra * rng.standard_normal(n)

    # 5-parameter single-star design matrix (offsets, proper motions, parallax)
    A = np.column_stack([np.sin(psi), t_yr * np.sin(psi), np.cos(psi), t_yr * np.cos(psi), plx_f])
    w = np.full(n, 1.0 / sig_tr**2)
    # "Residual maker": r = R @ data removes the best-fit 5-parameter motion (weighted LSQ,
    # same normal equations as Lab 1's wls). Precomputed once, reused for every theta.
    H = A @ np.linalg.solve(A.T @ (A * w[:, None]), (A * w[:, None]).T)
    R = np.eye(n) - H

    # RV epochs: random subset of the astrometric times (the paper's approximation)
    n_rv = int(max(2, _val(star.get("rv_nb_transits"), 18.0)))
    idx = rng.choice(n, size=n_rv, replace=n_rv > n)
    sig_ep = rv_epoch_noise(_val(star.get("grvs_mag"), 10.0))

    return dict(scan=scan, t_day=t_day, psi=psi, plx_f=plx_f, sinpsi=np.sin(psi), cospsi=np.cos(psi),
                w=w, R=R, noise_resid=R @ noise, n=n, n_ccd=n_ccd,
                t_rv=t_day[idx], rv_noise=sig_ep * rng.standard_normal(n_rv), n_rv=n_rv)


def row_to_star(row, mstar_col="mstar", scan="dr3stats", seed=None, data_release="dr3", epochs=None):
    """One table row -> the plain dict the forward model uses, with its observing setup attached.
    Uses row[mstar_col] for M_*, falling back to mass_flame, then 1.3 Msun."""
    star = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in row.colnames}
    m = _val(star.get(mstar_col)) if mstar_col in star else np.nan
    if not np.isfinite(m):
        m = _val(star.get("mass_flame"), MEDIAN_GIANT_MASS)
    star["mstar"] = m
    star["_setup"] = make_obs_setup(star, seed=seed, scan=scan, data_release=data_release, epochs=epochs)
    return star


# =============================================================== forward models (vectorised)
def _unpack(thetas):
    th = np.atleast_2d(np.asarray(thetas, dtype=float))
    P = 10 ** th[:, 0]
    m_co = 10 ** th[:, 1]
    cosi, e, Om, om, ph = th[:, 2], th[:, 3], th[:, 4], th[:, 5], th[:, 6]
    return P, m_co, cosi, e, Om, om, ph


def predict_ruwe(thetas, star):
    """Predicted RUWE for each row of thetas (shape (k, NDIM) or (NDIM,)).

    1. photocentre orbit (Thiele-Innes constants, as in gaiamock) projected on each scan direction
    2. add the star's fixed noise draws, remove the best-fit 5-parameter motion (R @ ...)
    3. chi2 per transit -> reduced chi2 -> correct to the unbinned (per-CCD) value,
       because binning ~8-9 CCDs inflates reduced chi2 for a bad fit (same correction as gaiamock's
       predict_reduced_chi2_unbinned_data) -> RUWE = sqrt(chi2_red_unbinned)
    """
    su = star["_setup"]
    P, m_co, cosi, e, Om, om, ph = _unpack(thetas)
    a = photocenter_semimajor_axis_mas(P, star["mstar"], m_co, star["parallax"])

    M = 2 * np.pi * (su["t_day"][None, :] / P[:, None] - ph[:, None])
    E = solve_kepler(M, e[:, None])
    X = np.cos(E) - e[:, None]
    Y = np.sqrt(1 - e[:, None] ** 2) * np.sin(E)

    cO, sO, co, so = np.cos(Om), np.sin(Om), np.cos(om), np.sin(om)
    TA = a * (co * cO - so * sO * cosi)
    TB = a * (co * sO + so * cO * cosi)
    TF = -a * (so * cO + co * sO * cosi)
    TG = -a * (so * sO - co * cO * cosi)
    d_ra = TB[:, None] * X + TG[:, None] * Y          # delta alpha* [mas]
    d_dec = TA[:, None] * X + TF[:, None] * Y         # delta delta  [mas]
    al = d_ra * su["sinpsi"] + d_dec * su["cospsi"]   # along-scan signal, (k, n)

    resid = al @ su["R"].T + su["noise_resid"]
    chi2 = np.sum(resid**2 * su["w"], axis=1)
    n = su["n"]
    chi2_red_b = chi2 / (n - 5)
    nc = su.get("n_ccd", N_CCD)
    chi2_red_unb = (n * nc - n + chi2_red_b * (n - 5)) / (n * nc - 5)
    return np.sqrt(chi2_red_unb)


def _epoch_rvs(thetas, star):
    su = star["_setup"]
    P, m_co, cosi, e, Om, om, ph = _unpack(thetas)
    K = semi_amplitude(star["mstar"], m_co, P, e, np.arccos(np.clip(cosi, -1, 1)))
    v = rv_curve(su["t_rv"][None, :], P[:, None], e[:, None], om[:, None], ph[:, None], K[:, None])
    return v + su["rv_noise"]


def predict_sigma_rv(thetas, star):
    """Predicted radial_velocity_error [km/s] (paper Eq. 4, times the SB1 scale 1.07):
        sigma = 1.07 * sqrt( (sqrt(pi / 2N) * std(epoch RVs))^2 + 0.113^2 )"""
    v = _epoch_rvs(thetas, star)
    N = v.shape[1]
    sig_t = np.std(v, axis=1, ddof=1)
    return SIGRV_SB1_SCALE * np.sqrt((np.sqrt(np.pi / (2 * N)) * sig_t) ** 2 + SIGRV_FLOOR**2)


def predict_rv_amplitude(thetas, star):
    """Predicted rv_amplitude_robust: max - min of the epoch RVs (used for mocks and cut A)."""
    v = _epoch_rvs(thetas, star)
    return v.max(axis=1) - v.min(axis=1)


PREDICTORS = {"ruwe": predict_ruwe, "sigma_rv": predict_sigma_rv}


# =============================================================== priors & likelihood
_LO = np.array([LOGP_RANGE[0], LOGMCO_RANGE[0], 0.0, E_RANGE[0], 0.0, 0.0, 0.0])
_HI = np.array([LOGP_RANGE[1], LOGMCO_RANGE[1], 1.0, E_RANGE[1], 2 * np.pi, 2 * np.pi, 1.0])


def log_prior(theta):
    """Uniform box prior (paper's priors); 0 inside, -inf outside. cos i must be > 0."""
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    ok = np.all((th >= _LO) & (th <= _HI), axis=1) & (th[:, 2] > 0) & (th[:, 3] < E_RANGE[1])
    out = np.where(ok, 0.0, -np.inf)
    return out[0] if np.ndim(theta) == 1 else out


def sample_prior(n, rng):
    """n draws from the prior, shape (n, NDIM)."""
    th = rng.uniform(_LO, _HI, size=(n, NDIM))
    th[:, 2] = 1.0 - th[:, 2]                      # cos i in (0, 1]
    th[:, 3] = np.clip(th[:, 3], 0, E_RANGE[1] - 1e-9)
    th[:, 4:6] = np.mod(th[:, 4:6], 2 * np.pi)
    th[:, 6] = np.mod(th[:, 6], 1.0)
    return th


def log_likelihood(theta, star, predictors=None):
    """Gaussian in log space for ln RUWE and ln sigma_RV (paper Sect. 3)."""
    pr = predictors or PREDICTORS
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    r_pred = pr["ruwe"](th, star)
    s_pred = pr["sigma_rv"](th, star)
    zr = (np.log(star["ruwe"]) - np.log(r_pred)) / EPS_RUWE
    zs = (np.log(star["radial_velocity_error"]) - np.log(s_pred)) / EPS_SIGRV
    ll = (-0.5 * np.log(2 * np.pi * EPS_RUWE**2) - 0.5 * zr**2
          - 0.5 * np.log(2 * np.pi * EPS_SIGRV**2) - 0.5 * zs**2)
    return ll[0] if np.ndim(theta) == 1 else ll


def log_posterior(theta, star, predictors=None):
    """log_prior + log_likelihood, evaluating the likelihood only inside the prior.
    Accepts (k, NDIM) for emcee's vectorize=True mode."""
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    lp = np.atleast_1d(log_prior(th))
    out = np.full(len(th), -np.inf)
    good = np.isfinite(lp)
    if good.any():
        out[good] = lp[good] + np.atleast_1d(log_likelihood(th[good], star, predictors))
    return out[0] if np.ndim(theta) == 1 else out


# =============================================================== samplers
def run_emcee(star, predictors=None, rng=None, n_walkers=N_WALKERS, n_steps=N_STEPS,
              progress=False, p0=None):
    """The paper's sampler: emcee, 32 walkers x 2500 steps, walkers started from the prior.
    Vectorised: all walkers' forward models are computed in one numpy call per step.
    Returns chain (n_steps, n_walkers, NDIM) and log-prob (n_steps, n_walkers)."""
    import emcee
    rng = rng if rng is not None else np.random.default_rng()
    p0 = sample_prior(n_walkers, rng) if p0 is None else p0
    sampler = emcee.EnsembleSampler(n_walkers, NDIM, log_posterior, args=(star, predictors),
                                    vectorize=True)
    sampler.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()
    sampler.run_mcmc(p0, n_steps, progress=progress)
    return sampler.get_chain(), sampler.get_log_prob()


def run_metropolis(theta_start, jump, n_steps, star, predictors=None, rng=None):
    """Our own Metropolis-Hastings sampler (Lab 3's run_chain, adapted).
    Gaussian proposals; Omega, omega wrap modulo 2 pi and phi_p modulo 1 (they are angles).
    Returns chain (n_steps, NDIM), log-posterior (n_steps,), acceptance fraction."""
    rng = rng if rng is not None else np.random.default_rng()
    theta = np.array(theta_start, dtype=float)
    lp = log_posterior(theta, star, predictors)
    chain = np.empty((n_steps, NDIM))
    lps = np.empty(n_steps)
    n_acc = 0
    for j in range(n_steps):
        prop = theta + jump * rng.standard_normal(NDIM)
        prop[4:6] = np.mod(prop[4:6], 2 * np.pi)
        prop[6] = np.mod(prop[6], 1.0)
        lp_prop = log_posterior(prop, star, predictors)
        if np.log(rng.uniform()) < lp_prop - lp:
            theta, lp = prop, lp_prop
            n_acc += 1
        chain[j], lps[j] = theta, lp
    return chain, lps, n_acc / n_steps


def _flat(chain, n_burn):
    return chain[n_burn:].reshape(-1, NDIM)


def summarize_posterior(chain, n_burn=N_BURN, m_threshold=M_CO_THRESHOLD):
    """Per-star summary: medians and means of P and M_CO, 16/84% percentiles, and P(M_CO > 3 Msun | data).
    Candidate criterion: Mco_50 (median) >= 3, matching the paper's catalogue (fit_companion_mass).
    Works for emcee chains (steps, walkers, NDIM) and MH chains (steps, NDIM)."""
    f = _flat(chain, n_burn)
    P, m = 10 ** f[:, 0], 10 ** f[:, 1]
    q = np.percentile(m, [16, 50, 84])
    return dict(P_mean=float(P.mean()), P_50=float(np.median(P)),
                logP_std=float(f[:, 0].std()),
                Mco_mean=float(m.mean()), Mco_16=float(q[0]), Mco_50=float(q[1]), Mco_84=float(q[2]),
                p_gt_threshold=float(np.mean(m > m_threshold)))


def convergence_checks(chain, n_burn=N_BURN):
    """(a) marginal medians of logP and logMco in the 2nd vs final third of the post-burn chain,
    (b) integrated autocorrelation time per parameter (emcee); want n_steps / tau >~ 50."""
    import emcee
    c = chain[n_burn:]
    if c.ndim == 2:
        c = c[:, None, :]
    n = c.shape[0]
    second, third = c[n // 3: 2 * n // 3], c[2 * n // 3:]
    d = {f"d_median_{name}": float(np.median(third[..., k]) - np.median(second[..., k]))
         for k, name in [(0, "logP"), (1, "logMco")]}
    tau = emcee.autocorr.integrated_time(c, quiet=True)
    d["tau_max"] = float(np.max(tau))
    d["n_over_tau"] = float(n / np.max(tau))
    return d


# =============================================================== injection-recovery
def make_mock_star(host, m_co, P, rng, predictors=None, add_model_scatter=True, scan="dr3stats"):
    """Give a real host star a dark companion of mass m_co [Msun] and period P [d]
    (thermal e, isotropic orientation, uniform phase) and replace its observed ruwe,
    radial_velocity_error and rv_amplitude_robust with simulated values.

    The 'observed' values are generated with a DIFFERENT observing setup (scan times and noise
    draws) from the one inference uses, plus the paper's model scatter (eps) if
    add_model_scatter, so the test is not rigged in our favour."""
    pr = predictors or PREDICTORS
    e = np.sqrt(rng.uniform(0, 1)) * E_RANGE[1] * 0.999         # thermal: p(e) ~ 2e
    theta = np.array([np.log10(P), np.log10(m_co), 1 - rng.uniform(0, 1), e,
                      rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0, 1)])

    gen = {k: v for k, v in host.items() if k != "_setup"}
    gen["_setup"] = make_obs_setup(gen, seed=int(rng.integers(2**31)), scan=scan)
    ruwe = float(pr["ruwe"](theta, gen)[0])
    sig = float(pr["sigma_rv"](theta, gen)[0])
    amp = float(predict_rv_amplitude(theta, gen)[0])
    if add_model_scatter:
        ruwe *= np.exp(EPS_RUWE * rng.standard_normal())
        sig *= np.exp(EPS_SIGRV * rng.standard_normal())

    mock = {k: v for k, v in host.items() if k != "_setup"}
    mock.update(ruwe=ruwe, radial_velocity_error=sig, rv_amplitude_robust=amp)
    mock["_setup"] = make_obs_setup(mock, seed=int(rng.integers(2**31)), scan=scan)
    return mock, theta


def passes_selection(star, cuts=None):
    """The paper's step-2 cut, for deciding whether a mock would have been in the sample."""
    c = {**CUTS_PAPER, **(cuts or {})}
    return (star["ruwe"] > c["ruwe_min"]) and (star["rv_amplitude_robust"] > c["rv_amp_min"])


# =============================================================== batch running
_SUMMARY_FIELDS = ["source_id", "P_mean", "P_50", "logP_std", "Mco_mean", "Mco_16", "Mco_50",
                   "Mco_84", "p_gt_threshold", "mstar", "seconds"]


def _one_star(star, predictors, seed, n_steps):
    t0 = time.time()
    rng = np.random.default_rng([seed, int(star["source_id"]) % (2**32)])
    chain, _ = run_emcee(star, predictors, rng, n_steps=n_steps)
    s = summarize_posterior(chain, n_burn=min(N_BURN, n_steps // 5))
    s.update(source_id=int(star["source_id"]), mstar=float(star["mstar"]), seconds=time.time() - t0)
    return s


def run_batch(stars, predictors=None, out_path="posteriors.csv", rng_seed=0, n_jobs=-1,
              checkpoint_every=200, n_steps=N_STEPS, verbose=True):
    """Run the MCMC over many stars in parallel (joblib) and append one summary row per star
    to out_path every checkpoint_every stars. Stars already in out_path are skipped, so an
    interrupted run resumes where it stopped. Each star gets its own seed (rng_seed, source_id)."""
    from joblib import Parallel, delayed
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        with open(out_path, newline="") as fh:
            done = {int(r["source_id"]) for r in csv.DictReader(fh)}
    todo = [s for s in stars if int(s["source_id"]) not in done]
    if verbose:
        print(f"{len(done)} already done, {len(todo)} to run")
    t0 = time.time()
    for i in range(0, len(todo), checkpoint_every):
        chunk = todo[i:i + checkpoint_every]
        rows = Parallel(n_jobs=n_jobs)(delayed(_one_star)(s, predictors, rng_seed, n_steps) for s in chunk)
        new_file = not out_path.exists()
        with open(out_path, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
            if new_file:
                wr.writeheader()
            wr.writerows({k: r[k] for k in _SUMMARY_FIELDS} for r in rows)
        if verbose:
            n_done = i + len(chunk)
            el = time.time() - t0
            print(f"  {n_done}/{len(todo)} stars, {el / 60:.1f} min elapsed, "
                  f"~{el / n_done * (len(todo) - n_done) / 60:.1f} min left")
    return out_path
