"""Helper functions for Lab 4: dormant black hole candidates from Gaia DR3 summary statistics.

Replicates the method of Muller-Horn et al. (A&A 709, A62, 2026; arXiv:2510.05982):
infer the mass of an unseen companion from two numbers Gaia publishes for every star,
the astrometric RUWE and the radial-velocity scatter (radial_velocity_error), using a
forward model + MCMC.

Pipeline:
    1. ADQL query builders + cached archive download (filtering happens on the archive side)
    2. make_obs_setup: per-star simulated observing setup (scan times, scan angles, parallax
       factors, RV epochs) and FIXED noise draws, so the likelihood is deterministic
    3. predict_ruwe / predict_sigma_rv: forward models, vectorised over many thetas at once
    4. log-likelihood in log space (paper Eq. for lnL), uniform priors, emcee + our own MH
    5. injection-recovery, batch running with checkpoints, contaminant filters

Deviations from the paper (state these in the presentation):
    - primary mass: Gaia FLAME mass (fallback: g R^2 / G from GSP-Phot), not their XGBoost model
    - Teff cut: GSP-Phot Teff, not Zhang et al. (2023)
    - scanning law: no gaiamock. Each star's observing pattern is simulated from its own DR3 statistics
      (number of transits, visibility periods, scan-angle moments k=1..4; scan="dr3stats"), with
      parallax factors computed analytically. From DR4 the real pattern can be used (scan="epochs").
    - per-epoch RV noise vs grvs_mag: our assumption (the paper does not quote one)
    - ellipsoidal filter: leading Morris & Naftilan term only, assumed u and tau
    - parallax: fixed at the catalogue value here; the published paper (v2) samples it as a free
      parameter, which cut their candidate list from 556 to 389 (lab4_dr4's epoch fit does sample it)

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
FLUX_RATIO = 0.0               # dark companion: no light from the companion

# Sampler (paper Sect. 5)
N_WALKERS = 32
N_STEPS = 2500
N_BURN = 500
SEC_PER_STAR = 10.0            # paper's quoted cost per star per CPU core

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

# Funnel numbers reported in the paper, for comparison in Task 2
PAPER_FUNNEL = {"step1_giants": 3_375_482, "step2_ruwe_rvamp": 37_421, "step3_zhang": 21_028,
                "mco_ge_3": 1_088, "final_published": 389}
# Published-version contaminant cuts applied to the 1,088 stars with Mco_mean >= 3 Msun
PAPER_CUTS_REMOVED = {"A_sigrv": 56, "B_parallax": 63, "C_known_variables": 35,
                      "C_photvar": 233, "D_nss": 312}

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

# =============================================================== data ingestion  [DONE]
GAIA_COLUMNS = [
    "g.source_id", "g.ra", "g.dec", "g.parallax", "g.parallax_over_error", "g.pmra", "g.pmdec",
    "g.phot_g_mean_mag", "g.phot_bp_mean_mag", "g.bp_rp", "g.ruwe", "g.astrometric_n_good_obs_al",
    "g.ipd_frac_multi_peak", "g.radial_velocity", "g.radial_velocity_error", "g.rv_nb_transits",
    "g.rv_amplitude_robust", "g.rv_method_used", "g.grvs_mag", "g.phot_g_n_obs",
    "g.phot_g_mean_flux_over_error", "g.non_single_star",
    # observing pattern, used to simulate each star's own scanning law (scan="dr3stats")
    "g.astrometric_matched_transits", "g.visibility_periods_used",
    "g.scan_direction_strength_k1", "g.scan_direction_strength_k2", "g.scan_direction_strength_k3",
    "g.scan_direction_strength_k4", "g.scan_direction_mean_k1", "g.scan_direction_mean_k2",
    "g.scan_direction_mean_k3", "g.scan_direction_mean_k4",
    # Simplification of the paper's XGBoost masses: Gaia's own FLAME / GSP-Phot parameters
    "ap.mass_flame", "ap.radius_flame", "ap.radius_gspphot", "ap.teff_gspphot",
    "ap.logg_gspphot", "ap.mh_gspphot", "ap.distance_gspphot",
]


def _where_clause(cuts, include_step2=True):
    """ADQL WHERE clause implementing the paper's step-1 (and optionally step-2) cuts."""
    c = cuts
    clauses = [
        "g.parallax > 0",
        f"g.phot_g_mean_mag + 5*LOG10(g.parallax/100) < {c['abs_g_max']}",
        f"g.bp_rp > {c['bp_rp_min']}",
        "g.ipd_frac_multi_peak = 0",
        "g.rv_method_used = 1",
        f"g.grvs_mag <= {c['grvs_max']}",
    ]
    if include_step2:
        clauses += [f"g.ruwe > {c['ruwe_min']}", f"g.rv_amplitude_robust > {c['rv_amp_min']}"]
    return "\n  AND ".join(clauses)


def build_parent_query(cuts=None, include_step2=True, extra_where=None):
    """ADQL that does the selection on the archive side, so you download ~10^4 rows, not 10^9.

    LEFT JOIN on gaiadr3.astrophysical_parameters brings in FLAME mass and GSP-Phot Teff.
    extra_where: optional extra ADQL condition string (e.g. a source_id range for chunking).
    """
    cuts = {**CUTS_PAPER, **(cuts or {})}
    where = _where_clause(cuts, include_step2)
    if extra_where:
        where += f"\n  AND {extra_where}"
    return (
        "SELECT " + ", ".join(GAIA_COLUMNS) + "\n"
        "FROM gaiadr3.gaia_source AS g\n"
        "LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id\n"
        f"WHERE {where}"
    )


def build_count_query(cuts=None, include_step2=False):
    """COUNT(*) version, for checking funnel numbers without downloading 3.4M rows."""
    cuts = {**CUTS_PAPER, **(cuts or {})}
    return ("SELECT COUNT(*) AS n\nFROM gaiadr3.gaia_source AS g\n"
            f"WHERE {_where_clause(cuts, include_step2)}")


def build_id_query(source_ids):
    """Fetch the same columns for a list of source_ids (known BHs, paper's catalogue subset)."""
    ids = ", ".join(str(int(s)) for s in source_ids)
    return ("SELECT " + ", ".join(GAIA_COLUMNS) + "\n"
            "FROM gaiadr3.gaia_source AS g\n"
            "LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id\n"
            f"WHERE g.source_id IN ({ids})")


# Where to send ADQL queries. "auto" tries ESA first, then the official partner mirrors, which serve
# the same gaiadr3 tables. (ESA's archive goes down for a few days before DR4 on 2 Dec 2026.)
TAP_MIRRORS = {"ari": "https://gaia.ari.uni-heidelberg.de/tap",      # Astronomisches Rechen-Institut
               "aip": "https://gaia.aip.de/tap"}                      # Leibniz-Institut fuer Astrophysik
GAIA_SERVICE = "auto"          # or "esa", "ari", "aip"


_NO_AP = set()       # mirrors that rejected the astrophysical_parameters join in this session


def _strip_ap_join(query):
    """Same query without the astrophysical_parameters join, for a mirror that lacks that table."""
    import re
    q = re.sub(r",\s*ap\.\w+", "", query)
    q = re.sub(r"\n?LEFT JOIN gaiadr3\.astrophysical_parameters AS ap ON [^\n]*", "", q)
    return q


_DOWN = set()        # services that failed with a maintenance / connection error this session


def _query_esa(query):
    """ESA archive via astroquery. astroquery prints the whole HTML page when the archive is down;
    that output is swallowed here and only a one-line error is reported."""
    import contextlib
    import io
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    import logging
    buf = io.StringIO()
    try:
        from astroquery import log as aq_log
        aq_log.setLevel("CRITICAL")                  # astroquery logs the whole HTML page on failure
    except Exception:
        pass
    logging.getLogger("astroquery").setLevel(logging.CRITICAL)
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            return Gaia.launch_job_async(query).get_results()
        except Exception as err:
            if "maintenance" in buf.getvalue().lower():
                raise ConnectionError("ESA Gaia archive is down for maintenance") from None
            raise


class _TimeoutSession:
    """requests.Session whose calls time out (pyvo's own session waits forever)."""
    def __new__(cls, timeout_s):
        import requests

        class S(requests.Session):
            def request(self, *a, **k):
                k.setdefault("timeout", timeout_s)
                return super().request(*a, **k)
        return S()


def _query_mirror_sync(url, query, timeout_s=120):
    """Synchronous TAP query: answered directly, bypassing the async job queue. Only for queries
    that finish in seconds (source_id lookups); the server cuts off long sync queries."""
    import pyvo
    tap = pyvo.dal.TAPService(url, session=_TimeoutSession(timeout_s))
    res = tap.run_sync(query, maxrec=10_000_000)
    tbl = res.to_table()
    tbl.meta["truncated"] = getattr(res, "query_status", "OK") == "OVERFLOW"
    for c in tbl.colnames:
        low = c.lower().split(".")[-1]
        if low != c and low not in tbl.colnames:
            tbl.rename_column(c, low)
    return tbl


def _query_mirror(url, query, timeout_s=4 * 3600, job_file=None, poll_s=30, verbose=True):
    """Async TAP query on a mirror, with progress messages and RESUME.

    The job id is saved in job_file as soon as the server accepts the job. If the wait is interrupted
    (stop button, closed laptop, crash), the job keeps running on the server, and the next call with the
    same query re-attaches to it instead of starting the full-catalogue scan again."""
    import json
    import pyvo
    qh = _query_hash(query)
    job = None
    if job_file is not None and Path(job_file).exists():
        try:
            info = json.loads(Path(job_file).read_text())
            if info.get("service_url") == url and info.get("query_hash") == qh:
                cand = pyvo.dal.AsyncTAPJob(info["job_url"])
                if cand.phase not in ("ERROR", "ABORTED", "ARCHIVED"):
                    job = cand
                    if verbose:
                        print(f"  re-attaching to the job submitted {info.get('submitted_utc', '?')[:16]} UTC "
                              f"(phase {cand.phase})")
        except Exception as err:          # job expired / server forgot it -> submit a new one
            if verbose:
                print(f"  could not re-attach to the saved job ({type(err).__name__}); submitting a new one")
            job = None
    if job is None:
        import datetime
        tap = pyvo.dal.TAPService(url)
        job = tap.submit_job(query, maxrec=10_000_000)
        job.run()
        if job_file is not None:
            Path(job_file).parent.mkdir(parents=True, exist_ok=True)
            Path(job_file).write_text(json.dumps(dict(
                service_url=url, job_url=job.url, query_hash=qh,
                submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="minutes"))))
        if verbose:
            print("  job accepted (QUEUED = waiting for a free slot on the server, EXECUTING = running). "
                  "Interrupting is safe: re-running the cell resumes this job.")
    t0 = time.monotonic()
    last_msg = -1e9
    while True:
        phase = job.phase
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
        el = time.monotonic() - t0
        if el > timeout_s:
            raise TimeoutError(f"job still {phase} after {el / 60:.0f} min (it keeps running; re-run later to resume)")
        if verbose and el - last_msg >= 60:
            print(f"  ... {phase}, {el / 60:.0f} min waited this session")
            last_msg = el
        time.sleep(poll_s)
    job.raise_if_error()
    res = job.fetch_result()
    overflow = getattr(res, "query_status", "OK") == "OVERFLOW"
    if overflow:
        print("  warning: the mirror truncated the result (row limit); narrow the query or chunk it")
    tbl = res.to_table()
    tbl.meta["truncated"] = overflow
    try:
        job.delete()
    except Exception:
        pass
    if job_file is not None and Path(job_file).exists():
        Path(job_file).unlink()
    for c in tbl.colnames:              # some mirrors return upper-case or schema-qualified names
        low = c.lower().split(".")[-1]
        if low != c and low not in tbl.colnames:
            tbl.rename_column(c, low)
    return tbl


OFFLINE = False      # True: never touch the network; only read cached files (use during the presentation)
AP_COLUMNS = ["mass_flame", "radius_flame", "radius_gspphot", "teff_gspphot", "logg_gspphot", "mh_gspphot",
              "distance_gspphot"]


def _query_hash(query):
    import hashlib
    return hashlib.sha1(" ".join(query.split()).encode()).hexdigest()[:12]


def _run_query(svc, q, job_file=None, sync_first=False, max_wait_s=None):
    if svc == "esa":
        return _query_esa(q)
    if sync_first:
        try:
            return _query_mirror_sync(TAP_MIRRORS[svc], q)
        except Exception as err:
            print(f"  {svc} quick (sync) query failed ({type(err).__name__}); trying a queued job")
    return _query_mirror(TAP_MIRRORS[svc], q, job_file=job_file,
                         timeout_s=max_wait_s if max_wait_s is not None else 4 * 3600)


def _atomic_write(tbl, cache_path):
    """Write to a temporary file, then rename: an interrupted download never leaves a half-written cache."""
    import os
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.stem + ".partial" + cache_path.suffix)
    tbl.write(tmp, overwrite=True)
    os.replace(tmp, cache_path)


def fetch_gaia(query, cache_path, overwrite=False, verbose=True, service=None, sync_first=False,
               max_wait_s=None):
    """Run an ADQL query (async) and cache the result as .ecsv; later runs read the cache.

    Queries once per (query, file): the cache records a hash of the query, so
      - same query, cache present  -> read the cache, no network
      - query CHANGED since caching -> re-query (old file kept as .old.ecsv); with lu.OFFLINE = True
                                       the old cache is returned with a warning instead
      - lu.OFFLINE = True and no cache -> error (nothing is downloaded during a talk)
      - a mirror job that was interrupted -> re-attached on the next call (the server kept running it)
    Also recorded in the file: which service answered, whether the astrophysical_parameters join was
    included, whether the service truncated the result, and when it was fetched.

    service: "esa", "ari", "aip", or "auto" (default, lu.GAIA_SERVICE): ESA first, then the mirrors.
    sync_first: try a quick synchronous query first (bypasses a jammed job queue; for ID lookups).
    max_wait_s: give up waiting for a queued mirror job after this many seconds (the job keeps
        running server-side and is resumed next time); raises RuntimeError, so optional steps can skip.
    If a mirror rejects the astrophysical_parameters join, the query is retried without it; add those
    columns later with add_astrophysical_parameters() instead of re-querying everything.
    """
    from astropy.table import Table
    import datetime
    cache_path = Path(cache_path)
    qh = _query_hash(query)

    if cache_path.exists() and not overwrite:
        tbl = Table.read(cache_path)
        old = tbl.meta.get("query_hash")
        if old in (None, qh) or OFFLINE:
            if old not in (None, qh):
                print(f"WARNING {cache_path.name}: query changed since this file was cached, "
                      f"but lu.OFFLINE = True, so using the old data")
            if verbose:
                m = tbl.meta
                print(f"loading cached {cache_path.name} ({len(tbl):,} rows from {m.get('gaia_service', '?')}, "
                      f"{m.get('fetched_utc', '?')[:16]}{'' if m.get('ap_included', True) else ', no astrophysical_parameters'}"
                      f"{', TRUNCATED' if m.get('truncated') else ''})")
            return tbl
        if verbose:
            print(f"{cache_path.name}: the query changed since it was cached -> re-querying "
                  f"(the old file is kept until the new download succeeds, then saved as "
                  f"{cache_path.stem}.old{cache_path.suffix})")
        replace_old = True
    else:
        replace_old = False

    if OFFLINE:
        raise RuntimeError(f"lu.OFFLINE = True and {cache_path.name} is not cached: set lu.OFFLINE = False to download")

    service = service or GAIA_SERVICE
    order = ["esa", "ari", "aip"] if service == "auto" else [service]
    errors, tbl, used_q = [], None, None
    t0 = time.time()
    for svc in order:
        if svc in _DOWN and len(order) > 1:
            continue
        attempts = [query, _strip_ap_join(query)] if (svc != "esa" and "astrophysical_parameters" in query) else [query]
        if svc in _NO_AP and len(attempts) == 2:
            attempts = attempts[1:]                     # this mirror already rejected the join this session
        for q in attempts:
            try:
                if verbose:
                    print(f"querying {svc}{' (without astrophysical_parameters)' if q is not query else ''} ...")
                tbl, used_q = _run_query(svc, q, job_file=cache_path.with_name(cache_path.stem + f".{svc}.job.json"),
                                         sync_first=sync_first, max_wait_s=max_wait_s), q
                if q is not query and "astrophysical_parameters" in query:
                    _NO_AP.add(svc)
                break
            except Exception as err:
                msg = str(err).strip().splitlines()[0][:160] if str(err).strip() else type(err).__name__
                errors.append(f"{svc}: {type(err).__name__}: {msg}")
                if verbose:
                    print(f"  {svc} failed: {type(err).__name__}: {msg}")
                if isinstance(err, ConnectionError) or "maintenance" in msg.lower():
                    _DOWN.add(svc)          # don't retry (and re-print) a service that is down
                    break
                if isinstance(err, TimeoutError):
                    break
        if tbl is not None:
            break
    if tbl is None:
        raise RuntimeError("every Gaia service failed:\n  " + "\n  ".join(errors) +
                           ("\n(the previously cached file is untouched)" if cache_path.exists() else ""))

    tbl.meta.update(query_hash=qh, query=" ".join(query.split()), gaia_service=svc,
                    ap_included=bool(used_q is query and "astrophysical_parameters" in query) or
                                "astrophysical_parameters" not in query,
                    truncated=bool(tbl.meta.get("truncated", False)),
                    fetched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="minutes"))
    if tbl.meta["truncated"]:
        print("WARNING: the service truncated this result; it is cached but flagged TRUNCATED")
    if replace_old and cache_path.exists():
        import shutil
        shutil.copy2(cache_path, cache_path.with_name(cache_path.stem + ".old" + cache_path.suffix))
    _atomic_write(tbl, cache_path)
    if verbose:
        print(f"{len(tbl):,} rows from {svc} in {time.time() - t0:.0f} s -> {cache_path.name}")
    return tbl


# DR3 source_id = HEALPix level-12 index * 2^35 + ..., so source_id ranges are sky patches
SOURCE_ID_MAX = 12 * 4**12 * 2**35


def source_id_chunks(n_chunks):
    """Equal-area sky chunks as (lo, hi) source_id ranges covering all of DR3."""
    edges = np.linspace(0, SOURCE_ID_MAX, n_chunks + 1).astype(np.int64)
    return list(zip(edges[:-1], edges[1:]))


def _combine_chunks(paths, cache_path, meta):
    from astropy.table import Table, vstack
    parts = [Table.read(p) for p in paths]
    parts = [t for t in parts if len(t)]
    out = vstack(parts, metadata_conflicts="silent") if parts else Table.read(paths[0])
    out.meta.clear()
    out.meta.update(meta)
    out.meta["gaia_service"] = ",".join(sorted({str(Table.read(p).meta.get("gaia_service", "?")) for p in paths}))
    out.meta["ap_included"] = all(Table.read(p).meta.get("ap_included", True) for p in paths)
    out.meta["truncated"] = any(Table.read(p).meta.get("truncated", False) for p in paths)
    _atomic_write(out, Path(cache_path))
    return out


def fetch_gaia_by_ids(source_ids, cache_path, chunk=500, verbose=True, service=None, max_wait_s=900):
    """Fetch the standard columns for a list of source_ids (e.g. the paper's 21,028 stars).

    Lookups by source_id use the database index, so each chunk takes seconds instead of a scan of
    all 1.8 billion rows. Every chunk is cached as it arrives (data/chunks/), so an interrupted run
    resumes where it stopped; the combined table is written to cache_path."""
    from astropy.table import Table
    cache_path = Path(cache_path)
    ids = sorted({int(x) for x in np.asarray(source_ids)})
    tag = _query_hash(",".join(map(str, ids)))
    if cache_path.exists():
        t = Table.read(cache_path)
        if t.meta.get("ids_hash") == tag:
            if verbose:
                print(f"loading cached {cache_path.name} ({len(t):,} rows)")
            return t
    cdir = cache_path.parent / "chunks"
    groups = [ids[i:i + chunk] for i in range(0, len(ids), chunk)]
    paths = []
    t0 = time.time()
    for k, g in enumerate(groups):
        p = cdir / f"{cache_path.stem}_ids{k:03d}_{tag}.ecsv"
        if verbose and not p.exists():
            print(f"chunk {k + 1}/{len(groups)} ({len(g)} ids), {time.time() - t0:.0f} s elapsed")
        fetch_gaia(build_id_query(g), p, verbose=False, service=service, sync_first=True, max_wait_s=max_wait_s)
        paths.append(p)
    out = _combine_chunks(paths, cache_path, dict(ids_hash=tag, sample="by_source_id", n_requested=len(ids)))
    if verbose:
        print(f"{len(out):,} of {len(ids):,} sources found, {time.time() - t0:.0f} s -> {cache_path.name}")
    return out


def fetch_gaia_chunked(build_query, cache_path, n_chunks=24, verbose=True, service=None):
    """Run a full-catalogue selection as n_chunks sky patches (source_id ranges).

    build_query(extra_where) must return the ADQL, e.g.
        lambda w: build_parent_query(cuts=..., extra_where=w)
    Each patch is a smaller job that finishes well inside the server's time limit, progress is
    printed per patch, and every patch is cached as it finishes, so stopping and re-running
    resumes at the next unfinished patch."""
    from astropy.table import Table
    cache_path = Path(cache_path)
    tag = _query_hash(build_query("1=1") + f"|{n_chunks}")
    if cache_path.exists():
        t = Table.read(cache_path)
        if t.meta.get("chunked_hash") == tag:
            if verbose:
                print(f"loading cached {cache_path.name} ({len(t):,} rows)")
            return t
    cdir = cache_path.parent / "chunks"
    paths = []
    t0 = time.time()
    for k, (lo, hi) in enumerate(source_id_chunks(n_chunks)):
        p = cdir / f"{cache_path.stem}_sky{k:03d}_{tag}.ecsv"
        if verbose:
            done = "cached" if p.exists() else "querying"
            print(f"sky patch {k + 1}/{n_chunks}: {done} ({(time.time() - t0) / 60:.1f} min elapsed)")
        fetch_gaia(build_query(f"g.source_id >= {lo} AND g.source_id < {hi}"), p, verbose=False, service=service)
        paths.append(p)
    out = _combine_chunks(paths, cache_path, dict(chunked_hash=tag, sample="full_selection", n_chunks=n_chunks))
    if verbose:
        print(f"{len(out):,} rows from {n_chunks} patches in {(time.time() - t0) / 60:.1f} min -> {cache_path.name}")
    return out


def parent_from_paper_catalogue(cat):
    """Build the replication sample directly from the paper's Zenodo catalogue: no archive needed.

    The CSV already holds what the forward model uses for each of the 21,028 stars (position,
    parallax, RUWE, RV error, RV amplitude, number of RV transits, magnitudes) plus the paper's own
    primary masses and radii. Three inputs are NOT in it and are approximated (state this):
      - astrometric_n_good_obs_al: phot_g_n_obs (both count CCD observations of the star)
      - grvs_mag: G - 1.3 (typical for red giants; only sets the assumed per-epoch RV noise)
      - per-star scan statistics: absent, so the scan pattern falls back to scan="synthetic"
    Replace with the archive route (fetch_gaia_by_ids) when ESA / ARI respond."""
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
    t["radius_gspphot"] = cat["radius"]           # the paper's radius, used by the ellipsoidal filter
    t.meta.update(sample="paper_catalogue", gaia_service="paper CSV (no archive)", ap_included=False)
    return t


def attach_paper_masses(tbl, cat):
    """Add the paper's own primary masses (column paper_mass) to a sample, matched by source_id."""
    if cat is None or "paper_mass" in tbl.colnames:
        return tbl
    m = {int(a): float(b) for a, b in zip(cat["source_id"], cat["mass"])}
    tbl["paper_mass"] = np.array([m.get(int(s), np.nan) for s in tbl["source_id"]])
    return tbl


def add_astrophysical_parameters(tbl, cache_path=None, service=None, chunk=2000, verbose=True):
    """Contingency for a sample fetched from a mirror WITHOUT gaiadr3.astrophysical_parameters:
    fetch only those columns for the source_ids already in hand (small queries, ~20 for 37k stars)
    and merge them in, instead of re-running the whole selection. Saves back to cache_path.
    Run it once ESA's archive is back (after the DR4 release) or if another mirror has the table."""
    from astropy.table import Table, vstack, join
    if all(c in tbl.colnames for c in AP_COLUMNS):
        if verbose:
            print("astrophysical_parameters columns already present")
        return tbl
    if OFFLINE:
        raise RuntimeError("lu.OFFLINE = True: not fetching astrophysical_parameters")
    ids = [int(x) for x in np.asarray(tbl["source_id"])]
    service = service or GAIA_SERVICE
    order = ["esa", "ari", "aip"] if service == "auto" else [service]
    last_err = None
    for svc in order:
        try:
            parts = []
            for i in range(0, len(ids), chunk):
                q = ("SELECT source_id, " + ", ".join(AP_COLUMNS) + " FROM gaiadr3.astrophysical_parameters "
                     f"WHERE source_id IN ({', '.join(map(str, ids[i:i + chunk]))})")
                parts.append(_run_query(svc, q))
            ap = vstack(parts) if parts else Table()
            break
        except Exception as err:
            last_err = err
            if verbose:
                print(f"  {svc} failed: {type(err).__name__}: {str(err)[:120]}")
            ap = None
    if ap is None:
        raise RuntimeError(f"astrophysical_parameters unavailable from every service ({last_err})")
    keep = [c for c in tbl.colnames if c not in AP_COLUMNS]
    out = join(tbl[keep], ap[["source_id"] + [c for c in AP_COLUMNS if c in ap.colnames]],
               keys="source_id", join_type="left")
    out.meta.update(tbl.meta)
    out.meta.update(ap_included=True, ap_added_from=svc)
    if cache_path is not None:
        _atomic_write(out, Path(cache_path))
    if verbose:
        print(f"added astrophysical_parameters from {svc} for {len(ap):,} of {len(tbl):,} stars")
    return out


def cache_info(data_dir=None):
    """One line per cached Gaia query: rows, service, date, and whether it is complete."""
    from astropy.table import Table
    data_dir = Path(data_dir or DATA_DIR)
    for f in sorted(data_dir.glob("*.ecsv")):
        if ".partial" in f.name or ".old" in f.name:
            continue
        try:
            t = Table.read(f)
        except Exception as err:
            print(f"{f.name:40s} UNREADABLE ({type(err).__name__}) -> delete it and re-run its cell")
            continue
        m = t.meta
        flags = []
        if m.get("ap_included") is False:
            flags.append("no astrophysical_parameters")
        if m.get("truncated"):
            flags.append("TRUNCATED")
        print(f"{f.name:40s} {len(t):>9,} rows  {str(m.get('gaia_service', '-')):5s} "
              f"{str(m.get('fetched_utc', '-'))[:16]:16s}  {'; '.join(flags) or 'ok'}")


def estimate_cost(n_stars, n_cores=8, sec_per_star=SEC_PER_STAR):
    """CPU budget for running the MCMC on n_stars."""
    cpu_h = n_stars * sec_per_star / 3600
    wall_h = cpu_h / n_cores
    print(f"{n_stars:,} stars x {sec_per_star:.0f} s = {cpu_h:,.1f} CPU-hours "
          f"-> {wall_h:,.1f} h wall-clock on {n_cores} cores")
    return cpu_h, wall_h


# =============================================================== small helpers
RSUN = 6.957e8
MEDIAN_GIANT_MASS = 1.3     # Msun, median of the paper's sample (fallback only)
MEDIAN_GIANT_RADIUS = 8.9   # Rsun, median of the paper's sample (fallback only)


def _col(tbl, name):
    """Column as a float array with masked/missing values -> NaN (works on astropy Tables)."""
    if name not in tbl.colnames:
        return np.full(len(tbl), np.nan)
    c = tbl[name]
    if hasattr(c, "filled"):          # masked column: cast to float FIRST (an int column can't hold NaN)
        return np.ma.asarray(c, dtype=float).filled(np.nan)
    return np.asarray(c, dtype=float)


def _val(x, default=np.nan):
    """Scalar from a table cell / masked value / None."""
    if x is None or np.ma.is_masked(x):
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


# =============================================================== primary mass
def estimate_primary_mass(tbl, fallback_mass=MEDIAN_GIANT_MASS):
    """Primary mass M_* [Msun] for every star; the paper FIXES M_* (it is not sampled).

    Order of preference:
      1. Gaia FLAME mass (mass_flame)
      2. M = g R^2 / G from GSP-Phot log g and radius (kept only if 0.5 < M < 8 Msun)
      3. the paper's median giant mass, 1.3 Msun
    Returns (mstar, used_fallback) where used_fallback marks stars without a FLAME mass.
    """
    m = _col(tbl, "mass_flame")
    used_fallback = ~np.isfinite(m)

    g_si = 10 ** (_col(tbl, "logg_gspphot") - 2.0)          # cgs log g -> m/s^2
    r_si = _col(tbl, "radius_gspphot") * RSUN
    m_grav = g_si * r_si**2 / G_SI / MSUN
    ok_grav = np.isfinite(m_grav) & (m_grav > 0.5) & (m_grav < 8.0)

    m = np.where(used_fallback & ok_grav, m_grav, m)
    m = np.where(np.isfinite(m), m, fallback_mass)
    return m, used_fallback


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
# Calibrate it in Task 5 from low-RUWE, low-RV-amplitude stars (see calibrate_rv_epoch_noise).
_GRVS_TAB = [6.0, 8.0, 10.0, 11.0, 12.0]
_SIG_EPOCH_TAB = [0.4, 0.5, 0.9, 1.3, 2.0]


def al_uncertainty_per_ccd(G):
    return np.interp(G, _G_TAB, _SIG_CCD_TAB)


def rv_epoch_noise(grvs_mag):
    return np.interp(grvs_mag, _GRVS_TAB, _SIG_EPOCH_TAB)


def calibrate_rv_epoch_noise(tbl, ruwe_max=1.1, rv_amp_max=5.0, nbins=6):
    """Invert the sigma_RV noise model on (probably) single stars to measure the per-epoch RV
    noise vs grvs_mag:  sigma_ep = sqrt((sigma_obs/1.07)^2 - 0.113^2) / sqrt(pi / 2N).
    Needs a table of low-RUWE stars (query them with ruwe < 1.1, rv_amplitude_robust < 5).
    Returns (grvs bin centres, median sigma_ep); pass them to set_rv_epoch_noise()."""
    sel = (_col(tbl, "ruwe") < ruwe_max) & (_col(tbl, "rv_amplitude_robust") < rv_amp_max)
    s = _col(tbl, "radial_velocity_error")[sel] / SIGRV_SB1_SCALE
    N = _col(tbl, "rv_nb_transits")[sel]
    g = _col(tbl, "grvs_mag")[sel]
    sig_ep = np.sqrt(np.clip(s**2 - SIGRV_FLOOR**2, 0, None)) / np.sqrt(np.pi / (2 * N))
    edges = np.quantile(g[np.isfinite(g)], np.linspace(0, 1, nbins + 1))
    centres = 0.5 * (edges[1:] + edges[:-1])
    meds = np.array([np.nanmedian(sig_ep[(g >= a) & (g < b)]) for a, b in zip(edges[:-1], edges[1:])])
    return centres, meds


def set_rv_epoch_noise(grvs_grid, sigma_grid):
    """Replace the assumed per-epoch RV noise curve (e.g. with calibrate_rv_epoch_noise output)."""
    global _GRVS_TAB, _SIG_EPOCH_TAB
    _GRVS_TAB, _SIG_EPOCH_TAB = list(grvs_grid), list(sigma_grid)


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


def scan_moments(psi, kmax=4):
    """(strengths, means_deg) of a set of scan angles, the same statistics DR3 publishes."""
    z = [np.mean(np.exp(1j * k * psi)) for k in range(1, kmax + 1)]
    return np.abs(z), np.array([np.rad2deg(np.angle(zk)) / k for k, zk in enumerate(z, start=1)])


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


def position_from_parallax_factors(ep, step_deg=2.0):
    """Recover (ra, dec) of a star from its DR4 epoch astrometry: the along-scan parallax factors
    depend only on time, scan angle and sky position, so a grid search + refinement finds the position
    (to ~0.05 deg) without any archive query."""
    jd, psi, plx, _ = epochs_to_transits(ep)
    f = lambda r, d: np.sum((parallax_factor_along_scan(jd, r, d, psi) - plx) ** 2)
    grid = [(r, d) for r in np.arange(0, 360, step_deg) for d in np.arange(-89, 90, step_deg)]
    r0, d0 = min(grid, key=lambda x: f(*x))
    fine = [(r, d) for r in np.arange(r0 - step_deg, r0 + step_deg, 0.05)
            for d in np.arange(max(-89.9, d0 - step_deg), min(89.9, d0 + step_deg), 0.05)]
    return min(fine, key=lambda x: f(*x))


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


def make_demo_star(G=10.5, parallax=1.0, ruwe=1.0, sigma_rv=0.3, n_obs_al=320, rv_nb_transits=18,
                   mstar=1.3, ra=270.0, dec=-30.0, source_id=1, scan="dr3stats",
                   matched_transits=38, visibility_periods=20, scan_strengths=(0.3, 0.4, 0.2, 0.15),
                   scan_means=(40.0, -20.0, 10.0, 5.0)):
    """A typical bright giant with made-up observables, for testing before real data arrive."""
    star = dict(source_id=source_id, ra=ra, dec=dec, parallax=parallax, phot_g_mean_mag=G,
                grvs_mag=G - 1.3, ruwe=ruwe, radial_velocity_error=sigma_rv,
                astrometric_n_good_obs_al=n_obs_al, rv_nb_transits=rv_nb_transits,
                rv_amplitude_robust=1.0, mstar=mstar, radius_gspphot=MEDIAN_GIANT_RADIUS,
                phot_g_n_obs=400, phot_g_mean_flux_over_error=3000.0, non_single_star=0,
                astrometric_matched_transits=matched_transits, visibility_periods_used=visibility_periods)
    for k in range(4):
        star[f"scan_direction_strength_k{k + 1}"] = scan_strengths[k]
        star[f"scan_direction_mean_k{k + 1}"] = scan_means[k]
    star["_setup"] = make_obs_setup(star, scan=scan)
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


# =============================================================== contaminant filters
def flag_sigma_rv_outliers(tbl, sim_rv_amp, sim_sigma_rv, nsig=3.0):
    """Cut A: radial_velocity_error inconsistent with rv_amplitude_robust.
    Fit ln(sigma_RV) = a + b ln(rv_amp) to SIMULATED BH binaries (e.g. the injection mocks),
    then flag observed stars more than nsig x (scatter of the fit) away. Paper removed 56."""
    x, y = np.log(np.asarray(sim_rv_amp)), np.log(np.asarray(sim_sigma_rv))
    ok = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    s = np.std(y[ok] - (a + b * x[ok]))
    r = np.log(_col(tbl, "radial_velocity_error")) - (a + b * np.log(_col(tbl, "rv_amplitude_robust")))
    return np.abs(r) > nsig * s


def flag_parallax_disagreement(tbl, plx_alt=None, factor=2.0):
    """Cut B: Gaia parallax vs an independent parallax differ by more than `factor`.
    Paper used Zhang+2023 XP parallaxes (removed 63). Default here: 1000 / distance_gspphot.
    Caveat: GSP-Phot uses the Gaia parallax as a prior, so this check is weaker than theirs.
    Stars without an alternative parallax are NOT flagged."""
    plx = _col(tbl, "parallax")
    alt = 1000.0 / _col(tbl, "distance_gspphot") if plx_alt is None else np.asarray(plx_alt, float)
    ratio = plx / alt
    return np.isfinite(ratio) & ((ratio > factor) | (ratio < 1 / factor))


ELL_U, ELL_TAU = 0.6, 0.5    # assumed limb- and gravity-darkening for a cool giant


def predicted_ellipsoidal_amplitude(P, mstar, m_co, radius_rsun, sin_i=1.0):
    """Cut C helper: leading term of Morris & Naftilan (1993),
        A ~ alpha2 (R/a)^3 q sin^2 i,   alpha2 = 0.15 (15 + u)(1 + tau) / (3 - u)
    with q = M_CO / M_*. The paper also keeps a (R/a)^5 term and Gomel+2021 coefficients;
    for detached orbits (R/a << 1) the leading term dominates. Paper assumes edge-on (sin i = 1).
    Returns a fractional flux amplitude (~ magnitudes for small values)."""
    a_rsun = (G_SI * (mstar + m_co) * MSUN * (P * DAY) ** 2 / (4 * np.pi**2)) ** (1 / 3) / RSUN
    alpha2 = 0.15 * (15 + ELL_U) * (1 + ELL_TAU) / (3 - ELL_U)
    return alpha2 * (radius_rsun / a_rsun) ** 3 * (m_co / mstar) * sin_i**2


def observed_photometric_amplitude(tbl):
    """A_obs = sqrt(2) sqrt(phot_g_n_obs) / phot_g_mean_flux_over_error  (paper Eq. 6)."""
    return np.sqrt(2) * np.sqrt(_col(tbl, "phot_g_n_obs")) / _col(tbl, "phot_g_mean_flux_over_error")


def flag_photometric_variables(tbl, noise_floor=0.127, P_col="P_50", m_col="Mco_50"):
    """Cut C: observed amplitude larger than ellipsoidal variation + 0.127 mag noise floor
    (paper removed 233 this way, plus 35 known eclipsing binaries / long-period variables;
    see build_variability_query for the latter)."""
    R = _col(tbl, "radius_gspphot")
    R = np.where(np.isfinite(R), R, _col(tbl, "radius_flame"))
    R = np.where(np.isfinite(R), R, MEDIAN_GIANT_RADIUS)
    A_pred = predicted_ellipsoidal_amplitude(_col(tbl, P_col), _col(tbl, "mstar"), _col(tbl, m_col), R)
    return observed_photometric_amplitude(tbl) > A_pred + noise_floor


def build_variability_query(source_ids):
    """Gaia DR3 variability classifications for the candidates (for the known EB / LPV part of cut C)."""
    ids = ", ".join(str(int(s)) for s in source_ids)
    return ("SELECT source_id, best_class_name, best_class_score\n"
            "FROM gaiadr3.vari_classifier_result\n"
            f"WHERE source_id IN ({ids})")


def flag_known_variables(tbl, vari_tbl, classes=("ECL", "LPV")):
    """Cut C (part 2): stars Gaia classifies as eclipsing binaries or long-period variables."""
    bad = {int(r["source_id"]) for r in vari_tbl if str(r["best_class_name"]).strip() in classes}
    return np.array([int(s) in bad for s in tbl["source_id"]])


def flag_has_nss_orbit(tbl):
    """Cut D: non_single_star > 0, i.e. already in a DR3 non-single-star catalogue (paper
    removed 312; this cut is also what removed Gaia BH2)."""
    return _col(tbl, "non_single_star") > 0
