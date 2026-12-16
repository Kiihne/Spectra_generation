#!/usr/bin/env python3
"""
Finds the top N most-accreting massive black holes (M_BH >= MIN_BH_MASS,
host galaxy R50_kpc <= MAX_R50_KPC) at z≈10, ranked by accretion rate,
computes each host galaxy's composite (total) spectrum, and overlays all
N on one plot.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
from astropy.cosmology import Planck18 as cosmo
from unyt import Msun, yr, deg, km, s, cm, kelvin, Myr

from synthesizer.parametric import BlackHole, Galaxy, Stars, SFH, ZDist
from synthesizer.grid import Grid
from synthesizer.emission_models import Blackbody, IntrinsicEmission, UnifiedAGN, EmissionModel

# ==============================================================================
# CONFIG
# ==============================================================================
SUITE_PATHS = {
    "RP-NoFB":   dict(
        base="/Users/work/Documents/avery-SEEDZ/data/",
    ),
    "RP-WeakFB": dict(
        base="/Users/work/Documents/avery-SEEDZ/data/",
    ),
    "N1-NoFB":   dict(
        base="/Users/work/Documents/avery-SEEDZ/data/",
    ),
    "N1-VanFB":  dict(
        base="/Users/work/Documents/avery-SEEDZ/data/",
    ),
}
for _label, _paths in SUITE_PATHS.items():
    _paths["galaxy_catalog"] = _paths["base"] + "all_galaxy_properties.pkl"
    _paths["sink_pickle"] = _paths["base"] + "sink_particle.pkl"

# The specific (suite, gal_id) pairs you want spectra for
SELECTED_GALAXIES = [
    ("RP-NoFB",   "snap121_Subfind_0"),
    ("RP-NoFB",   "snap121_Subfind_1"),
    ("RP-WeakFB", "snap119_Subfind_0"),
    ("RP-WeakFB", "snap119_Subfind_1"),
    ("N1-NoFB",   "snap156_Subfind_0"),
    ("N1-VanFB",  "snap156_Subfind_0"),
]



SUITE = "Rarepreak_WeakFeedback"
BASE = "/Users/work/Documents/avery-SEEDZ/data/"
GALAXY_CATALOG_PATH = BASE + "all_galaxy_properties.pkl"
SINK_PICKLE_PATH     = BASE + "sink_particle.pkl"
GRID_DIR = "/Volumes/MAIN/grids/"
OUTPUT_DIR            = "/Users/work/Documents/avery-SEEDZ/ouput/"

TARGET_REDSHIFT = 10.0
Z_TOLERANCE     = 7.5     #add 5 for RP runs!
N_GALAXIES      = 2
COMPACTNESS_FIELD = "R50_kpc"
SKIP_ZERO_ACCRETION = True  # exclude hand-picked galaxies with Mdot == 0 from the plot
HUBBLE_PARAMETER = 0.6774
CODE_MASS_TO_MSUN = 1e10 / HUBBLE_PARAMETER

METALLICITY_MIN = 0.0001
METALLICITY_MAX = 0.01

NLR_DENSITY_DEFAULT = 8.51473   # cm^-3
NLR_VDISP_DEFAULT   = 9.71258   # km/s

#COLORS = ['crimson', 'royalblue', 'darkorange', 'seagreen', 'purple']


from astropy.io import fits
from astropy.cosmology import Planck18 as cosmo

# Observed comparison spectra: add/remove entries here as needed.
# path      -> path to the .spec.fits file
# redshift  -> spectroscopic redshift of the object
# label     -> legend label
# color     -> matplotlib color for this observed spectrum
OBSERVED_SPECTRA = [
    dict(path="/Users/work/Documents/avery-SEEDZ/data/uncover_DR4_prism-clear_2561_15383.spec.fits",
         redshift=7.0422,
         bhmass=4e7, 
         label="Abell2744-QSO1",
         color="black"),
    dict(path="/Users/work/Documents/avery-SEEDZ/data/capers-cos10-v4_prism-clear_6368_119334.spec.fits",
     redshift=9.288,
     bhmass=3e8,
     label="CAPERS-LRD-z9",
     color="dimgray"),
    dict(path="/Users/work/Documents/avery-SEEDZ/data/mom-uds01-v4_prism-clear_5224_150135.spec.fits",
     redshift=7.7644,
     bhmass=2e6,   # ~10^6.3 Msun; paper's modeling gives a wide 1e5-1e7 range depending on line-broadening assumptions (resonant scattering vs. virial)
     label="MoM-BH*-1",
     color="darkgray"),
    # dict(path="./REPLACE_ME_2.spec.fits",
    #      redshift=REPLACE_ME,
    #      label="REPLACE_ME",
    #      color="dimgray"),
    # dict(path="./REPLACE_ME_3.spec.fits",
    #      redshift=REPLACE_ME,
    #      label="REPLACE_ME",
    #      color="darkgray"),
]


APPLY_PRISM_RESOLUTION = True  # convolve mock spectra to NIRSpec PRISM resolution before plotting

# Approximate NIRSpec PRISM resolving power R(lambda_obs), observed-frame microns.
# Source: JWST NIRSpec dispersers/filters documentation — PRISM R rises from ~30
# in the blue up to ~300 toward 5um. Treat as a rough guide; refine against the
# official curve if you need this to be precise rather than illustrative.
PRISM_R_CURVE = np.array([
    [0.60,  30],
    [1.00,  40],
    [2.00,  60],
    [3.00,  90],
    [4.00, 130],
    [5.00, 300],
])
# Rest-frame wavelength band definitions, in Angstrom: (label, lam_min, lam_max, color)
WAVELENGTH_BANDS = [
    ("UV",  1.0e3, 4.0e3, "blue"),
    ("Optical", 4.0e3, 8.0e3, "teal"),
    ("IR",  8.0e3, 2.0e5, "firebrick"),
    ("FIR", 2.0e5, 1.0e6, "tab:purple"),
]

# Prominent emission lines to mark: (label, rest-frame wavelength in Angstrom)
EMISSION_LINES = [
    (r"Ly$\alpha$", 1215.7),
    ("C IV", 1549.0),
    ("Mg II", 2798.0),
    ("[O II]", 3727.0),
    (r"H$\beta$", 4861.0),
    ("[O III]", 5007.0),
    (r"H$\alpha$", 6563.0),
]

def load_observed_lrd_spectrum(path, z):
    with fits.open(path) as hdul:
        data = hdul[1].data
        wave_um = data['wave']       # observed-frame, microns
        flux_ujy = data['flux']      # microjansky

    valid = np.isfinite(flux_ujy) & np.isfinite(wave_um)
    wave_um, flux_ujy = wave_um[valid], flux_ujy[valid]

    # rest-frame wavelength in Angstrom
    lam_rest_A = (wave_um * 1e4) / (1 + z)

    # convert observed f_nu (uJy) -> rest-frame nu*L_nu (erg/s)
    nu_obs = 2.998e14 / wave_um              # Hz (c in um/s / wave in um)
    f_nu_cgs = flux_ujy * 1e-29              # uJy -> erg/s/cm^2/Hz
    d_L_cm = cosmo.luminosity_distance(z).to('cm').value
    nulnu = 4 * np.pi * d_L_cm**2 * nu_obs * f_nu_cgs

    # keep only positive values for log-log plotting
    pos = nulnu > 0
    return lam_rest_A[pos], nulnu[pos]


# ==============================================================================
# SELECTION
# ==============================================================================
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

MAX_R50_KPC = 1.0  # LRDs are compact — only consider galaxies below this half-mass radius

def find_top_accreting_bhs(catalog, sinks, target_z, mass_threshold, n=5,
                            tol=Z_TOLERANCE, max_r50=MAX_R50_KPC):
    """Finds the n unique MBH-type sinks (deduped by sink_id) with
    bh_mass >= mass_threshold, hosted in a galaxy with R50_kpc <= max_r50,
    within tol of target_z, ranked by accretion_rate descending."""
    best_by_sink = {}
    for gal_id, gal in catalog.items():
        if abs(gal["Redshift"] - target_z) >= tol:
            continue

        r50 = gal.get(COMPACTNESS_FIELD)
        if r50 is None or r50 <= 0 or r50 > max_r50:
            continue

        for sink_id, sink_type in zip(gal["SinkIDs"], gal["SinkTypes"]):
            if sink_type != "MBH":
                continue
            if sink_id not in sinks:
                continue

            result = get_bh_mass_and_accretion(sinks[sink_id]["evolution"], target_z)
            if result is None:
                continue
            bh_mass, accretion_rate, actual_z = result

            if bh_mass < mass_threshold:
                continue

            if sink_id not in best_by_sink or accretion_rate > best_by_sink[sink_id]["accretion_rate"]:
                best_by_sink[sink_id] = {
                    "sink_id": sink_id,
                    "bh_mass": bh_mass,
                    "accretion_rate": accretion_rate,
                    "redshift": actual_z,
                    "gal_id": gal_id,
                    "gal": gal,   # full galaxy dict, needed by compute_total_spectrum (e.g. GasMetallicity_MW)
                    "stellar_mass": gal["PopIIIMass"] + gal["PopIIMass"],
                    "r50": r50,
                }

    candidates = list(best_by_sink.values())
    n_before_lineage_dedup = len(candidates)
    candidates = dedupe_by_galaxy_lineage(candidates)
    candidates.sort(key=lambda c: c["accretion_rate"], reverse=True)
    top = candidates[:n]

    print(f"\nTop {len(top)} accreting BHs "
          f"(M_BH >= {mass_threshold:.1e} Msun, R50 <= {max_r50} kpc, "
          f"|z-{target_z}|<{tol}, {len(candidates)} unique candidates found):")
    for c in top:
        print(f"  sink_id={c['sink_id']:>10}  M_BH={c['bh_mass']:.3e} Msun  "
              f"Mdot={c['accretion_rate']:.3e} Msun/yr  z={c['redshift']:.3f}  "
              f"R50={c['r50']:.4f} kpc  (from {c['gal_id']})")

    return top

def dedupe_by_galaxy_lineage(candidates):
    """Collapses candidates whose host galaxies share any SinkID — i.e. are
    the same physical galaxy tracked at different snapshots — down to the
    single best (highest accretion_rate) entry per lineage."""
    sink_sets = [set(c["gal"]["SinkIDs"]) for c in candidates]
    n = len(candidates)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if sink_sets[i] & sink_sets[j]:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(candidates[i])

    deduped = [max(group, key=lambda c: c["accretion_rate"]) for group in groups.values()]
    return deduped

def get_bh_mass_and_accretion(evolution, target_z):
    a_target = 1.0 / (1.0 + target_z)
    times = sorted(evolution.keys())
    if len(times) < 2:
        return None

    idx = min(range(len(times)), key=lambda i: abs(times[i] - a_target))
    if idx == 0:
        idx = 1

    mass_now  = evolution[times[idx]]["StellarMass"] * CODE_MASS_TO_MSUN
    mass_prev = evolution[times[idx - 1]]["StellarMass"] * CODE_MASS_TO_MSUN
    age_now   = cosmo.age(1 / times[idx] - 1).value
    age_prev  = cosmo.age(1 / times[idx - 1] - 1).value
    dt_yr = (age_now - age_prev) * 1e9

    acc_rate = (mass_now - mass_prev) / dt_yr if dt_yr > 0 else 0.0
    return mass_now, max(acc_rate, 0.0), 1 / times[idx] - 1


def most_massive_bh_in_galaxy(galaxy, sinks, target_z=TARGET_REDSHIFT):
    """Returns dict for the most massive MBH-type sink in this galaxy, or None."""
    best = None
    for sink_id, sink_type in zip(galaxy["SinkIDs"], galaxy["SinkTypes"]):
        if sink_type != "MBH":
            continue
        if sink_id not in sinks:
            continue
        result = get_bh_mass_and_accretion(sinks[sink_id]["evolution"], target_z)
        if result is None:
            continue
        bh_mass, accretion_rate, actual_z = result
        if best is None or bh_mass > best["bh_mass"]:
            best = {
                "sink_id": sink_id,
                "bh_mass": bh_mass,
                "accretion_rate": accretion_rate,
                "redshift": actual_z,
            }
    return best


MIN_STELLAR_MASS = 1e6   # Msun — adjust based on your resolution limit
MIN_BH_MASS      = 1e5   # Msun — excludes fresh, un-grown seeds
MIN_ACC_RATE = 1e-8      #0.01 #Msun/yr
def find_compact_galaxies_with_bh(catalog, sinks, target_z, n=N_GALAXIES, tol=Z_TOLERANCE):
    best_by_sink = {}
    printed_sinks = set()
    for gal_id, gal in catalog.items():
        if abs(gal["Redshift"] - target_z) >= tol:
            continue

        r50 = gal.get(COMPACTNESS_FIELD)
        if r50 is None or r50 <= 0:
            continue

        stellar_mass = gal["PopIIIMass"] + gal["PopIIMass"]
        if stellar_mass < MIN_STELLAR_MASS:
            continue

        bh, n_passed_mass = best_qualifying_bh_in_galaxy(
            gal, sinks, target_z, debug=True, printed_sinks=printed_sinks
        )
        if n_passed_mass > 0:
            print(f"r50 = {r50}, bhmass = {bh}")
        if bh is None:
            continue

        key = bh["sink_id"]
        if key not in best_by_sink or r50 < best_by_sink[key][1][COMPACTNESS_FIELD]:
            best_by_sink[key] = (gal_id, gal, bh)

    candidates = list(best_by_sink.values())
    print(f"\n[DEBUG] {len(candidates)} distinct qualifying BHs found "
          f"(need {n} for the plot)")
    for gal_id, gal, bh in sorted(candidates, key=lambda c: c[1][COMPACTNESS_FIELD]):
        print(f"  sink_id={bh['sink_id']:>10}  R50={gal[COMPACTNESS_FIELD]:.4f} kpc  "
              f"M_BH={bh['bh_mass']:.2e} Msun  Mdot={bh['accretion_rate']:.2e} Msun/yr  "
              f"(from {gal_id})")

    candidates.sort(key=lambda c: c[1][COMPACTNESS_FIELD])
    return candidates[:n]

def best_qualifying_bh_in_galaxy(galaxy, sinks, target_z=TARGET_REDSHIFT,
                                  min_bh_mass=MIN_BH_MASS, min_acc_rate=MIN_ACC_RATE,
                                  debug=False, printed_sinks=None):
    if printed_sinks is None:
        printed_sinks = set()

    best = None
    n_mbh_type = 0
    n_found_in_sinks = 0
    n_passed_mass = 0
    n_passed_acc = 0

    for sink_id, sink_type in zip(galaxy["SinkIDs"], galaxy["SinkTypes"]):
        if sink_type != "MBH":
            continue
        n_mbh_type += 1

        if sink_id not in sinks:
            continue
        n_found_in_sinks += 1

        result = get_bh_mass_and_accretion(sinks[sink_id]["evolution"], target_z)
        if result is None:
            continue
        bh_mass, accretion_rate, actual_z = result

        if bh_mass < min_bh_mass:
            continue
        n_passed_mass += 1

        if accretion_rate < min_acc_rate:
            if sink_id not in printed_sinks:
                print(f"    sink {sink_id}: bh_mass={bh_mass:.3e} Msun PASSED mass, "
                      f"accretion_rate={accretion_rate:.3e} Msun/yr FAILED accretion "
                      f"(need ≥{min_acc_rate}) [z={actual_z:.3f}]")
                printed_sinks.add(sink_id)
            continue
        n_passed_acc += 1

        if best is None or bh_mass > best["bh_mass"]:
            best = {
                "sink_id": sink_id,
                "bh_mass": bh_mass,
                "accretion_rate": accretion_rate,
                "redshift": actual_z,
            }

    if debug and n_passed_mass > 0:
        print(f"    [sink-scan] MBH-typed={n_mbh_type}, found-in-sinks-dict={n_found_in_sinks}, "
              f"passed-mass={n_passed_mass}, passed-accretion={n_passed_acc}")

    return best, n_passed_mass


def clip_value(val, vmin, vmax):
    return max(min(val, vmax), vmin)


# ==============================================================================
# SPECTRUM
# ==============================================================================
c_AA = 2.998e18

def to_nulnu(spec):
    lam_A = np.asarray(spec.lam.to('angstrom').value)
    lnu   = np.asarray(spec.lnu.value if hasattr(spec.lnu, 'value') else spec.lnu)
    return lam_A, np.maximum((c_AA / lam_A) * lnu, 1e-30)


def prism_resolution(lam_obs_um):
    """Interpolates NIRSpec PRISM resolving power R at given observed-frame
    wavelengths (microns). Flat extrapolation outside the tabulated range."""
    return np.interp(lam_obs_um, PRISM_R_CURVE[:, 0], PRISM_R_CURVE[:, 1])


def convolve_to_prism_resolution(lam_rest_A, nulnu, z, oversample=3):
    """
    Convolves a rest-frame model spectrum (lam_rest_A, nulnu) with the
    wavelength-dependent NIRSpec PRISM resolution as it would appear observed
    at redshift z, then converts the result back to rest-frame wavelength so
    it can be overplotted against the un-convolved mocks. nuLnu is redshift
    invariant, so only the wavelength axis needs converting.
    """
    lam_obs_A = lam_rest_A * (1.0 + z)

    # Resample onto a uniform log-wavelength grid (constant velocity per pixel) —
    # this makes the wavelength-dependent-R Gaussian kernel a well-defined width
    # in pixels at every point, rather than varying non-uniformly on a linear grid.
    n_pix = len(lam_obs_A) * oversample
    log_lam_grid = np.linspace(np.log10(lam_obs_A.min()), np.log10(lam_obs_A.max()), n_pix)
    lam_grid_A = 10 ** log_lam_grid
    nulnu_grid = np.interp(lam_grid_A, lam_obs_A, nulnu)

    # local resolving power -> local Gaussian sigma, in pixels of this log grid
    R = prism_resolution(lam_grid_A / 1e4)          # Angstrom -> microns
    sigma_v_kms = (299792.458 / R) / 2.3548          # FWHM = lambda/R -> Gaussian sigma, km/s
    dlog10lam = log_lam_grid[1] - log_lam_grid[0]
    sigma_pix = (sigma_v_kms / 299792.458) / np.log(10) / dlog10lam

    # Variable-width Gaussian convolution, done per-pixel since sigma changes
    # with wavelength (a single fixed-width np.convolve kernel won't work here).
    # Fine for spectra of this size; revisit if this becomes a bottleneck.
    nulnu_conv = np.zeros_like(nulnu_grid)
    kernel_halfwidth = 5  # in units of local sigma
    for i in range(n_pix):
        sig = sigma_pix[i]
        if sig <= 0:
            nulnu_conv[i] = nulnu_grid[i]
            continue
        lo = max(0, int(i - kernel_halfwidth * sig))
        hi = min(n_pix, int(i + kernel_halfwidth * sig) + 1)
        offsets = np.arange(lo, hi) - i
        kernel = np.exp(-0.5 * (offsets / sig) ** 2)
        kernel /= kernel.sum()
        nulnu_conv[i] = np.sum(nulnu_grid[lo:hi] * kernel)

    lam_rest_conv_A = lam_grid_A / (1.0 + z)
    return lam_rest_conv_A, nulnu_conv


def compute_total_spectrum(gal_props, bh_info, uni_model, uni_model_total,
                            stellar_model, sps_grid, sfh):
    metallicity = clip_value(gal_props["GasMetallicity_MW"], METALLICITY_MIN, METALLICITY_MAX)
    stellar_mass = gal_props["PopIIIMass"] + gal_props["PopIIMass"]

    bh = BlackHole(
        mass=bh_info["bh_mass"] * Msun,
        accretion_rate=bh_info["accretion_rate"] * Msun / yr,
        epsilon=0.10,
        inclination=30.0 * deg,
        spin=0.9,
        metallicity=metallicity,
        redshift=bh_info["redshift"],
        ionisation_parameter_blr=0.1,
        hydrogen_density_blr=1e11 * cm**-3,
        covering_fraction_blr=0.75,
        velocity_dispersion_blr=2800.0 * km / s,
        ionisation_parameter_nlr=0.01,
        hydrogen_density_nlr=NLR_DENSITY_DEFAULT * cm**-3,
        covering_fraction_nlr=0.1,
        velocity_dispersion_nlr=NLR_VDISP_DEFAULT * km / s,
        theta_torus=30.0 * deg,
    )
    bh.accretion_rate_eddington = float(bh.eddington_ratio)

    stars = Stars(
        log10ages=sps_grid.log10ages,
        metallicities=sps_grid.metallicities,
        sf_hist=sfh,
        metal_dist=ZDist.DeltaConstant(metallicity=gal_props["GasMetallicity_MW"]),
        initial_mass=stellar_mass * Msun,
    )

    galaxy = Galaxy(stars=stars, black_holes=bh, redshift=bh_info["redshift"])
    galaxy.get_spectra(uni_model_total)
    return to_nulnu(galaxy.spectra["total"])



_suite_cache = {}

def load_suite(suite_label):
    if suite_label not in _suite_cache:
        paths = SUITE_PATHS[suite_label]
        print(f"  Loading catalog + sinks for suite '{suite_label}'...")
        catalog = load_pickle(paths["galaxy_catalog"])
        sinks = load_pickle(paths["sink_pickle"])["data"]
        _suite_cache[suite_label] = (catalog, sinks)
    return _suite_cache[suite_label]


def select_manual_galaxies(selections, target_z=TARGET_REDSHIFT):
    """Builds candidate dicts (same shape find_top_accreting_bhs produces) for
    an explicit list of (suite_label, gal_id) pairs, using each galaxy's most
    massive MBH-type sink — no mass/accretion/R50 filtering, since these were
    hand-picked."""
    candidates = []
    for suite_label, gal_id in selections:
        catalog, sinks = load_suite(suite_label)
        if gal_id not in catalog:
            print(f"  [WARN] {gal_id} not found in suite '{suite_label}' — skipping")
            continue
        gal = catalog[gal_id]

        bh = most_massive_bh_in_galaxy(gal, sinks, target_z)
        if bh is None:
            print(f"  [WARN] no usable MBH sink found for {gal_id} in '{suite_label}' — skipping")
            continue

        candidates.append({
            "sink_id": bh["sink_id"],
            "bh_mass": bh["bh_mass"],
            "accretion_rate": bh["accretion_rate"],
            "redshift": bh["redshift"],
            "gal_id": gal_id,
            "gal": gal,
            "suite": suite_label,
            "stellar_mass": gal["PopIIIMass"] + gal["PopIIMass"],
            "r50": gal.get(COMPACTNESS_FIELD),
        })
    return candidates

def fmt_sci(val, sig=1):
    """Formats a number in scientific notation, e.g. 1.6e+08 -> 1.6e8,
    2.2e-07 -> 2.2e-7 — drops the '+' sign and any leading zeros in the
    exponent, keeping the sign only for negative exponents."""
    s = f"{val:.{sig}e}"
    mantissa, exp = s.split('e')
    sign = exp[0]
    digits = exp[1:].lstrip('0') or '0'
    return f"{mantissa}e{digits}" if sign == '+' else f"{mantissa}e-{digits}"

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("Loading galaxy catalog...")
    galaxy_catalog = load_pickle(GALAXY_CATALOG_PATH)
    print("Loading sink particle pickle...")
    sinks = load_pickle(SINK_PICKLE_PATH)["data"]

    #print(f"\nFinding top {N_GALAXIES} accreting BHs at z≈{TARGET_REDSHIFT} "
    #      f"(M_BH >= {MIN_BH_MASS:.1e} Msun, {COMPACTNESS_FIELD} <= {MAX_R50_KPC} kpc)...")
    #selected = find_top_accreting_bhs(galaxy_catalog, sinks, TARGET_REDSHIFT,
    #                                   mass_threshold=MIN_BH_MASS, n=N_GALAXIES,
    #                                   max_r50=MAX_R50_KPC)#
    #if len(selected) < N_GALAXIES:
    #    print(f"  [WARN] Only found {len(selected)} qualifying BHs")

    selected = select_manual_galaxies(SELECTED_GALAXIES, TARGET_REDSHIFT)
    if SKIP_ZERO_ACCRETION:
        n_before = len(selected)
        selected = [c for c in selected if c["accretion_rate"] > 0]
        n_skipped = n_before - len(selected)
        if n_skipped > 0:
            print(f"  [INFO] Skipped {n_skipped} galaxy(ies) with zero accretion rate")


    colors = mpl_cm.tab10(np.linspace(0, 1, len(selected)))
    for c, color in zip(selected, colors):
        print(f"  [{c['suite']}] {c['gal_id']}: {COMPACTNESS_FIELD}={c['r50']:.3f} kpc, "
              f"M*={c['stellar_mass']:.2e} Msun, M_BH={c['bh_mass']:.2e} Msun, "
              f"Mdot={c['accretion_rate']:.2e} Msun/yr")
    for c in selected:
        print(f"  {c['gal_id']}: {COMPACTNESS_FIELD}={c['r50']:.3f} kpc, "
              f"M*={c['stellar_mass']:.2e} Msun, M_BH={c['bh_mass']:.2e} Msun, "
              f"Mdot={c['accretion_rate']:.2e} Msun/yr")

    print("\nLoading grids...")
    nlr_temp = Grid("relagn_fixed_rad_efficiency_0.1_reduced_cloudy-c25.00-nlr_0.055res",
                     grid_dir=GRID_DIR)
    common_lam = nlr_temp.lam
    del nlr_temp

    nlr_grid = Grid("relagn_fixed_rad_efficiency_0.1_reduced_cloudy-c25.00-nlr_0.055res",
                     grid_dir=GRID_DIR, new_lam=common_lam)
    blr_grid = Grid("relagn_incident_fixed_rad_efficiency_0p1_reduced_cloudy-c25.00-blr_0.055res",
                     grid_dir=GRID_DIR, new_lam=common_lam)
    sps_grid = Grid("bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps.hdf5",
                     grid_dir=GRID_DIR, new_lam=common_lam)

    uni_model = UnifiedAGN(nlr_grid, blr_grid,
                            torus_emission_model=Blackbody(3000 * kelvin),
                            disc_transmission="weighted_combination",  # not "blr"
                            column_densities=25.0,
                            label="agn")
    stellar_model = IntrinsicEmission(sps_grid, fesc=0.0, label="stellar")
    sfh = SFH.Constant(max_age=200 * Myr)

    uni_model_total = EmissionModel(
        label="total",
        combine=(uni_model["agn"], stellar_model["nebular"]),
        emitter="galaxy",
    )

    print("\nComputing composite spectra...")
    fig, ax = plt.subplots(figsize=(20, 12))

    for c, color in zip(selected, colors):
        print(f"  Processing {c['gal_id']} (sink {c['sink_id']})...")
        lam, nulnu = compute_total_spectrum(
            c["gal"], c, uni_model, uni_model_total, stellar_model, sps_grid, sfh
        )
        if APPLY_PRISM_RESOLUTION:
            lam, nulnu = convolve_to_prism_resolution(lam, nulnu, z=c["redshift"])
            r50_pc = c["r50"] * 1000  # kpc -> pc
            #label = (f"[{c['suite']}] R50={r50_pc:.0f}pc\n"
            #         f"M*={c['stellar_mass']:.1e}  M$_{{BH}}$={c['bh_mass']:.1e}  "
            #         f"$\\dot{{M}}$={c['accretion_rate']:.1e}")
            label = (f"[{c['suite']}] R50={r50_pc:.0f}pc  "
                     f"M*={fmt_sci(c['stellar_mass'])}  "
                     f"M$_{{BH}}$={fmt_sci(c['bh_mass'])}  "
                     f"$\\dot{{M}}$={fmt_sci(c['accretion_rate'])}")
        ax.loglog(lam, nulnu, lw=1.6, color=color, label=label)



    # --- Observed spectra overlay (one or more) ---
    NORMALIZE = False  # flip on if the raw luminosities are too far apart to compare shape
    for obs in OBSERVED_SPECTRA:
        lam_obs, nulnu_obs = load_observed_lrd_spectrum(obs["path"], obs["redshift"])
        if NORMALIZE:
            # normalize to match the peak of the last computed simulated spectrum,
            # as a shape-only reference
            sim_peak = nulnu.max()
            nulnu_obs = nulnu_obs * (sim_peak / nulnu_obs.max())
        ax.loglog(lam_obs, nulnu_obs, lw=2.0, color=obs["color"], linestyle='--',
                  alpha=0.8, label=(f'{obs["label"]} (z={obs["redshift"]:.2f},'
                                   f'M$_{{BH}}$={obs["bhmass"]:.1e} M$_\\odot$)'))

    # --- Axis limits (fixed before adding bands/lines/annotations that use them) ---
    ax.set_xlim(1e3, 1e5)
    ax.set_ylim(1e42, 1e46)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    # --- Wavelength regime bands (UV / IR / FIR), drawn behind everything else ---
    for band_label, lam_lo, lam_hi, band_color in WAVELENGTH_BANDS:
        lo, hi = max(lam_lo, x_min), min(lam_hi, x_max)
        if lo >= hi:
            continue
        ax.axvspan(lo, hi, color=band_color, alpha=0.36, zorder=0, lw=0)
        # place the band label near the top of the axes, centered in the band (in log space)
        lam_mid = 10 ** (0.5 * (np.log10(lo) + np.log10(hi)))
        ax.annotate(band_label, xy=(lam_mid, y_min), xytext=(0, 6),
                    textcoords="offset points", ha='center', va='bottom',
                    fontsize=10, color=band_color, weight='bold', alpha=0.85)

    # --- Balmer break ---
    balmer_break = 3645
    if x_min < balmer_break < x_max:
        ax.axvline(balmer_break, color='navy', lw=1.3, alpha=0.7, linestyle='-', zorder=1)
        ax.annotate('Balmer\nbreak', xy=(balmer_break * 0.88, y_max / 3),
                    rotation=0, fontsize=9, color='navy', weight='bold',
                    ha='right', va='center')

    # --- Prominent emission lines ---
    for line_label, lam_line in EMISSION_LINES:
        if not (x_min < lam_line < x_max):
            continue
        ax.axvline(lam_line, color='dimgray', lw=0.8, alpha=0.5, linestyle=':', zorder=1)
        ax.annotate(line_label, xy=(lam_line, y_max), xytext=(2, -3),
                    textcoords="offset points", rotation=90, fontsize=8,
                    color='dimgray', ha='left', va='top', alpha=0.9)

    ax.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\AA$]", fontsize=22)
    ax.set_ylabel(r"$\nu L_\nu$ [erg s$^{-1}$]", fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=18)
    #ax.set_title(f"Composite spectra — top {N_GALAXIES} accreting BHs "
    #             f"({COMPACTNESS_FIELD} \u2264 {MAX_R50_KPC} kpc) at z≈{TARGET_REDSHIFT} from {SUITE}",
    #             fontsize=13)
    #ax.legend(loc='upper right', fontsize=12)
    #ax.legend(loc='upper right', fontsize=8,frameon=True, framealpha=0.9)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), fontsize=14,
              frameon=True, framealpha=0.9, ncol=3, columnspacing=1.2)

    fig.tight_layout(rect=[0, 0, 1, 0.80])
    outpath = f"{OUTPUT_DIR}compact_galaxies_composite_{SUITE}.png"
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved {outpath}")


if __name__ == "__main__":
    main()
