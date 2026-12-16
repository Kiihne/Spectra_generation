"""
================================================================================
Synthetic LRD Galaxy Spectra and Emission Line Pipeline
================================================================================
This script processes a catalogue of Little Red Dot (LRD) galaxies and generates
synthetic spectral energy distributions (SEDs) and emission line luminosities
for each object using the Synthesizer framework and the UnifiedAGN emission model.

For each galaxy in the catalogue, the script:
  1. Creates a parametric black hole object with physical and geometrical
     properties drawn from the catalogue.
  2. Creates a parametric stellar population with a constant star formation
     history.
  3. Combines the AGN and stellar emission into a composite galaxy SED using
     the UnifiedAGN model.
  4. Extracts the luminosities of key diagnostic emission lines (BPT and
     auroral lines).
  5. Saves all results to a pickle file for subsequent analysis and plotting.
================================================================================
"""

import numpy as np
import pickle
import gc
from unyt import Msun, yr, deg, km, s, cm, kelvin, Myr

from synthesizer.parametric import BlackHole, Galaxy, Stars, SFH, ZDist
from synthesizer.grid import Grid
from synthesizer.emission_models import (
    Blackbody, IntrinsicEmission, UnifiedAGN, EmissionModel
)


# ==============================================================================
# 1. CATALOGUE PARSER
# ==============================================================================
# The LRD catalogue is stored as a plain text file in which each galaxy is
# represented by a block of 7 consecutive lines (one physical parameter per
# line), with blocks separated by a blank line. The order of parameters within
# each block is fixed:
#   Line 1 : Black hole mass          [M_sun]
#   Line 2 : Accretion rate           [M_sun / yr]
#   Line 3 : NLR hydrogen density     [cm^-3]
#   Line 4 : NLR velocity dispersion  [km / s]
#   Line 5 : Stellar mass             [M_sun]
#   Line 6 : Metallicity              [Z_sun]
#   Line 7 : Redshift

def parse_catalogue(filepath):
    """
    Parse the LRD catalogue from a plain text file.

    Parameters
    ----------
    filepath : str
        Path to the catalogue file.

    Returns
    -------
    list of dict
        Each element is a dictionary containing the physical parameters
        of one galaxy.
    """
    galaxies = []
    with open(filepath, 'r') as f:
        content = f.read()

    # Split the file into individual galaxy blocks separated by blank lines
    blocks = content.strip().split('\n\n')

    for block in blocks:
        lines = block.strip().split('\n')
        # Only process blocks that contain exactly 7 lines (complete entries)
        if len(lines) == 7:
            galaxy = {
                'bh_mass':        float(lines[0]),  # Black hole mass [M_sun]
                'accretion_rate': float(lines[1]),  # Accretion rate [M_sun/yr]
                'nlr_density':    float(lines[2]),  # NLR H density [cm^-3]
                'nlr_vdisp':      float(lines[3]),  # NLR velocity disp. [km/s]
                'stellar_mass':   float(lines[4]),  # Stellar mass [M_sun]
                'metallicity':    float(lines[5]),  # Metallicity [Z_sun]
                'redshift':       float(lines[6]),  # Redshift
            }
            galaxies.append(galaxy)

    return galaxies


catalogue = parse_catalogue("../../all_galaxy_properties.pkl")
print(f"Number of galaxies in catalogue : {len(catalogue)}")


# --- TESTING: select just the single most extreme galaxy ---
# Proxy for "biggest, most active AGN": bh_mass * accretion_rate
# (roughly tracks bolometric luminosity, since L ~ eta * Mdot * c^2)
best = max(catalogue, key=lambda g: g['bh_mass'] * g['accretion_rate'])
print(f"Selected test galaxy: bh_mass={best['bh_mass']:.3e} Msun, "
      f"accretion_rate={best['accretion_rate']:.3e} Msun/yr")
catalogue = [best]

# ==============================================================================
# 2. GRID LOADING
# ==============================================================================
# Synthesizer uses precomputed spectral grids to generate emission from each
# physical component. Three grids are required:
#
#   - NLR grid : CLOUDY photoionisation grid for the narrow-line region,
#                generated using the RELAGN accretion disc model as the
#                ionising source. Resolution 0.055 dex. Version c25.00.
#
#   - BLR grid : CLOUDY photoionisation grid for the broad-line region,
#                using the incident (unprocessed) RELAGN spectrum.
#
#   - SPS grid : BPASS v2.2.1 binary stellar population synthesis grid
#                with a Chabrier (2003) IMF, covering stellar masses
#                0.1 -- 300 M_sun, processed through CLOUDY c23.01 for
#                nebular emission.
#
# All three grids are resampled onto a common wavelength array (common_lam)
# to ensure consistent interpolation during spectrum generation.

#GRID_DIR = "/home/quentin/.local/share/Synthesizer/grids/"
GRID_DIR = "/home/jregan/data/Laureate/Synthesizer/grids/"
print("Loading grids...")

# Load the NLR grid first to extract the reference wavelength array
nlr_temp   = Grid(
    "relagn_fixed_rad_efficiency_0.1_reduced_cloudy-c25.00-nlr_0.055res",
    grid_dir=GRID_DIR
)
common_lam = nlr_temp.lam   # Reference wavelength array [Angstrom]
del nlr_temp                # Free memory before reloading on common_lam

# Reload all three grids on the common wavelength grid
nlr_grid = Grid(
    "relagn_fixed_rad_efficiency_0.1_reduced_cloudy-c25.00-nlr_0.055res",
    grid_dir=GRID_DIR,
    new_lam=common_lam
)
blr_grid = Grid(
    "relagn_incident_fixed_rad_efficiency_0p1_reduced_cloudy-c25.00-blr_0.055res",
    grid_dir=GRID_DIR,
    new_lam=common_lam
)
sps_grid = Grid(
    "bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps.hdf5",
    grid_dir=GRID_DIR,
    new_lam=common_lam
)


# ==============================================================================
# 3. EMISSION MODELS
# ==============================================================================
# Synthesizer uses a hierarchical system of EmissionModel objects to define
# how the different physical components contribute to the final galaxy SED.
#
# UnifiedAGN model :
#   Combines four AGN components into a single intrinsic AGN spectrum:
#     - Accretion disc : RELAGN model (physically linked to M_BH, M_dot)
#     - BLR            : photoionised by the incident disc spectrum
#     - NLR            : photoionised by the transmitted disc spectrum
#     - Torus          : thermal re-emission modelled as a Blackbody at 4300 K
#
#   Key parameters:
#     disc_transmission = "none"
#       The disc emission escapes directly without being transmitted through
#       the BLR or NLR, isolating their respective reprocessing contributions.
#     column_densities = 25.0
#       log10(N_H / cm^-2) = 25 -> Compton-thick column density, suppressing
#       soft X-ray and extreme-UV emission and producing the characteristic
#       red optical continuum of LRDs.
#
# IntrinsicEmission model :
#   Generates the stellar SED from the BPASS SPS grid. With fesc = 0.0, all
#   ionising photons are absorbed locally, maximising nebular emission and
#   consistent with fully embedded star-forming regions.
#
# Combined model (uni_model_total) :
#   Sums the AGN intrinsic spectrum and the stellar nebular spectrum at the
#   galaxy level, producing the final composite galaxy SED.

uni_model = UnifiedAGN(
    nlr_grid,
    blr_grid,
    torus_emission_model = Blackbody(3000 * kelvin),  # Torus dust temperature
    disc_transmission    = "blr",      # Disc escapes with BLR transit
    column_densities     = 25.0,        # log10(N_H/cm^-2): Compton-thick
    label                = "agn"
)

stellar_model = IntrinsicEmission(
    sps_grid,
    fesc     = 0.0,   # All ionising photons absorbed -> maximum nebular emission
    label    = "stellar"
)

# Star formation history: constant SFR over 200 Myr
# Motivated by the young stellar ages expected at high redshift (z ~ 5--13)
sfh = SFH.Constant(max_age=200 * Myr)

# Combined galaxy-level emission model
uni_model_total = EmissionModel(
    label   = "total",
    combine = (uni_model["agn"], stellar_model["nebular"]),
    emitter = "galaxy",
)


# ==============================================================================
# 4. EMISSION LINES TO EXTRACT
# ==============================================================================
# The following emission lines are extracted for each galaxy. They are used to
# construct the BPT diagnostic diagram ([O III]/H_beta vs [N II]/H_alpha) and
# the auroral line diagram ([O III]5007/[O II]3727 vs [O III]4363/H_gamma).
#
# Line identifiers follow the CLOUDY/Synthesizer notation:
#   "Element Ion Wavelength"  (e.g. 'O 3 5006.84A' = [O III] lambda 5007)

line_ids = [
    'H 1 4340.46A',   # H_gamma  (Balmer recombination line)
    'O 3 4363.21A',   # [O III] lambda 4363 (auroral, temperature-sensitive)
    'O 2 3726.03A',   # [O II]  lambda 3726 (ionisation diagnostic)
    'O 2 3728.81A',   # [O II]  lambda 3729 (ionisation diagnostic)
    'O 3 5006.84A',   # [O III] lambda 5007 (strong AGN/ionisation line)
    'H 1 6562.80A',   # H_alpha  (Balmer recombination line, SFR tracer)
    'H 1 4861.32A',   # H_beta   (Balmer recombination line, BPT denominator)
    'N 2 6583.45A',   # [N II]  lambda 6583 (metallicity/ionisation diagnostic)
]

# Balmer recombination lines receive contributions from both the NLR and BLR,
# since the BLR also produces broad hydrogen lines. Forbidden lines ([O III],
# [N II], [O II]) arise exclusively from the NLR, where densities are low
# enough for forbidden transitions to radiate efficiently (n_H < n_crit).
balmer_lines = ['H 1 4340.46A', 'H 1 4861.32A', 'H 1 6562.80A']


# ==============================================================================
# 5. GRID BOUNDARIES AND QUALITY CONTROL
# ==============================================================================
# The NLR and BLR CLOUDY grids are defined over finite ranges of metallicity
# and Eddington ratio. Extrapolation outside these ranges produces unreliable
# results, so input parameters are clipped to the grid boundaries.
#
# Metallicity limits : 0.0001 -- 0.01 Z_sun
#   (range covered by the c25.00 CLOUDY grids)
#
# Eddington threshold : lambda_Edd < 1e-4
#   Below this value, the accretion disc emission is negligible and the AGN
#   grid interpolation becomes unreliable. Such galaxies are flagged but still
#   processed, with their AGN reliability recorded in the output.

METALLICITY_MIN      = 0.0001   # Minimum metallicity in the NLR/BLR grids
METALLICITY_MAX      = 0.01     # Maximum metallicity in the NLR/BLR grids
EDDINGTON_THRESHOLD  = 1e-4     # Minimum reliable Eddington ratio


def compute_eddington(M_BH, M_dot, eps_r=0.1):
    """
    Compute the Eddington ratio lambda_Edd = M_dot / M_dot_Edd.

    The Eddington accretion rate is approximated as:
        M_dot_Edd = 2.2e-8 * M_BH  [M_sun / yr]
    for a radiative efficiency eps_r = 0.1.

    Parameters
    ----------
    M_BH  : float   Black hole mass [M_sun]
    M_dot : float   Accretion rate  [M_sun / yr]
    eps_r : float   Radiative efficiency (default 0.1)

    Returns
    -------
    float : Eddington ratio (dimensionless)
    """
    if M_BH <= 0:
        return 0.0
    M_dot_Edd = 2.2e-8 * M_BH
    return M_dot / M_dot_Edd if M_dot_Edd > 0 else 0.0


def clip_value(val, vmin, vmax):
    """Clip a value to the interval [vmin, vmax]."""
    return max(min(val, vmax), vmin)


# ==============================================================================
# 6. EMISSION LINE EXTRACTION FUNCTION
# ==============================================================================
# Emission line luminosities are extracted separately from each model component
# and summed to obtain the total line flux:
#
#   - Forbidden lines ([O III], [N II], [O II]):
#       NLR contribution only (BLR densities are too high for forbidden lines)
#       + stellar nebular contribution from H II regions
#
#   - Permitted (Balmer) lines (H_alpha, H_beta, H_gamma):
#       NLR contribution + BLR broad contribution
#       + stellar nebular contribution

def get_line_flux_safe(galaxy, line_id):
    """
    Safely extract the total emission line luminosity for a given transition,
    summing contributions from the AGN (NLR and optionally BLR) and the
    stellar nebular component.

    Parameters
    ----------
    galaxy  : Galaxy   Synthesizer Galaxy object after get_lines() has been called
    line_id : str      Line identifier in CLOUDY notation

    Returns
    -------
    float : Total line luminosity [erg / s], clipped to >= 0
    """
    # --- AGN : NLR contribution (always present) ---
    try:
        f_nlr = float(galaxy.black_holes.lines['nlr'][line_id].luminosity.sum())
    except Exception:
        f_nlr = 0.0

    # --- AGN : BLR contribution (Balmer lines only) ---
    if line_id in balmer_lines:
        try:
            f_blr = float(
                galaxy.black_holes.lines['blr'][line_id].luminosity.sum()
            )
        except Exception:
            f_blr = 0.0
        f_bh = f_nlr + f_blr
    else:
        f_bh = f_nlr   # Forbidden lines: NLR only

    # --- Stellar nebular contribution ---
    try:
        f_stars = float(
            galaxy.stars.lines['nebular'][line_id].luminosity.sum()
        )
    except Exception:
        f_stars = 0.0

    return max(f_bh + f_stars, 0.0)


# ==============================================================================
# 7. MAIN PROCESSING LOOP
# ==============================================================================
# For each galaxy in the catalogue, we:
#   (a) Compute the Eddington ratio and flag objects below the reliability
#       threshold.
#   (b) Clip the metallicity to the grid boundaries.
#   (c) Create the BlackHole and Stars parametric objects.
#   (d) Apply the Synthesizer bug fix for accretion_rate_eddington (see below).
#   (e) Generate the composite galaxy SED and emission lines.
#   (f) Extract and store the diagnostic line luminosities.
#
# BUG FIX - accretion_rate_eddington :
#   In Synthesizer v1.0.1, the internal attribute 'accretion_rate_eddington'
#   is computed in mixed units (erg/s vs L_sun), introducing a spurious factor
#   of ~3.8e33. Since the RELAGN grid is indexed by log10(accretion_rate_eddington),
#   this causes the grid lookup to fall systematically outside the valid range,
#   resulting in clipped or zeroed spectra. The fix replaces the erroneous
#   attribute with the correctly computed 'eddington_ratio' property before
#   passing the BlackHole object to the emission model.

save_data  = []
n_low_edd  = 0   # Counter: galaxies with lambda_Edd < threshold
n_clipped  = 0   # Counter: galaxies with metallicity clipped to grid bounds

for i, gal in enumerate(catalogue):

    # Progress report every 25 galaxies
    if (i + 1) % 25 == 0 or i == 0:
        print(f"Processing galaxy {i+1}/{len(catalogue)}...")

    try:
        # --- Quality control ---
        lambda_edd_real = compute_eddington(gal['bh_mass'], gal['accretion_rate'])
        if lambda_edd_real < EDDINGTON_THRESHOLD:
            n_low_edd += 1

        metallicity = clip_value(gal['metallicity'], METALLICITY_MIN,
                                 METALLICITY_MAX)
        if metallicity != gal['metallicity']:
            n_clipped += 1

        # Guard against zero accretion rate (causes division by zero in RELAGN)
        accretion_rate = gal['accretion_rate'] if gal['accretion_rate'] > 0 \
                         else 1e-10

        # --- Black hole object ---
        # Fixed parameters (same for all galaxies):
        #   inclination = 30 deg  -> face-on enough to see BLR (Type I)
        #   spin        = 0.0     -> Schwarzschild black hole
        #   epsilon     = 0.1     -> radiative efficiency (overrides spin-based
        #                           value for consistency with EAGLE/ASTRID)
        #   theta_torus = 30 deg  -> torus half-opening angle
        #   U_BLR       = 0.1    -> BLR ionisation parameter
        #   n_H,BLR     = 1e11    -> BLR hydrogen density [cm^-3]
        #   cov_BLR     = 0.1    -> BLR covering fraction
        #   v_BLR       = 2800    -> BLR velocity dispersion [km/s]
        #   U_NLR       = 0.01    -> NLR ionisation parameter
        #   cov_NLR     = 0.5     -> NLR covering fraction
        # Catalogue-dependent parameters:
        #   n_H,NLR     from catalogue (nlr_density)
        #   v_NLR       from catalogue (nlr_vdisp)
        #   metallicity clipped to grid bounds

        bh = BlackHole(
            mass           = gal['bh_mass']   * Msun,
            accretion_rate = accretion_rate   * Msun / yr,
            epsilon        = 0.1,
            inclination    = 30.0 * deg,
            spin           = 0.0,
            metallicity    = metallicity,
            redshift       = gal['redshift'],

            ionisation_parameter_blr = 0.1,
            hydrogen_density_blr     = 1e11  * cm**-3,
            covering_fraction_blr    = 0.1,
            velocity_dispersion_blr  = 2800.0 * km / s,

            ionisation_parameter_nlr = 0.01,
            hydrogen_density_nlr     = gal['nlr_density'] * cm**-3,
            covering_fraction_nlr    = 0.5,
            velocity_dispersion_nlr  = gal['nlr_vdisp']   * km / s,

            theta_torus = 30.0 * deg,
        )

        # Apply bug fix: replace the erroneous accretion_rate_eddington
        # attribute with the correctly computed Eddington ratio so that the
        # RELAGN grid lookup uses the correct value.
        bh.accretion_rate_eddington = float(bh.eddington_ratio)

        # --- Stellar population object ---
        # The metallicity distribution is a delta function centred on the
        # catalogue metallicity (no spread assumed). The initial_mass parameter
        # normalises the SPS grid spectrum to the total stellar mass of the
        # galaxy. Note: the raw (unclipped) metallicity is used here for the
        # stars, as the SPS grid covers a wider metallicity range than the
        # AGN grids.
        stars = Stars(
            log10ages     = sps_grid.log10ages,
            metallicities = sps_grid.metallicities,
            sf_hist       = sfh,
            metal_dist    = ZDist.DeltaConstant(metallicity=gal['metallicity']),
            initial_mass  = gal['stellar_mass'] * Msun,
        )

        # --- Galaxy assembly and spectrum generation ---
        galaxy = Galaxy(black_holes=bh, stars=stars)

        # get_spectra: generates the full SED for each emission model component
        galaxy.get_spectra(uni_model_total)

        # get_lines: extracts emission line luminosities from each component.
        # Line fluxes are computed by integrating the spectral line profiles
        # within the SED objects, using the CLOUDY-generated line grids.
        #galaxy.get_lines(line_ids, uni_model_total)
        galaxy.stars.get_lines(line_ids, stellar_model)
        galaxy.black_holes.get_lines(line_ids, uni_model)

        # --- Store results ---
        save_data.append({
            'index'              : i,
            'params'             : gal,
            'eddington_ratio_real': lambda_edd_real,
            'metallicity_used'   : metallicity,
            'agn_reliable'       : lambda_edd_real >= EDDINGTON_THRESHOLD,
            # BPT lines
            'f_Halpha'           : get_line_flux_safe(galaxy, 'H 1 6562.80A'),
            'f_Hbeta'            : get_line_flux_safe(galaxy, 'H 1 4861.32A'),
            'f_NII'              : get_line_flux_safe(galaxy, 'N 2 6583.45A'),
            'f_OIII_5007'        : get_line_flux_safe(galaxy, 'O 3 5006.84A'),
            # Auroral lines
            'f_Hgamma'           : get_line_flux_safe(galaxy, 'H 1 4340.46A'),
            'f_OIII_4363'        : get_line_flux_safe(galaxy, 'O 3 4363.21A'),
            'f_OII_3726'         : get_line_flux_safe(galaxy, 'O 2 3726.03A'),
            'f_OII_3729'         : get_line_flux_safe(galaxy, 'O 2 3728.81A'),
        })

        # Explicitly delete large objects and collect garbage to avoid
        # memory accumulation over 249 iterations
        del galaxy, bh, stars
        gc.collect()

    except Exception as e:
        print(f"  Error on galaxy {i+1} : {e}")
        gc.collect()
        continue

# ==============================================================================
# 8. SUMMARY AND SAVE
# ==============================================================================
print(f"\n{len(save_data)} galaxies processed successfully")
print(f"Galaxies with lambda_Edd < {EDDINGTON_THRESHOLD} : {n_low_edd}")
print(f"Galaxies with metallicity clipped                 : {n_clipped}")
print(f"Galaxies with reliable AGN emission               : "
      f"{len(save_data) - n_low_edd}")

# Save all results to a pickle file for subsequent analysis.
# The pickle contains a list of dictionaries, one per galaxy, with all
# physical parameters and extracted line luminosities.
with open("/home/jregan/data/Laureate/Synthesizer/spectra_results.pkl", "wb") as f:
    pickle.dump(save_data, f)

print("\nResults saved to ./spectra_results.pkl")
