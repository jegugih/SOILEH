# SOILEH

## About

SOILEH is a 2.5D radiative-conductive equilibrium code that predicts the thermal emission and reflected light of a bare, tidally-locked rocky exoplanet. It computes a secondary-eclipse spectrum, a phase curve, or both, and reports the thermal and reflected contributions separately.

The model combines:

- sub-surface temperature gradients with internal heating and vertical thermal conductivity;
- thermal beaming due to surface roughness and mutual heating/shadowing;
- lateral thermal conduction between facets;
- soft-shadowing of facets and hyper illumination past the terminator due to finite star size;
- initial single-scattering reflection (e.g. opposition effects);
- space weathering with iron or graphite (or your own choice of weathering agent);
- partial sintering and melting of the surface near the sub-stellar point. 
 

SOILEH is primarily a radiative transfer code. It models each disk point as a distribution of surface facets. Each facet has a semi-transparent subsurface column that the stellar light penetrates with corresponding incident angle and is then absorbed or scattered; each layer emits thermally and exchanges heat with neighboring layers via conduction. Facets at a disk point are then radiatively coupled through a shared pool, which collects the fluxes that leave each column but are intercepted by other facets. The pool is then redistributed based on each facet's tilt and how much of its own sky is blocked. Facets also conduct heat to each other through the ground below them. SOILEH solves for a temperature structure in equilibrium and then computes the emergent flux for an observer at a given phase. 

SOILEH exists to identify which effects matter in interpreting rocky exoplanets' thermal emission and reflection in secondary eclipse and phase curve observations with JWST. So not every modeled effect may be important (in fact, most aren't). In the future, the code will also be adapted to make predictions for HWO and ELT.

The code has no formal connection to the radiative-convective equilibrium atmosphere and surface code `HELIOS`, other than the coincidental and rather brilliant pun of its namesake ("Sorry, what does your code do again, sorry? Just some *soil, eh?*").

Any questions or concerns would be appreciated and should be directed to jih@stsci.edu. 

## Quick start

The repository contains the radiative transfer model. You need to supply a stellar spectrum and a table of regolith optical properties. The example below generates both from scratch using a blackbody star and a toy synthetic surface.

SOILEH only requires NumPy and SciPy, but we still recommend a new environment for posterity. We recommend Python 3.11 or newer. 

```bash
git clone https://github.com/jegugih/SOILEH.git
cd SOILEH
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy

# optical constants of iron and graphite, for space weathering (Querry 1985, from refractiveindex.info, public domain)
mkdir -p optical_constants
curl -L -o optical_constants/iron.yml https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/Fe/nk/Querry.yml
curl -L -o optical_constants/graphite.yml https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/C/nk/Querry-DixonKS2.yml
```

Save the following as `soileh_example.py` in the repository root. Run it with `python soileh_example.py`. It writes two text files in the current directory and prints the planet-to-star flux ratio near 4.5 µm.

```python
import numpy as np

import soileh

# Blackbody surface flux, pi B_lambda, in W m^-2 m^-1
lam_um = np.geomspace(0.1, 250.0, 10000)
lam_m = lam_um * 1e-6
h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
T_star = 3000.0
flux = 2 * np.pi * h * c**2 / lam_m**5 / np.expm1(h * c / (lam_m * k * T_star))
np.savetxt("example_star.txt", np.column_stack((lam_um, flux)))

# Wavelength [um], single-scattering albedo, extinction length [um]
np.savetxt("example_optics.txt", [
    [0.1,   0.70, 80.0],
    [2.0,   0.70, 80.0],
    [5.0,   0.10, 40.0],
    [250.0, 0.10, 40.0],
])

params = dict(
    soileh.PARAMS,
    stellar_file="example_star.txt",
    optics_file="example_optics.txt",
    Rstar=0.2, Rp=1.25, a=0.0065,
    roughness_rms=20.0, k_cond=1e-3,
    n_lam=400, n_threads=1,
    n_layers=None, z_max_mult=None,
)
out = soileh.run_soileh(params, verbose=False)
i = np.argmin(np.abs(out["lam"] - 4.5))
print(f'Wavelength: {out["lam"][i]:.2f} um')
for key in ("depth", "depth_thermal", "depth_reflected"):
    print(f"{key}: {1e6 * out[key][i]:.3f} ppm")
```

For these inputs, expect about **266 ppm at 4.52 µm**, including 2 ppm of reflected light. (Note: this is a single wavelength bin. To compare with broadband photometry, integrate the planetary and stellar spectra separately with the appropriate weighting for the instrument, then take their ratio.)

If the example runs slowly, try limiting the threads used by your numerical libraries. SOILEH’s `n_threads` distributes disk points independently of these libraries.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python soileh_example.py
```

## Input files

Both the stellar spectrum and regolith optical table files are whitespace-separated numeric text tables with at least two rows, with `#` used for comments. Use wavelengths in **microns** for each row. The [reader](soileh_source/read.py) ignores extra numeric columns in the file and sorts each file by wavelength.  The two tables can use different wavelength grids.

### Stellar spectrum

| Column | Quantity | Units |
|---|---|---|
| 1 | Wavelength | µm |
| 2 | Spectral flux density at the stellar surface | W m⁻² m⁻¹ by default |

The second column is the per-wavelength flux density *at the surface*. For a blackbody, for instance, supply $\pi$ times the Planck radiance, $\pi B(T_{\rm{eff}})$. This is the default output format if you are using `sphinx_interp`. SOILEH multiplies column 2 by `stellar_flux_scale` to obtain W m⁻² µm⁻¹. The default is `1e-6`. Set it to `1.0` for a spectrum already written in per micron.

The reader integrates the spectrum over model bins. Wavelengths outside the file contribute zero stellar flux, and flux ratios are undefined (`NaN`) in bins with zero stellar flux.

### Regolith optics

| Column | Quantity | Units or range |
|---|---|---|
| 1 | Wavelength | µm |
| 2 | Single-scattering albedo ω* | Dimensionless, 0 to 1 |
| 3 | Extinction length δ* | µm, strictly positive |

For example, the synthetic surface above would look like this in plain text:

```text
# wavelength_um   omega_star   delta_star_um
0.1               0.70         80.0
2.0               0.70         80.0
5.0               0.10         40.0
250.0             0.10         40.0
```

The solver caps ω* at 0.999999 to keep absorption finite. The two optical quantities describe the same effective scattering medium. Given absorption and scattering coefficients $\beta_{\rm abs}$ and $\beta_{\rm sca}$ in µm⁻¹, use

$$
\omega^* = \frac{\beta_{\rm sca}}{\beta_{\rm abs}+\beta_{\rm sca}},
\qquad
\delta^* = \frac{1}{\beta_{\rm abs}+\beta_{\rm sca}}.
$$

- **Single-scattering albedo** is the probability of scattering at an interaction. Laboratory hemispherical reflectance requires a radiative-transfer inversion before it can be used in column 2.
- **Extinction length** sets vertical optical depth through $`\tau=z/\delta^*`$. If you have the absorption length of the same medium, use $`\delta^*=(1-\omega^*)\,\delta_{\rm abs}`$ for nonzero absorption. Reflectance alone generally leaves this physical length unconstrained (FYI, if you ask your favorite AI to model this, it will suggest at least a couple methods that are dead wrong). 

SOILEH interpolates ω* linearly in wavelength and δ* in log–log space. Outside the table it holds the nearest endpoint value and issues a warning. Make sure to check the effect of extrapolation on both absorbed starlight and emitted power.

The table can also state the porosity and the grain size (*diameter* in µm) of the regolith used to calculate the table in a comment line, and SOILEH can use it where relevant (see "weathering" below):

```text
# porosity = 0.7, grain_size = 40
# wavelength_um omega_star delta_star_um
...
```


## Choosing a calculation

Start with a copy of [`soileh.PARAMS`](soileh_source/parameters.py), which contains the default settings. The most useful controls are grouped below.

| Parameter | Meaning |
|---|---|
| `Rstar`, `Rp`, `a` | Stellar radius in solar radii, planet radius in Earth radii, orbital distance in AU |
| `k_cond`, `T_int` | Thermal conductivity in W m⁻¹ K⁻¹ and internal effective temperature in K |
| `roughness_rms` | One-directional RMS slope in degrees. Zero gives a smooth sphere |
| `roughness_length` | A horizontal size scale of facets in m, used to scale the lateral conduction; doesn't affect the beaming directly. Default `None` turns it off    |
| `orbital_phases`, `inclination` | Orbital phases at which phase curve is calculated (default `None` turns off phase curve): 0 at transit, 0.5 at mid-eclipse, for a circular orbit at `inclination` in degrees (default: 90) |
| `phase_curve_angles`                                | Angles at which phase curve is calculated instead of orbital phases (0 at edge-on eclipse). Default `None` turns off phase curve; set this or orbital phases, but not both.                                                                                                                                                                      |
| `eclipse_phase_angle`                                   | The phase angle at which the eclipse is calculated. Default first contact (see below)                                                                                                                                                         |
| `lam_min`, `lam_max`, `n_lam` | Logarithmic wavelength grid, by default 1,600 bins from 0.2 to 200 µm |
| `n_mu`, `n_theta`, `n_phi` | Resolution of the planetary disk, facet tilt and facet azimuth. (7, 8, 8) is default |
| `n_layers`, `z_max_mult` | Vertical resolution and depth. Set both to `None` for automatic selection |
| `exact_angles`                         | Use the angular solution for isotropic scattering. The default uses two streams                                                                          |
| `blackbody` | Set `True` to ignore most options and get a smooth, opaque, blackbody sphere       |

### Eclipse and phase geometry

The eclipse spectrum uses a dayside view with the thermal emission and reflected-light phase correction evaluated at **first contact** by default, because you don't see the planet near zero phase if it is eclipsing (well, unless it's grazing... but then why would [anyone](https://arxiv.org/abs/2611.17300v1) observe it?). Set `eclipse_phase_angle=0` for exactly zero phase, especially if you are comparing to other models that assume a uniform dayside. To see the planet at several phases, use the phase curve. Phase angles are in degrees, with 0° at full phase (eclipse) and 180° at new phase (transit), while orbital phases are unitless with 0.5 at eclipse and 0 at transit. 

```python
params.update(
    orbital_phases=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # Default (None) will not calculate phase curve
    inclination=88.0,
    return_eclipse=False,
    n_mu=14,  # Recommended for phase curves
)
curve = soileh.run_soileh(params, verbose=False)["phase_curve"]
FpFs_phase_curve_ppm = 1e6 * curve["flux_ratio"]  # shape (number of phases, number of wavelengths)
```

FYI, `eureka` with `batman_ecl` alone returns the average flux over the *out-of-eclipse* baseline as `fp` (so a longer baseline will technically lower it), but `batman_ecl` with `sinusoid_pc` returns the extrapolated mid-eclipse as `fp`. Check what exactly your light curve model does. All of this really only matters for very close-in planets.

## Space weathering, sintering, and melting

### Space weathering

Set `weathering_fraction` to darken the regolith with an agent much smaller than the wavelength, such as nanophase iron or fine graphite ([Hapke 2001](https://doi.org/10.1029/2000JE001338)). The fraction is the volume of the agent per volume of grains. `weathering_file` is a table of the weathering agent's optical constants (see below), and `weathering_site` sets where the agent sits:

- `"inside"` (default): inside the grains. The single-scattering albedo falls toward the grain's surface reflection, and the extinction length stays. Set `grain_size` in µm, the mean path of light through a grain, which is about its diameter. `grain_n` is the refractive index of the grains (default 1.6). Recommended for nanophase iron.
- `"between"`: as separate fines between the grains. Their absorption is added to the medium, so the albedo and the extinction length both fall. The fines fill `1 - porosity` of the regolith. Recommended for fine graphite.

Set `grain_size="file"` or `porosity="file"` to use the values in the optical tables automatically (note that `porosity` also sets the width of the opposition surge).

The quick start setup above downloads the optical constants of iron and graphite into `optical_constants/`; SOILEH itself does not include any. For another agent, the file needs wavelength in microns, n and k on each row; any other line is skipped. Files from the [refractiveindex.info database](https://refractiveindex.info) (public domain) can be used as it is downloaded. The two files are from the tables of [Querry (1985)](https://apps.dtic.mil/sti/citations/ADA158623).

```python
params.update(
    weathering_fraction=0.005,
    weathering_file="optical_constants/iron.yml",
    grain_size=40.0,
)
```

These tables cover 0.21–55.6 µm, and SOILEH holds the end values beyond them with a warning.

### Sintering

SOILEH allows for welding the regolith into rock where it is hot enough. Set `sinter_T` in K to specify the threshold temperature (default `None` which turns sintering off). Disk points whose mean column exceeds this temperature are solved again with separate optical properties, conductivity, and roughness. Set them by `sinter_optics_file` (same format as the regolith's), `sinter_k_cond` (default: 2 W m⁻¹ K⁻¹), `sinter_roughness_rms`, and `sinter_roughness_length` (default: the regolith's values). You probably want to use a higher conductivity, lower RMS, and longer length to be physical, but this isn't enforced. By default the hottest layer sets the threshold; with `T_int` > 0, only the layers down to where 99% of the starlight is absorbed count, since below them the column warms with its depth. Use `sinter_test="surface"` to check the top layer only. The rock has no shadow-hiding surge. 

### Melt

Similar to sintering, SOILEH allows for melting the surface where it is hot enough. Set `melt_T` in K to specify the temperature of the solidus (default `None` which turns melting off). Disk points exceeding this chosen temperature will be replaced with the melt. By default the hottest layer sets the threshold; with `T_int` > 0, only the layers down to where 99% of the starlight is absorbed count, since below them the column warms with its depth. Use `melt_test="surface"` to check the top layer only, or `melt_replace=False` to report melt fractions only without the replacement. With `sinter_T` also set, melting is checked after sintering. Rocks usually melt less easily because it conducts heat away from its hottest layer more efficiently. If the unsintered zone around the sintered zone melts first, the melt replaces the whole zone and no sintered rock is left (i.e. you can't have sintered substellar zone surrounded by melts). 


## Reading results

`run_soileh` returns a dictionary. Spectral flux ratios are unitless; multiply by $10^6$ for ppm.

| Key | Contents |
|---|---|
| `lam`, `dlam` | Wavelength centers and bin widths in µm |
| `depth`, `depth_thermal`, `depth_reflected` | Total, thermal and reflected eclipse spectra |
| `Tb`, `Tb_thermal` | Brightness temperatures in K from total and thermal light |
| `A_g`, `A_s`, `A_B` | Geometric, spherical and Bond albedo   |
| `f_eff`                    |  "Effective" redistribution factor ($$f>2/3$$ with beaming)                                                       |
| `z`, `disk_points` | Layer depths in metres and solutions at individual disk points |
| `phase_curve` | Phase angles and spectra, including `flux_ratio_thermal` and `flux_ratio_reflected`, when requested |

Set `out_prefix` to a non-empty string (e.g. `run`) to save files. The [writer](soileh_source/write.py) records parameters and input hashes in `run_metadata.json`, temperature profiles in `run_Tprofiles.txt` and column data in `run_columns.npz`. Depending on the requested calculations, it also writes `run_spectrum.txt`, `run_albedo.txt`, `run_phase_curve.txt` and layer contributions in `run_contributions.npz` (`return_contributions=True`).

For scientific use, make sure to perform a sensitivity test to e.g. wavelength coverage, vertical resolution, disk sampling, and facet sampling to make sure enough points are used. Note that each facet has a steady-state, one-dimensional subsurface column. The columns of a disk point are coupled radiatively at the top through a shared pool only, and by conduction through their mean column only. The model omits planet-scale heat transport between disk points, time-dependent heating, grazing geometry, ecentricity/libration, and (very thin) atmospheric transport, et cetera. See [known_issues](docs/KNOWN_ISSUES.md) for details. Use at your own risk.
