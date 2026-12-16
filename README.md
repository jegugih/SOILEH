# SOILEH

## About

SOILEH is a 1.5D radiative-conductive equilibrium code that predicts the thermal emission and reflected light of a bare, tidally-locked rocky exoplanet. It computes a secondary-eclipse spectrum, a phase curve, or both, and reports the thermal and reflected contributions separately.

The model combines:

- sub-surface temperature gradients with internal heating source and vertical thermal conductivity;
- thermal beaming due to surface roughness and mutual heating/shadowing;
- initial single-scattering reflection (e.g. opposition effects);
- partial melting of the surface at the sub-stellar point. 
 

It solves the steady state temperatures of the columns below surface facets that are radiatively coupled, then computes the emergent flux for an observed at a given phase. 

The code has no connection to the radiative-convective equilibrium atmosphere and surface code `HELIOS`, other than the coincidental and rather brilliant pun of its namesake ("Sorry, what does your code model?" "*Some soil, eh?*").

Any questions or concerns would be appreciated and should be directed to jih@stsci.edu. 

## Quick start

The repository contains the Python model. You supply a stellar spectrum and a table of regolith optical properties. The example below generates both from scratch using a blackbody star and a toy synthetic surface.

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

Save the following as `example.py` in the repository root. Run it with `python example.py`. It writes two text files in the current directory and prints the planet-to-star flux ratio near 15 µm.

```python
import sys
import numpy as np

sys.path.insert(0, "src")
import soileh

# Blackbody surface flux, pi B_lambda, in W m^-2 m^-1
lam_um = np.geomspace(0.1, 250.0, 10000)
lam_m = lam_um * 1e-6
h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
T_star = 3500.0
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
    Rstar=0.4, Rp=1.2, a=0.025,
    rms=20.0, k_cond=1e-3,
    n_lam=400, n_threads=1,
    n_layers=None, z_max_mult=None,
)
out = soileh.run_soileh(params, verbose=False)
i = np.argmin(np.abs(out["lam"] - 15.0))
print(f'Wavelength: {out["lam"][i]:.2f} um')
for key in ("depth", "depth_thermal", "depth_reflected"):
    print(f"{key}: {1e6 * out[key][i]:.3f} ppm")
```

For these inputs, expect about **110.24 ppm at 15.13 µm**, including 0.07 ppm of reflected light. This is a single wavelength bin. To compare with broadband photometry, integrate the planetary and stellar spectra separately with the instrument response and appropriate detector weighting, then take their ratio.

If the example runs slowly, try limiting the threads used by your numerical libraries. SOILEH’s `n_threads` controls disk points independently of these libraries.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python example.py
```

## Input files

Both files are whitespace-separated numeric text tables with at least two rows. Use wavelength in **microns** for each row. Lines beginning with `#` are comments. This is the default output format if you are using `sphinx_interp`. The [reader](src/soileh_source/read.py) sorts each file by wavelength and ignores extra numeric columns.  The two tables can use different wavelength grids.

### Stellar spectrum

| Column | Quantity | Units |
|---|---|---|
| 1 | Wavelength | µm |
| 2 | Spectral flux density at the stellar surface | W m⁻² m⁻¹ by default |

SOILEH multiplies column 2 by `stellar_flux_scale` to obtain W m⁻² µm⁻¹. The default is `1e-6`. Set it to `1.0` for a spectrum already written in per micron. For a blackbody, for instance, supply $\pi$ times the Planck radiance, $\pi B(T_{\rm{eff}})$ .

The reader integrates the spectrum over model bins. Wavelengths outside the file contribute zero stellar flux, and flux ratios are undefined (`NaN`) in bins with zero stellar flux.

### Regolith optics

| Column | Quantity | Units or range |
|---|---|---|
| 1 | Wavelength | µm |
| 2 | Single-scattering albedo ω* | Dimensionless, 0 to 1 |
| 3 | Extinction length δ* | µm, strictly positive |

For example, the synthetic surface above can also be supplied as plain text.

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

- **Single-scattering albedo** is the probability of scattering at an interaction. Laboratory reflectance requires a radiative-transfer inversion before it can be used in column 2.
- **Extinction length** sets vertical optical depth through $\tau=z/\delta^*$. If you have the absorption length of the same medium, use $\delta^*=(1-\omega^*)\,\delta_{\rm abs}$ for nonzero absorption. Reflectance alone generally leaves this physical length unconstrained.

SOILEH interpolates ω* linearly in wavelength and δ* in log–log space. Outside the table it holds the nearest endpoint value and issues a warning. Check the effect of extrapolation on both absorbed starlight and emitted power.

## Choosing a calculation

Start with a copy of [`soileh.PARAMS`](src/soileh_source/parameters.py). The most useful controls are grouped below.

| Parameter | Meaning |
|---|---|
| `Rstar`, `Rp`, `a` | Stellar radius in solar radii, planet radius in Earth radii, orbital distance in AU |
| `k_cond`, `T_int` | Thermal conductivity in W m⁻¹ K⁻¹ and internal effective temperature in K |
| `rms` | One-directional RMS slope in degrees. Zero gives a smooth sphere |
| `rerad` | Allow radiative exchange between facets |
| `exact_angles` | Use the angular solution for isotropic scattering. The default uses two streams |
| `lam_min`, `lam_max`, `n_lam` | Logarithmic wavelength grid, by default 1,600 bins from 0.2 to 200 µm |
| `n_mu`, `n_theta`, `n_phi` | Resolution of the planetary disk, facet tilt and facet azimuth |
| `n_layers`, `z_max_mult` | Vertical resolution and depth. Set both to `None` for automatic selection |
| `strict` | Raise an error on convergence warnings or temperatures outside the tabulated range |

### Eclipse and phase geometry

The eclipse spectrum uses a dayside view with the reflected-light phase correction evaluated at first contact by default. Set `eclipse_phase_angle=0.0` for the zero-phase correction. For the actual visible portion of the planet at a specified phase, use the phase curve. Angles are in degrees, with 0° at full phase (eclipse) and 180° at new phase (transit).

```python
params.update(
    phase_curve_angles=[0.0, 30.0, 60.0, 90.0, 120.0, 150.0],
    return_eclipse=False,
)
curve = soileh.run_soileh(params, verbose=False)["phase_curve"]
FpFs_phase_curve_ppm = 1e6 * curve["flux_ratio"]  # shape (number of angles, number of wavelengths)
```

By default, `soft_shadows="auto"` and `lit_sky_fractions="auto"` use a point source and tilt-based sky fractions for the eclipse spectrum. Phase curves include the finite stellar disk in illumination and distinguish the sky visible to lit and shaded parts of a facet. Set both options explicitly to `True` or both to `False` to compare the two calculations under matching illumination. The separate `finite_star` option controls averaging of the opposition surge over the stellar disk. All of these options only really matter if your planet is close to the star. 

### Sintering

Set `sinter_T` in K to weld the regolith into rock where it is hot enough. Disk points whose loose regolith exceeds this temperature are solved again as rock, with the optics table `sinter_optics_file` (same format as the regolith's), the conductivity `sinter_k_cond` (default 2 W m⁻¹ K⁻¹) and the roughness `sinter_rms` (default: the regolith's `rms`). By default the hottest layer is tested; use `sinter_test="surface"` for the top layer. The rock has no shadow-hiding surge. With `melt_T` also set, melting is tested on the rock where the regolith has sintered, which melts less easily because it conducts heat away from its hottest layer.

### Melt

Set `melt_T` in K to specify the temperature of the solidus. Disk points with facet-mean temperature exceeding this chosen temperature will be replaced with the melt. By default the hottest layer in the column sets the threshold. Use `melt_test="surface"` to check the top layer only, or `melt_replace=False` to report melt fractions only without the replacement.

### Space weathering

Set `weathering_fraction` to darken the regolith with an agent in particles much smaller than the wavelength, such as nanophase iron or fine graphite ([Hapke 2001](https://doi.org/10.1029/2000JE001338)). The fraction is the volume of the agent per volume of grains. `weathering_file` is a table of the agent's optical constants (see below), and `weathering_site` sets where the agent sits:

- `"inside"` (default): inside the grains. The single-scattering albedo falls toward the grain's surface reflection, and the extinction length stays. Set `grain_size` in µm, the mean path of light through a grain, which is about its diameter. `grain_n` is the refractive index of the grains (default 1.6).
- `"between"`: as separate fines between the grains. Their absorption is added to the medium, so the albedo and the extinction length both fall. The fines fill `1 - porosity` of the regolith.

The setup above downloads the optical constants of iron and graphite into `optical_constants/`; SOILEH itself does not include any. For another agent, the file needs wavelength in microns, n and k on each row; any other line is skipped, so a record of the [refractiveindex.info database](https://refractiveindex.info) (public domain) can be used as it is downloaded. The two files are from the tables of [Querry (1985)](https://apps.dtic.mil/sti/citations/ADA158623):

- iron: [page](https://refractiveindex.info/?shelf=main&book=Fe&page=Querry), [file](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/Fe/nk/Querry.yml)
- graphite: [file](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/C/nk/Querry-DixonKS2.yml)

```python
params.update(
    weathering_fraction=0.005,
    weathering_file="optical_constants/iron.yml",
    grain_size=40.0,
)
```

These tables cover 0.21–55.6 µm, and SOILEH holds the end values beyond them with a warning.

## Reading results

`run_soileh` returns a dictionary. Spectral flux ratios are dimensionless. Multiply by $10^6$ for ppm.

| Key | Contents |
|---|---|
| `lam`, `dlam` | Wavelength centres and bin widths in µm |
| `depth`, `depth_thermal`, `depth_reflected` | Total, thermal and reflected eclipse spectra |
| `Tb`, `Tb_thermal` | Brightness temperatures in K from total and thermal light |
| `A_g`, `A_s`, `A_B` | Geometric, spherical and Bond albedo when requested |
| `z`, `disk_points` | Layer depths in metres and solutions at individual disk points |
| `phase_curve` | Phase angles and spectra, including `flux_ratio_thermal` and `flux_ratio_reflected`, when requested |

Set `out_prefix="run"` to save files. The [writer](src/soileh_source/write.py) records parameters and input hashes in `run_metadata.json`, temperature profiles in `run_Tprofiles.txt` and column data in `run_columns.npz`. Depending on the requested calculations, it also writes `run_spectrum.txt`, `run_albedo.txt`, `run_phase_curve.txt` and layer contributions in `run_contributions.npz` (`return_contributions=True`).

For scientific use, make sure to perform a sensitivity test to e.g. wavelength coverage, vertical resolution, disk sampling and facet sampling. Note that each facet has a steady-state, one-dimensional subsurface column that are coupled radiatively at the top only. The model omits lateral conduction, time-dependent heating, and (very thin) atmospheric transport. Use at your own risk.
