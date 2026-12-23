# Known issues

Model limitations and open numerical problems, with their measured sizes. The sizes are for measured basalt and granite
powders on a hot rocky planet around an M dwarf, integrated over all observed phases. They will differ for other cases.

I acknowledge the use of ChatGPT Astra for providing an adversarial code review.

## Energy in the light that is seen

The temperatures, `A_s`, `A_B` and `energy_ratio` come from the energy balance of the columns. What an observer sees is
computed afterwards, and in the cases below it does not add up to that balance. `energy_ratio` cannot show any of them.

| Issue | When | Size | What to do |
|---|---|---|---|
| The phase function is not normalized. It changes the single scattering toward the observer only; the energy balance stays that of isotropic scattering with ω\*. | `phase_b` > 0 | Reflected light against A_B: +14% (b = 0.3, c = 1), −14% (b = 0.3, c = −1), −2% (b = 0.3, default c), +7% (b = 0.2, default c). Smooth surface, point star, exact angles, no surge. | Use `phase_b` for the brightness at a given phase angle, not for albedos or energy budgets. The default, `phase_b = 0`, closes to 0.1%. |
| Coherent backscatter multiplies the multiple scattering and is not normalized either. | `cboe_B0` > 0 | Under 0.02% of the multiple scattering at the default width, where the peak is 0.02–0.2° wide at 0.6–5 µm. About 1% if `cboe_h` is set to 0.05 rad. | Nothing. It's off by default and too small to really matter. See Helfenstein & Shepard (2011).  |
| The two-stream column gives fluxes, but the observer sees the formal solution along each ray, which does not integrate to those fluxes. | `exact_angles = False` | Reflected −7%, thermal +4% (smooth basalt powder). | `exact_angles = True` closes each to 0.1%. |
| A column's light escapes a rough surface as if it were Lambertian. Thermal light is brighter toward the facet's normal and escapes more; reflected light is brighter toward grazing exit and escapes less. | `roughness_rms` > 0 | Thermal +1 to +3%, reflected −3 to +1% (RMS 20–40°). Their sum closes to 0.1% with `lit_sky_fractions = True`, and to 2% without it at RMS 40°. | None yet. Needs more lab data. |

The shadow-hiding surge is normalized (`shoe_conserve = True`, the default) and conserves energy.

Near full phase, `lit_sky_fractions = True` (the default) makes a rough planet slightly too faint: 0.4–0.6% at an RMS slope of 30° and 0.9–1.9% at 50°, at zero phase against ray-traced terrain of black facets. With `False` that flux is within 0.2%, but the phase curve falls too slowly and the light sent to all directions is up to 14% too much.

`A_g` is the day side as it is solved, seen at zero phase from the star's center. With `soft_shadows` the stellar disk lights it, with its penumbra, so it is not quite the geometric albedo under a point star: 0.1% lower for a smooth surface and 0.8% for an RMS slope of 30°, for a star 4.3° in radius, and more for closer orbits. Run with `soft_shadows = False` for the point star's.

## Sintering and melt

- **With internal heat, tested where the starlight is absorbed.** With `T_int` > 0, the column warms toward its bottom by as much as its depth lets it, and that depth is a choice of the grid. So `sinter_test` or `melt_test` = `"column"` then looks down to the depth where a vertical beam of starlight has given up 99% of its heat (`z_tested` in the diagnostics), with the temperature at that depth interpolated; without internal heat it looks at the whole column, as before. A column that is hotter than the threshold only below `z_tested` is warned about and reported (`z_hot`, the shallowest depth above it under the star, and the hottest temperature of the whole column), but not counted. A column too shallow to hold that 99% above its bottom layer gives a warning: raise `z_max_mult`. Melt beneath a solid crust is not modeled.
- **Past the terminator.** A cap that reaches the terminator goes on into the twilight zone and the night side, wherever those exceed the threshold by the same test; the metadata lists their surfaces (`past_terminator`). The melt there is lit by the part of the stellar disk that is up, as the regolith is (with `soft_shadows`). With `facet_mean = "visible"`, those points are tested by the mean by area, since the star sees none of their facets, and a warning says so.
- **Tested on the mean of the facets.** A disk point sinters or melts only when the *mean* temperature profile averaged over facets exceeds the threshold. Facets hotter than the mean can exceed it at disk points that stay un-sintered/un-molten.
- **Surfaces are not mixed** within a disk point: one material per ring of the disk. You could in theory have a sintered layer below an unsintered layer, and this code doesn't do that.
- **The melt is flat (no roughness), opaque and isothermal.** With `soft_shadows` it absorbs the starlight of each source of the stellar disk with that source's Fresnel reflectance, as the regolith is lit, but its glint mirrors a point star, with no finite stellar disk and no roughness: it is on where melt covers the point halfway between the star and the observer, and off otherwise, so it switches as the edge of a cap crosses that point (by 0.9 ppm for a small cap on the planet of the README's example, and by more for a wider one: 1.3 ppm with `melt_T` = 1050 K, 8 ppm for a cap out to μ0 = 0.14). Its zone of the disk has four times `n_mu` rings, since its points cost almost nothing and its light is steep in μ0: a molten day side with `n_mu = 7` is within 0.03% of 96 rings up to 150° and 0.2% up to 165°.
- **Contributions.** Sintered rock has its own layers, so its emission is counted in `emission_sintered`, not by layer.


## Space weathering

- The absorption of the darkening agent is based on Hapke (2001). For 10 nm iron, Mie theory gives 3–7% more absorption below 3 µm and 1.3–4 times more beyond 10 µm, where metals also absorb through magnetic dipoles.
- Inside the grains, `weathering_fraction` is an effective parameter when ω\* comes from measured reflectance: the
  formula reads ω\* as the scattering of one grain of index `grain_n` and light path `grain_size`. Where ω\* is already at
  or below what the grain's surface reflects (0.106 for `grain_n` = 1.6), no amount of the agent darkens it further:
  13.8–15.8 µm for the basalt powder, nowhere for the granite.

## Regolith optics

- **The extinction length is not measured.** The reflectance of a thick powder gives ω\* only: it fixes the product of the absorption coefficient and δ\*, so δ\* has to come from the size of the grains, their packing and how far forward they scatter. Taken from the grain size alone, δ\* = 4r/(3φ) for grains of radius r at filling factor φ, it is the same at every wavelength, which assumes that light leaves a grain in all directions alike. This is mostly true for irregular grains (Lin et al. 2025). Grains that scatter forward like spheres (asymmetry parameter g = 0.65) have a δ\* 2–3 times longer in starlight than in the thermal infrared: the eclipse depth then changes by up to 2% at 2–5 µm, and falls by 2% (basalt) to 8% (dunite, granite) at 15 µm. δ\* also goes as 1/φ, which is rarely known.
- **δ\* and `k_cond` are degenerate.** Multiplying every extinction length and the conductivity by the same factor stretches the column in depth and changes no temperature or spectrum, if `roughness_length` is scaled with them. A spectrum therefore constrains their ratio at most. Likewise, for weathering inside the grains only the product of `weathering_fraction` and `grain_size` matters.
- **`porosity`, `grain_size` and `k_cond` are separate inputs.** Nothing checks them against the grains that the optics table's δ\* was made for, unless `porosity` and `grain_size` are read from the table (`"file"`). The conductivity does not follow from either.

## Physics that is not in the model

- **Sideways conduction is off by default, and approximate.** With `roughness_length = None`, small facets keep temperatures that conduction would even out, above all in solid rock. With a length, each facet exchanges heat with the mean column of its disk point, set by that one distance between the crests of the roughness. Against ray-traced Gaussian terrain with RMS slopes of 20–40°, the share of the roughness signal that is left is within 0.02 (RMS). Natural terrain is rough at many scales, so `roughness_rms` and `roughness_length` have to be chosen together: the slope at that distance. Radiation carries no heat sideways inside the regolith.
- **The star never hides the planet.** A phase curve is the flux of the whole visible disk at every phase, also where the planet is behind its star, and the eclipse spectrum is that flux at one phase angle. Cut the eclipse and the transit out of a light curve yourself, and for a precise comparison fit that light curve as the data were fitted.
- **No heat moves between disk points**, by conduction, mantle convection or flowing melt.
- **Constant conductivity.** `k_cond` does not depend on temperature or depth. Radiation inside the regolith is solved
  explicitly, so a radiative conduction (T³) term must not be added to `k_cond`.
- **Uniform regolith.** Porosity, grain size and optics do not change with depth, and the optics do not change with
  temperature.
- **Steady state.** No thermal inertia, so no rotation, libration, or eccentric orbits. 

## Numerical issues

- **Sum over the disk.** The day side is the sum of its `n_mu` rings of constant stellar zenith angle with their Gauss
  weights. Each ring is summed over the arc that the observer sees, but the observer's horizon crosses the disk at
  μ0 = sin α, where the flux of a ring has a kink in μ0, which the Gauss sum does not resolve. For six synthetic
  planets with eclipse depths of 140–840 ppm at 3–18 µm (smooth and rough, bright and dark, with melt, internal heat
  or a point star), at every degree of phase, `n_mu = 7` is within 0.8 ppm of 64 rings at every phase, and the
  eclipse depth at first contact (8.7°) within 0.35 ppm (0.04%). As a share of the flux at that phase it is within
  0.2% up to 90°, 1% up to 120°, 5.5% up to 150° and 17% up to 165°, and worse beyond, where the day side sends less
  than 4 ppm. For phase curves `n_mu = 14` is recommended: within 0.15 ppm at every phase and 0.05 ppm at the
  eclipse (0.04% of the flux up to 90°, 0.2% up to 120°, 0.9% up to 150°, 2.8% up to 165°). A crescent thinner than
  the lowest ring, past 178.5° for `n_mu = 7`, sends only the light of the twilight zone and the night side. Raise
  `n_mu` further where the shape of a thin crescent matters: the run time grows in proportion. Until December 2026 the weights of the rings came from
  polynomials through the rings in sight, with more rings solved at the observer's horizon and for thin
  crescents. With `n_mu = 7` those were within 0.2 ppm, and 1.3% up to 165°, but a phase curve of many angles took
  3 to 10 times as long, and the weights diverged just past a quarter phase where a small molten cap held about forty
  rings or more (`n_mu` of 10 and up), or the whole day side more than about a hundred.
- **Night side.** Heated from below, it is `n_mu` rings with their Gauss weights, as the day side is. With
  `T_int` = 1000 K, `n_mu = 7` is within 0.25% of 64 rings from 60° to 180° (0.1% from 90°), and 1 to 3% off around
  30°, depending on the star's angular size, where only a sliver of the night side is seen.
- **Stellar disk and twilight zone.** With `soft_shadows`, the star is 2 × 3 sources and the twilight zone past the
  terminator is 4 rings, whatever `n_mu` is. For a star of angular radius 11° and a smooth surface, the thermal light
  against 16 × 24 sources and 24 rings is within 0.1% up to a phase angle of 90°, −0.7% at 150°, −1.7% at 170° and +5% at
  180° (0.02 ppm at 15 µm). A rough surface (RMS 30°) is also 0.3% too bright at full phase, and its reflected light
  about 2% too faint at 170°. The numbers are `N_DISK_RADII` and `N_DISK_ANGLES` in `stellar_disk.py` and
  `N_TWILIGHT_RINGS` in `disk.py`, not parameters.
- **Memory.** A column response keeps two arrays of 8 `n_lam` `n_layers`² bytes. Building it takes 5.9 GiB for 1,600
  wavelengths and 320 layers, and 0.7 GiB for 80 layers, with either solver. A run of 1,600 wavelengths, 80 layers and
  8 × 8 facets peaks at 0.9 GB on one thread and 1.9 GB on seven, where the extinction length δ\* is the same at every
  wavelength. Where it is not, each disk point being solved holds about 0.5 GB more for a moment, so `n_threads` points
  at once hold that many times as much (2.5 GB on one thread, 5.2 GB on seven). After each point the memory that the C allocator
  kept is handed back to the system (macOS and Linux).
- **Speed, and one extinction length.** With the same δ\* at every wavelength, the starlight's attenuation in the
  columns and the E3 integrals of the exact-angle response are worked out once for all wavelengths, which makes a run
  about three times faster than with a δ\* that varies (2.7 s against 8.1 s for the run above, on one thread). The
  results are the same to rounding.
- **Light between facets from a table.** The thermal light that the facets exchange takes the Planck function from
  the 200 temperatures of the heating table, between 15 and 4000 K, by cubic interpolation, as the heating of the
  layers does. Its power is within about 10⁻⁷ of the Planck function's, and its spectrum within 3 × 10⁻⁵ where it
  is above 1% of its peak and within 6 × 10⁻⁴ above 10⁻⁶ of it, toward short wavelengths; an eclipse depth moves by
  a few 10⁻⁸ and a temperature by a few 10⁻⁶ K. On a wavelength grid that ends short of the thermal peak of the
  coldest facets, their share of that light is less accurate (3 × 10⁻⁴ of its power at 100 K on a grid that ends at
  5 µm). What the observer sees of the columns' own emission uses the Planck function itself.
