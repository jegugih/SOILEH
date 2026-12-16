# Known issues

Limits of the model and open numerical problems, with their measured sizes. The sizes are for measured basalt and granite
powders on a hot rocky planet around an M dwarf, and will differ for other cases. "Integrated over all observers" means the
phase curve summed over the sphere of directions, which should return the Bond albedo A_B as reflected light and 1 − A_B
as thermal light.

## Energy in the light that is seen

The temperatures, `A_s`, `A_B` and `energy_ratio` come from the energy balance of the columns. What an observer sees is
computed afterwards, and in the cases below it does not add up to that balance. `energy_ratio` cannot show any of them.

| Issue | When | Size, integrated over all observers | What to do |
|---|---|---|---|
| The phase function is not normalized. It changes the single scattering toward the observer only; the energy balance stays that of isotropic scattering with ω\*. | `phase_b` > 0 | Reflected light against A_B: +14% (b = 0.3, c = 1), −14% (b = 0.3, c = −1), −2% (b = 0.3, default c), +7% (b = 0.2, default c). Smooth surface, point star, exact angles, no surge. | Use `phase_b` for the brightness at a given phase angle, not for albedos or energy budgets. The default, `phase_b = 0`, closes to 0.1%. |
| Coherent backscatter multiplies the multiple scattering and is not normalized either. | `cboe_B0` > 0 | Under 0.02% of the multiple scattering at the default width, where the peak is 0.02–0.2° wide at 0.6–5 µm. About 1% if `cboe_h` is set to 0.05 rad. | Off by default, and too small to matter. |
| The two-stream column gives fluxes, but the observer sees the formal solution along each ray, which does not integrate to those fluxes. | `exact_angles = False`, the default | Reflected −7%, thermal +4% (smooth basalt powder). | `exact_angles = True` closes each to 0.1%. |
| A column's light escapes a rough surface as if it were Lambertian. Thermal light is brighter toward the facet's normal and escapes more; reflected light is brighter toward grazing exit and escapes less. | `rms` > 0 | Thermal +1 to +3%, reflected −3 to +1% (RMS 20–40°). Their sum closes to 0.1% with `lit_sky_fractions = True`, and to 2% without it at RMS 40°. | None yet. |

The shadow-hiding surge is normalized (`shoe_conserve = True`, the default) and conserves energy.

The coherent-backscatter factor is applied to the multiple scattering only, as Helfenstein & Shepard (2011) proposed.
Hapke (2002) applies it to single and multiple scattering together, so an amplitude fitted with his model is not the
same number as `cboe_B0`, least of all for dark surfaces.

## Sintering and melt

- **Tested on the mean of the facets.** A disk point sinters or melts when the facet-mean temperature profile exceeds the
  threshold. Facets hotter than the mean can exceed it at disk points that stay loose.
- **One cap each.** Only the cap around the substellar point is replaced. If the regolith exceeds a threshold in a second
  band of the disk, a warning says so and that band stays as it was.
- **The melt is flat, opaque and isothermal.** It mirrors a point star: the glint is on or off, with no finite stellar disk
  and no roughness. Glass (melt below the solidus) is treated the same way.
- **The twilight zone stays loose regolith**, also on a dayside that is sintered to the terminator.
- **Contributions.** Sintered rock has its own layers, so its emission is counted in `emission_melt` together with the
  melt's, not by layer.
- **Surfaces are not mixed** within a disk point: one material per ring of the disk.

## Space weathering

- The absorption of the dark agent is the electric-dipole formula of Hapke (2001). For 10 nm iron, Mie theory gives 3–7%
  more absorption below 3 µm and 1.3–4 times more beyond 10 µm, where metals also absorb through magnetic dipoles.

## Physics that is not in the model

- **Heat moves vertically only.** No lateral conduction between facets or between disk points, and no heat carried by melt.
- **Constant conductivity.** `k_cond` does not depend on temperature or depth. Radiation inside the regolith is solved
  explicitly, so a radiative (T³) term must not be added to `k_cond`.
- **Uniform regolith.** Porosity, grain size and optics do not change with depth, and the optics do not change with
  temperature.
- **Steady state.** No thermal inertia, so no rotation or eccentric orbits.

## Numerics

- **Thin crescents.** The disk is sampled at `n_mu` Gauss nodes in μ0, which miss a crescent thinner than their spacing
  near the terminator. With `n_mu = 7` on a smooth surface under a point star, the phase curve is off by −3% at 150°, +4%
  at 170°, +18% at 175°, and is zero at 179°. Raise `n_mu` for phase angles beyond about 150°.
- **Stellar spectrum.** The spectrum is taken as constant within each interval of the stellar file, at the mean of its two
  ends. The total is conserved. Where the file is no finer than the wavelength grid, single bins differ from a linear
  interpolation by 0.1% typically and up to 1% at 1–18 µm, and by more in the narrow lines of the blue. Sums over bands of
  several bins are within 0.01%.
- **`newton_residual`** is the largest residual among the columns that converged last, not among all columns. Every column
  is below the tolerance (1e-7 of its heating) unless a `ConvergenceWarning` says otherwise.
- **Memory of the two-stream solve.** It builds dense matrices for all wavelengths at once, 8 `n_lam` (2 `n_layers` + 2)²
  bytes: 4.9 GiB for 1,600 wavelengths and 320 layers. `exact_angles = True` works through the wavelengths in blocks.
