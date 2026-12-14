""" prints the summary of a run and writes its output files (formats: README.md, "Outputs") """

import numpy as np

from soileh_source import facets

# arrays of each disk point in {prefix}_columns.npz: name in the file, name in the code
SAVED_COLUMN_ARRAYS = dict(T="T", c="cos_incidence", area="area", v="exchange_fraction", weight="visible_weight", it="tilt_bin")


# ---------------------------------------------------------------- texts
def make_melt_summary(melt):
    """ makes a one-line summary of the melt step """

    if melt["mu_edge"] < 1 and not melt["replaced"].any():
        action = "not replaced (melt_replace = False)"
    else:
        action = f"replaced by melt or glass (mu0 > {melt['mu_edge']:.4f})"

    return (f"melt_T = {melt['T_solidus']:g} K ({melt['test']}), melt_n = {melt['n']:g}: dayside share of regolith above it "
            f"{melt['f_surface']:.3f} at the surface, {melt['f_column']:.3f} anywhere in the column; "
            f"{melt['f_replaced']:.3f} {action}, {melt['f_liquid']:.3f} still liquid; glint = {melt.get('glint', False)}")


def make_backscatter_header(params, out):
    """ makes the part of the file header that describes the corrections to the reflected light """

    backscatter = out["backscatter"]
    h_S, B_S0, single_scattering = backscatter["h_S"], backscatter["B_S0"], backscatter["single_scattering"]

    # where the surge's amplitude and width come from
    if params["shoe_B0"] is not None:
        amplitude = f"shoe_B0 = {params['shoe_B0']:g}"
    else:
        amplitude = f"shoe_B0 = S(0)/(w p(0)) = {B_S0.min():.4f}-{B_S0.max():.4f} with shoe_S0 = {params['shoe_S0']:g}"
    width = "shoe_h = None" if h_S is None else f"shoe_h = {h_S:.5f}"
    if h_S is not None and params["shoe_h"] is None:
        width += f" (porosity = {params['porosity']:g}, shoe_Y = {params['shoe_Y']:g})"
    cboe_h = params["cboe_h"] if params["cboe_h"] is not None else "lambda omega*/(4 pi delta*)"

    return (f"; phase_b = {backscatter['b']:g}, phase_c = {backscatter['c']:.5f}, {amplitude}, {width}, "
            f"shoe_conserve = {backscatter['surge_gain_table'] is not None}, "
            f"cboe_B0 = {backscatter['B_C0']:g}, cboe_h = {cboe_h}, "
            f"eclipse_phase_angle = {np.degrees(out['alpha']):.4f} deg, star radius = {np.degrees(out['theta_star']):.4f} deg, "
            f"finite_star = {params['finite_star']}, ld_u = {params['ld_u']:g}; "
            f"<p (1 + B_S0 B_S)> = {np.min(single_scattering):.5f}-{np.max(single_scattering):.5f}")


def make_header(params, out):
    """ makes the header line with the parameters of the run """

    header = (f"optics = {params['optics_file']}; star = {params['stellar_file']}; "
              f"Rstar = {params['Rstar']} R_sun, Rp = {params['Rp']} R_earth, "
              f"a = {params['a']} AU, k_cond = {params['k_cond']} W/m/K, T_int = {params['T_int']} K, "
              f"rms = {params['rms']} deg one-directional (total {facets.convert_rms_to_total(params['rms']):.2f} deg), "
              f"rerad = {params['rerad']}, "
              f"n_mu = {params['n_mu']}, n_theta = {params['n_theta']}, n_phi = {params['n_phi']}; "
              f"beaming = {out['beaming']:.5f}, area ratio = {out['facet_grid'].area_ratio:.5f}")
    if out["response"].exact_angles:
        header += "; column radiation exact in angle (exact_angles = True)"
    if out["melt"] is not None:
        header += "; " + make_melt_summary(out["melt"])
    if out["backscatter"] is not None:
        header += make_backscatter_header(params, out)

    return header


# ---------------------------------------------------------------- screen
def print_backscatter(out):
    """ prints the corrections to the reflected light """

    backscatter = out["backscatter"]
    h_S, B_S0, gain_table = backscatter["h_S"], backscatter["B_S0"], backscatter["surge_gain_table"]
    single_scattering, multiple_scattering = backscatter["single_scattering"], backscatter["multiple_scattering"]

    conservation = "additive, "
    if gain_table is not None:
        conservation = f"divided by N_S up to {1 + B_S0.max() * gain_table[1].max():.4f} (energy conserved), "

    print(f"  [surge] alpha = {np.degrees(out['alpha']):.3f} deg, star radius = {np.degrees(out['theta_star']):.3f} deg, "
          f"b = {backscatter['b']:g}, c = {backscatter['c']:.4f}, B_S0 = {B_S0.min():.4f}-{B_S0.max():.4f}, "
          f"h_S = {h_S if h_S is not None else 0:.4f}: "
          f"<p (1 + B_S0 B_S)> = {np.min(single_scattering):.4f}-{np.max(single_scattering):.4f} "
          f"(point source at g = 0: up to {np.max(backscatter['single_scattering_zero_phase']):.4f}), {conservation}"
          f"<1 + B_C0 B_C> = {multiple_scattering.min():.4f}-{multiple_scattering.max():.4f}")


def print_disk_points(out):
    """ prints one line per disk point """

    for mu0, point in zip(out["mu"], out["disk_points"]):
        lit = point["cos_incidence"] > 0
        print(f"  mu0d={mu0:.3f}  G={point['smith_G']:.3f}  columns={lit.size:3d}  "
              f"pool iterations={point['n_pool_iterations']:2d}  T_lit,max={np.nanmax(point['T'][0][lit]):7.1f} K  "
              f"energy out/in = {point['energy_ratio']:.5f}  bottom leak = {point['bottom_leak']:.1e}")


def print_phase_curve(out):
    """ prints the planet's bolometric flux at each phase angle, in units of the zero-albedo bare-rock dayside's """

    curve = out["phase_curve"]
    bolometric = curve["Fp"] @ out["dlam"] / (2.0 / 3.0 * out["S_bol"] + out["F_int"])

    print("[phase curve] F_p / (2/3 S + F_int) at " + ", ".join(f"{angle:g}" for angle in curve["phase_angle"]) + " deg: "
          + ", ".join(f"{value:.4f}" for value in bolometric))


def print_summary(params, out):
    """ prints the summary of a run """

    if out["backscatter"] is not None:
        print_backscatter(out)
    print_disk_points(out)
    if params["return_albedos"]:
        print(f"[albedo] Bond albedo A_B = {out['A_B']:.4f}")
    if out["melt"] is not None:
        print(f"[melt] {make_melt_summary(out['melt'])}")
    if out["phase_curve"] is not None:
        print_phase_curve(out)
    print(f"[disk] rms = {params['rms']:g}, rerad = {params['rerad']}: F_p / (2/3 S + F_int) = {out['beaming']:.4f}, "
          f"energy out/in = {out['energy_ratio'].min():.6f}-{out['energy_ratio'].max():.6f}, "
          f"area ratio = {out['facet_grid'].area_ratio:.3f}")


# ---------------------------------------------------------------- files
def write_spectrum(prefix, header, out):
    """ writes {prefix}_spectrum.txt """

    np.savetxt(prefix + "_spectrum.txt",
               np.column_stack([out["lam"], out["depth"], out["depth_thermal"], out["depth_reflected"], out["Tb"],
                                out["Tb"] / out["T_max"], out["Fstar"], out["ssa"], out["delta"]]),
               header=header + "\nlambda_um  depth  depth_thermal  depth_reflected  Tb_K  Tb_over_Tmax  "
                               "Fstar_surf_W_m2_um  ssa  delta_um", fmt="%.6e")


def write_albedos(prefix, header, out):
    """ writes {prefix}_albedo.txt """

    np.savetxt(prefix + "_albedo.txt", np.column_stack([out["lam"], out["A_g"], out["A_s"], out["A_obs"]]), fmt="%.6e",
               header=header + f"\nBond albedo A_B = {out['A_B']:.6f} (A_s weighted by the stellar spectrum at the planet)\n"
                      "A_g: geometric albedo, zero phase, point star; A_s: spherical albedo; A_obs: depth_reflected (a / Rp)^2 at "
                      f"the observer's phase angle ({np.degrees(out['alpha']):.4f} deg); reflected photons only\n"
                      "lambda_um  A_g  A_s  A_obs")


def write_phase_curve(prefix, header, out):
    """ writes {prefix}_phase_curve.txt: (Rp/R*)^2 Fp/F* toward an observer at each phase angle, in all, thermal and reflected """

    curve = out["phase_curve"]
    names = [f"{part}_{angle:g}deg" for part in ("all", "thermal", "reflected") for angle in curve["phase_angle"]]
    night_side = "heated by T_int" if curve["night_side"] else "dark"
    glint = ", ".join(f"{angle:g}" for angle in curve["phase_angle"][curve["glint"]]) or "none"

    np.savetxt(prefix + "_phase_curve.txt",
               np.column_stack([out["lam"], curve["flux_ratio"].T, curve["flux_ratio_thermal"].T, curve["flux_ratio_reflected"].T]),
               fmt="%.6e", header=header + f"\nphase curve: (Rp/R*)^2 Fp/F* toward an observer at each phase angle [deg]; night side "
                                    f"{night_side}; melt glint at {glint} deg\nlambda_um  " + "  ".join(names))


def write_temperature_profiles(prefix, out):
    """ writes {prefix}_Tprofiles.txt, the visible-area-weighted mean profile of each disk point """

    T_mean = np.array([point["T"] @ point["visible_weight"] for point in out["disk_points"]])
    np.savetxt(prefix + "_Tprofiles.txt", np.column_stack([out["z"] * 1e6, T_mean.T]), fmt="%.6e",
               header="z_um  " + "  ".join(f"T(mu0d={mu0:.3f})" for mu0 in out["mu"]) +
                      "    (visible-area-weighted mean over the facets)")


def write_columns(prefix, out):
    """ writes {prefix}_columns.npz, every column of every disk point """

    facet_grid = out["facet_grid"]
    arrays = dict(z_um=out["z"] * 1e6, mu0d=out["mu"], wmu=out["wmu"], theta_deg=np.degrees(facet_grid.theta),
                  v_theta=facet_grid.exchange_fraction, p_theta=facet_grid.theta_weight,
                  G=[point["smith_G"] for point in out["disk_points"]])
    for i, point in enumerate(out["disk_points"]):
        arrays.update({f"{name_in_file}_{i}": point[name] for name_in_file, name in SAVED_COLUMN_ARRAYS.items()})
    np.savez_compressed(prefix + "_columns.npz", **arrays)


def write_contributions(prefix, out):
    """ writes {prefix}_contributions.npz: starlight absorbed and thermal flux emitted per layer, and their depths """

    contributions = out["contributions"]
    np.savez_compressed(prefix + "_contributions.npz", lam=out["lam"], z_int_um=contributions["z_int"] * 1e6,
                        fractions=contributions["fractions"], heating=contributions["heating"], emission=contributions["emission"],
                        emission_other=contributions["emission_other"], heating_depth_um=contributions["heating_depth"] * 1e6,
                        emission_depth_um=contributions["emission_depth"] * 1e6)


def write_outputs(params, out):
    """ writes all output files of a run """

    prefix, header = params["out_prefix"], make_header(params, out)

    write_spectrum(prefix, header, out)
    if params["return_albedos"]:
        write_albedos(prefix, header, out)
    write_temperature_profiles(prefix, out)
    write_columns(prefix, out)
    if out["contributions"] is not None:
        write_contributions(prefix, out)
    if out["phase_curve"] is not None:
        write_phase_curve(prefix, header, out)
