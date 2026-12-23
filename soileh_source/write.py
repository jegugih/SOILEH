""" prints the summary of a run and writes its output files """

import datetime
import hashlib
import json
import os
import subprocess
import sys
import threading

import numpy as np

from soileh_source import column
from soileh_source import disk
from soileh_source import disk_point
from soileh_source import facets
from soileh_source import observer
from soileh_source import stellar_disk
from soileh_source.parameters import list_phase_curve_angles, list_sintered_parameters

# arrays of each disk point in {prefix}_columns.npz: name in the file, name in the code
SAVED_COLUMN_ARRAYS = dict(T="T", c="cos_incidence", area="area", v="exchange_fraction", weight="visible_weight", it="tilt_bin")


# ---------------------------------------------------------------- progress of a run
class Progress:
    """
    prints how many disk points of a run are solved, on one line that it rewrites: "disk points: 5/11 solved"
    the total grows as the run finds that it needs more of them, and the line then says what for:
    "disk points: 13/14 solved (11, +2 hot cap, +1 night side)"
    in a terminal only; elsewhere, one line at the end
    """

    def __init__(self):
        self.n_solved, self.n_total, self.n_expected = 0, 0, 0
        self.reason, self.n_added = None, {}
        self.lock = threading.Lock()
        self.rewrites = sys.stdout.isatty()

    def explain(self, reason):
        """ names what the points that are not expected are solved for from here on, e.g. "hot cap" """

        with self.lock:
            self.reason = reason

    def expect(self, n_points):
        """ adds points that are about to be solved to the total """

        with self.lock:
            self.n_total += n_points
            self.n_expected += n_points
            self.print_line()

    def start_point(self):
        """ counts a point that starts being solved, unless expect has counted it """

        with self.lock:
            if self.n_expected > 0:
                self.n_expected -= 1
            else:
                self.n_total += 1
                self.n_added[self.reason] = self.n_added.get(self.reason, 0) + 1

    def finish_point(self):
        """ counts a solved point """

        with self.lock:
            self.n_solved += 1
            self.print_line()

    def make_line(self):
        """ returns the line: the count, and what the points beyond those expected at the start were solved for """

        line = f"disk points: {self.n_solved}/{self.n_total} solved"
        if self.n_added:
            added = ", ".join(f"+{count} {reason or 'more'}" for reason, count in self.n_added.items())
            line += f" ({self.n_total - sum(self.n_added.values())}, {added})"

        return line

    def print_line(self):
        """ rewrites the line, in a terminal """

        if self.rewrites:
            print("\r" + self.make_line(), end="", flush=True)

    def finish(self):
        """ ends the line, or prints it where it was not rewritten """

        print("" if self.rewrites else self.make_line(), flush=True)


# ---------------------------------------------------------------- texts
def make_melt_summary(melt):
    """ makes a one-line summary of the melt step """

    if melt["mu_edge"] < 1 and not melt["replaced"].any():
        action = "not replaced (melt_replace = False)"
    else:
        action = f"replaced by melt or glass (mu0 > {melt['mu_edge']:.4f})"
    surface = "sintered rock" if melt["tested_rock"] else "regolith"

    return (f"melt_T = {melt['T_solidus']:g} K ({melt['test']}), melt_n = {melt['n']:g}: dayside share of {surface} above it "
            f"{melt['f_surface']:.3f} at the surface, {melt['f_column']:.3f} anywhere above {1e6 * melt['z_tested']:.3g} um; "
            f"{melt['f_replaced']:.3f} {action}, {melt['f_liquid']:.3f} still liquid"
            + (f"; glint at the eclipse = {melt['glint']}" if "glint" in melt else ""))


def make_sinter_summary(params, sinter, out=None):
    """ makes a one-line summary of the sintering; out: the run's results, for where the rock's optics came from """

    rock = list_sintered_parameters(params)
    optics = params["sinter_optics_file"]
    if out is not None and out.get("sintered_optics_source") == "response":
        optics = f"a sintered_response passed without a check (optics sha256 {hash_optics(out['sintered_response'])[:12]})"

    return (f"sinter_T = {sinter['T_sinter']:g} K ({sinter['test']}): dayside share of loose regolith above it "
            f"{sinter['f_above']:.3f} (mu0 > {sinter['mu_edge']:.4f}), {sinter['f_sintered']:.3f} sintered rock of {optics}, "
            f"k_cond = {(rock['k_cond'] if out is None or out.get('sintered_response') is None else out['sintered_response'].k_cond):g} W/m/K, "
            f"roughness_rms = {rock['roughness_rms']:g} deg, "
            f"roughness_length = {rock['roughness_length']} m"
            + (f"; tested above {1e6 * sinter['z_tested']:.3g} um" if sinter["test"] == "column" else "; top layer tested"))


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
            f"star radius = {np.degrees(out['theta_star']):.4f} deg, "
            f"finite_star = {params['finite_star']}, ld_u = {params['ld_u']:g}; "
            f"<p (1 + B_S0 B_S)> = {np.min(single_scattering):.5f}-{np.max(single_scattering):.5f}")


def make_header(params, out, solution):
    """
    makes the header line with the parameters of the run and what belongs to one solution of the disk: its lighting,
    its melt and, for the eclipse spectrum, its beaming; solution: out["eclipse"] or out["phase_curve"]
    """

    weathered = ""
    if params["weathering_fraction"] > 0 and out.get("optics_source", "file") == "file":
        weathered = (f", weathered by {params['weathering_fraction']:g} of {params['weathering_file']} "
                     f"{params['weathering_site']} the grains")
        if params["weathering_site"] == "inside":
            weathered += f" (grain_size = {params['grain_size']:g} um, grain_n = {params['grain_n']:g})"
    optics = "blackbody" if params["blackbody"] else params["optics_file"]
    if out.get("optics_source") == "response":
        optics = f"those of a response passed without a check (sha256 {hash_optics(out['response'])[:12]}), not optics_file"
    header = (f"optics = {optics}{weathered}; star = {params['stellar_file']}; "
              f"Rstar = {params['Rstar']} R_sun, Rp = {params['Rp']} R_earth, "
              f"a = {params['a']} AU, k_cond = {out['response'].k_cond:g} W/m/K, T_int = {params['T_int']} K, "
              f"roughness_rms = {params['roughness_rms']} deg one-directional (total {facets.convert_rms_to_total(params['roughness_rms']):.2f} deg, "
              f"slope angle {facets.convert_rms_to_angle(params['roughness_rms']):.2f} deg), "
              f"roughness_length = {params['roughness_length']} m, rerad = {params['rerad']}, "
              f"n_mu = {params['n_mu']}, n_theta = {params['n_theta']}, n_phi = {params['n_phi']}; ")
    if "beaming" in solution:
        header += f"eclipse_phase_angle = {np.degrees(out['alpha']):.4f} deg, beaming = {solution['beaming']:.5f}, "
    header += (f"area ratio = {solution['facet_grid'].area_ratio:.5f}; lit_sky_fractions = {solution['lit_sky_fractions']}, "
               f"soft_shadows = {solution['soft_shadows']}; {out['response'].n_layers} layers to "
               f"{out['response'].z_int[-1] * 1e6:.4g} um")
    if out["response"].exact_angles:
        header += "; column radiation exact in angle (exact_angles = True)"
    if solution["sinter"] is not None:
        header += "; " + make_sinter_summary(params, solution["sinter"], out)
    if solution["melt"] is not None:
        header += "; " + make_melt_summary(solution["melt"])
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

    print("[phase curve] F_p / (2/3 S + F_int) at " + ", ".join(f"{angle:.4g}" for angle in curve["phase_angle"]) + " deg: "
          + ", ".join(f"{value:.4f}" for value in bolometric))


def print_summary(params, out):
    """ prints the summary of a run """

    if out["backscatter"] is not None:
        print_backscatter(out)
    print_disk_points(out)
    print(f"[albedo] Bond albedo A_B = {out['A_B']:.4f}")
    if out["sinter"] is not None:
        print(f"[sinter] {make_sinter_summary(params, out['sinter'], out)}")
    if out["melt"] is not None:
        print(f"[melt] {make_melt_summary(out['melt'])}")
    if out["phase_curve"] is not None:
        print_phase_curve(out)
    beaming = "no eclipse spectrum" if out["eclipse"] is None else f"F_p / (2/3 S + F_int) = {out['beaming']:.4f}"
    print(f"[disk] roughness_rms = {params['roughness_rms']:g}, rerad = {params['rerad']}, lit_sky_fractions = {out['lit_sky_fractions']}, "
          f"soft_shadows = {out['soft_shadows']}: {beaming}, "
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
                      "A_g: geometric albedo, zero phase, seen from the star's center, of the day side as lit (under a stellar disk with soft_shadows); A_s: spherical albedo; A_obs: depth_reflected (a / Rp)^2 at "
                      f"the observer's phase angle ({np.degrees(out['alpha']):.4f} deg); reflected photons only\n"
                      "lambda_um  A_g  A_s  A_obs")


def write_phase_curve(prefix, header, params, out):
    """ writes {prefix}_phase_curve.txt: (Rp/R*)^2 Fp/F* toward an observer at each phase angle, in all, thermal and reflected """

    curve = out["phase_curve"]
    labels, orbit = [f"{angle:g}deg" for angle in curve["phase_angle"]], ""
    if curve["orbital_phase"] is not None:
        labels = [f"phase{phase:g}" for phase in curve["orbital_phase"]]
        orbit = (f"\norbital phases (0 at transit) of a circular orbit at inclination = {params['inclination']:g} deg, at the phase angles "
                 + ", ".join(f"{angle:.4f}" for angle in curve["phase_angle"]) + " deg")
    names = [f"{part}_{label}" for part in ("all", "thermal", "reflected") for label in labels]
    night_side = "heated by T_int" if curve["night_side"] else "dark"
    glint = ", ".join(f"{angle:g}" for angle in curve["phase_angle"][curve["glint"]]) or "none"

    np.savetxt(prefix + "_phase_curve.txt",
               np.column_stack([out["lam"], curve["flux_ratio"].T, curve["flux_ratio_thermal"].T, curve["flux_ratio_reflected"].T]),
               fmt="%.6e", header=header + f"\nphase curve: (Rp/R*)^2 Fp/F* toward an observer at each phase angle [deg]; night side "
                                    f"{night_side}; melt glint at {glint} deg{orbit}\nlambda_um  " + "  ".join(names))


def write_temperature_profiles(prefix, out):
    """
    writes {prefix}_Tprofiles.txt, the visible-area-weighted mean profile of each disk point; a point of sintered rock
    has its own depths, so its profile is interpolated to the regolith's, and is nan below the rock's column
    """

    def calculate_mean_profile(point):
        """ returns the mean profile of a disk point at the depths of the file """
        profile = point["T"] @ point["visible_weight"]
        return np.interp(out["z"], point["z"], profile, right=np.nan) if "z" in point else profile

    T_mean = np.array([calculate_mean_profile(point) for point in out["disk_points"]])
    sintered = "; sintered rock interpolated from its own depths" if any("z" in point for point in out["disk_points"]) else ""
    np.savetxt(prefix + "_Tprofiles.txt", np.column_stack([out["z"] * 1e6, T_mean.T]), fmt="%.6e",
               header="z_um  " + "  ".join(f"T(mu0d={mu0:.3f})" for mu0 in out["mu"]) +
                      f"    (visible-area-weighted mean over the facets{sintered})")


def write_columns(prefix, out):
    """ writes {prefix}_columns.npz, every column of every disk point """

    facet_grid = out["facet_grid"]
    arrays = dict(z_um=out["z"] * 1e6, mu0d=out["mu"], wmu=out["wmu"], theta_deg=np.degrees(facet_grid.theta),
                  v_theta=facet_grid.exchange_fraction, p_theta=facet_grid.theta_weight,
                  G=[point["smith_G"] for point in out["disk_points"]])
    for i, point in enumerate(out["disk_points"]):
        arrays.update({f"{name_in_file}_{i}": point[name] for name_in_file, name in SAVED_COLUMN_ARRAYS.items()})

        # the depths and the facets of a point of sintered rock, which are not the regolith's
        if "z" in point:
            rock_grid = point["facet_grid"]
            arrays.update({f"z_um_{i}": point["z"] * 1e6, f"theta_deg_{i}": np.degrees(rock_grid.theta),
                           f"v_theta_{i}": rock_grid.exchange_fraction, f"p_theta_{i}": rock_grid.theta_weight})
    np.savez_compressed(prefix + "_columns.npz", **arrays)


def write_contributions(prefix, out):
    """ writes {prefix}_contributions.npz: starlight absorbed and thermal flux emitted per layer, and their depths """

    contributions = out["contributions"]
    np.savez_compressed(prefix + "_contributions.npz", lam=out["lam"], z_int_um=contributions["z_int"] * 1e6,
                        fractions=contributions["fractions"], heating=contributions["heating"], emission=contributions["emission"],
                        emission_other=contributions["emission_other"], emission_pool=contributions["emission_pool"],
                        emission_sintered=contributions["emission_sintered"], emission_melt=contributions["emission_melt"],
                        emission_night=contributions["emission_night"],
                        emission_closure=contributions["emission_closure"],
                        emission_fraction=contributions["emission_fraction"], heating_fraction=contributions["heating_fraction"],
                        heating_depth_um=contributions["heating_depth"] * 1e6,
                        emission_depth_um=contributions["emission_depth"] * 1e6)


# ---------------------------------------------------------------- what a run was, for whoever reads its files later
def hash_file(path):
    """ returns the SHA-256 of a file's bytes as hex, None if it can't be read """

    try:
        with open(path, "rb") as file:
            return hashlib.sha256(file.read()).hexdigest()
    except (OSError, TypeError):
        return None


def read_file_header(path, n_lines=6):
    """ returns the comment lines at the top of a text table, which say how it was made; [] if it can't be read """

    try:
        with open(path, errors="replace") as file:
            lines = [line.rstrip("\n") for _, line in zip(range(n_lines), file)]
    except (OSError, TypeError):
        return []

    return [line for line in lines if line.startswith("#")]


def find_model_commit():
    """ returns the git commit of the model's source and whether its files differ from it; None each outside a repository """

    folder = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True)
        status = subprocess.run(["git", "-C", folder, "status", "--porcelain", "--", ".", "../soileh.py"], capture_output=True,
                                text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None, None

    return commit.stdout.strip(), bool(status.stdout.strip())


def describe_convergence(points):
    """ returns how far the solves of some disk points got, as a dict: pool iteration, Newton residual and temperatures """

    if not points:
        return None
    n_iterations = max(point["n_pool_iterations"] for point in points)
    pool_change = max(point["pool_change"] for point in points)
    newton_residual = max(point["newton_residual"] for point in points)

    # a point without columns has no temperatures: the twilight of a smooth planet that nothing heats where the star is down
    temperatures = [point["T"] for point in points if point["T"].size]
    T_min = min((T.min() for T in temperatures), default=None)
    T_max = max((T.max() for T in temperatures), default=None)

    return dict(pool_iterations_max=n_iterations, pool_change_max=pool_change, pool_tolerance=disk_point.POOL_TOLERANCE,
                pool_converged=bool(pool_change < disk_point.POOL_TOLERANCE),
                newton_residual_max=newton_residual, newton_tolerance=column.NEWTON_TOLERANCE,
                newton_converged=bool(newton_residual < column.NEWTON_TOLERANCE),
                T_min_K=T_min, T_max_K=T_max, T_table_K=[column.T_TABLE_MIN, column.T_TABLE_MAX],
                T_within_table=bool(T_min is None or (T_min >= column.T_TABLE_MIN and T_max <= column.T_TABLE_MAX)))


def name_surface(point):
    """ returns the surface of a disk point: "regolith", "rock" (sintered) or "melt" """

    return "melt" if point.get("melt", False) else "rock" if point.get("sintered", False) else "regolith"


def describe_solution(solution):
    """ returns what the metadata keeps of one solution of the disk, out["eclipse"] or out["phase_curve"], as a dict """

    energy_ratio = solution["energy_ratio"]
    sinter, melt = solution["sinter"], solution["melt"]

    # every point that was solved for it: the day side, the twilight zone and the night side
    points = solution["disk_points"] + solution["twilight_points"]
    if solution.get("night_point") is not None:
        points = points + [solution["night_point"]]

    return dict(lighting=solution["lighting"], n_disk_points=len(solution["disk_points"]),
                n_twilight_rings=len(solution["twilight_points"]), starlight_caught=solution.get("starlight_caught"),
                A_B=solution.get("A_B"), energy_ratio=[np.nanmin(energy_ratio), np.nanmax(energy_ratio)],
                area_ratio=solution["facet_grid"].area_ratio,
                sinter=None if sinter is None else dict(mu_edge=sinter["mu_edge"], f_above=sinter["f_above"],
                                                        f_sintered=sinter["f_sintered"]),
                melt=None if melt is None else dict(summary=make_melt_summary(melt), mu_edge=melt["mu_edge"],
                                                    f_replaced=melt["f_replaced"], f_liquid=melt["f_liquid"]),
                past_terminator=dict(twilight=[name_surface(point) for point in solution["twilight_points"]],
                                     night=None if solution.get("night_point") is None else name_surface(solution["night_point"])),
                convergence=describe_convergence(points))


def hash_optics(response):
    """ returns the SHA-256 of the optics that a column response was built from, omega* and delta* on its grid, as hex """

    return hashlib.sha256(np.ascontiguousarray(np.stack([response.omega_star, response.delta_star])).tobytes()).hexdigest()


def describe_optics(path, source, response):
    """
    returns what the metadata keeps of a surface's optics: the file, its SHA-256 and header, or for optics that came
    with a response passed without a check, which the file did not give, the SHA-256 of those optics themselves
    """

    described = dict(source=source, used_sha256=hash_optics(response))
    if source == "file":
        described.update(file=path, sha256=hash_file(path), header=read_file_header(path))
    elif source == "response":
        described.update(file=None, unused_file=path)

    return described


def make_metadata(params, out):
    """ returns what a run was, as a dict that json can write: parameters, inputs, grids, and each solution of the disk """

    response = out["response"]
    commit, modified = find_model_commit()
    metadata = dict(
        model=dict(name="soileh", commit=commit, modified_since_commit=modified),
        written=datetime.datetime.now().isoformat(timespec="seconds"),
        parameters=dict(params),
        inputs=dict(optics=describe_optics(params["optics_file"], out.get("optics_source", "file"), response),
                    star=dict(file=params["stellar_file"], sha256=hash_file(params["stellar_file"]),
                              header=read_file_header(params["stellar_file"]))),
        roughness_rms=dict(one_directional_deg=params["roughness_rms"],
                           total_deg=facets.convert_rms_to_total(params["roughness_rms"]),
                           slope_angle_deg=float(facets.convert_rms_to_angle(params["roughness_rms"])),
                           convention="roughness_rms is the one-directional RMS slope; labels made before 2026-11-22 gave the total slope; "
                                      "slope_angle_deg is the RMS of the slope angle that thermophysical models of asteroids quote"),
        column=dict(exact_angles=response.exact_angles, n_layers=response.n_layers, n_layers_needed=response.n_layers_needed,
                    z_max_mult=response.z_max_mult, top_layer_um=response.dz[0] * 1e6, bottom_depth_um=response.z_int[-1] * 1e6,
                    beam_leak=response.beam_leak, k_cond=response.k_cond),
        quadrature=dict(n_lam=response.lam.size, n_mu=params["n_mu"], n_theta=params["n_theta"], n_phi=params["n_phi"],
                        exit_nodes=(observer.EXIT_PANEL_EDGES.size - 1) * observer.N_EXIT_NODES,
                        ring_nodes=observer.N_RING_NODES, disk_radii=stellar_disk.N_DISK_RADII,
                        disk_angles=stellar_disk.N_DISK_ANGLES, shadow_levels=facets.N_SHADOW_LEVELS,
                        twilight_rings=disk.N_TWILIGHT_RINGS),
        star_radius_deg=np.degrees(out["theta_star"]), first_contact_deg=np.degrees(out["alpha_contact"]), eclipse=None,
        phase_curve=None)
    if out["sintered_response"] is not None:
        rock = out["sintered_response"]
        metadata["inputs"]["sinter_optics"] = describe_optics(params["sinter_optics_file"],
                                                              out.get("sintered_optics_source", "file"), rock)
        metadata["sintered_column"] = dict(n_layers=rock.n_layers, z_max_mult=rock.z_max_mult, top_layer_um=rock.dz[0] * 1e6,
                                           bottom_depth_um=rock.z_int[-1] * 1e6, beam_leak=rock.beam_leak, k_cond=rock.k_cond)
    if params["weathering_file"] is not None:
        metadata["inputs"]["weathering"] = dict(file=params["weathering_file"], sha256=hash_file(params["weathering_file"]),
                                                applied=params["weathering_fraction"] > 0 and out.get("optics_source", "file") == "file")

    # the eclipse spectrum: the planet seen from one phase angle, its thermal and its reflected light alike
    if out["eclipse"] is not None:
        metadata["eclipse"] = dict(describe_solution(out["eclipse"]), beaming=out["eclipse"]["beaming"],
                                   phase_angle_deg=np.degrees(out["alpha"]))

    # the phase curve: observers at the phase angles, geometry in full
    if out["phase_curve"] is not None:
        curve = out["phase_curve"]
        metadata["phase_curve"] = dict(describe_solution(curve), phase_angles_deg=curve["phase_angle"],
                                       orbital_phases=curve["orbital_phase"],
                                       night_side="heated by T_int" if curve["night_side"] else "dark",
                                       glint_at_deg=curve["phase_angle"][curve["glint"]])

    return metadata


def convert_for_json(value):
    """ converts what json can't write: arrays to lists, NumPy numbers to Python's, anything else to its text """

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()

    return str(value)


def write_metadata(prefix, params, out):
    """
    writes {prefix}_metadata.json: what the run was (read.read_metadata reads it back); it appears whole or not at all,
    since it is written under another name first
    """

    path = prefix + "_metadata.json"
    with open(path + ".part", "w") as file:
        json.dump(make_metadata(params, out), file, indent=1, default=convert_for_json)
    os.replace(path + ".part", path)


def list_output_files(params):
    """ returns the paths of the files that a run with these parameters writes, the metadata last; [] without out_prefix """

    prefix = params["out_prefix"]
    if not prefix:
        return []
    endings = []
    if params["return_eclipse"]:
        endings += ["_spectrum.txt", "_albedo.txt"]
        endings += ["_contributions.npz"] * bool(params["return_contributions"])
    endings += ["_Tprofiles.txt", "_columns.npz"] + ["_phase_curve.txt"] * (list_phase_curve_angles(params) is not None)

    return [prefix + ending for ending in endings + ["_metadata.json"]]


def write_outputs(params, out):
    """
    writes all output files of a run; the spectrum and the albedos only with an eclipse spectrum, and with it the
    contributions if they were asked for
    the metadata is written last and says which results the run has: an older one under the same prefix goes first, so
    that an interrupted run leaves none, and files of results that this run doesn't have are not its own
    """

    prefix = params["out_prefix"]
    if os.path.exists(prefix + "_metadata.json"):
        os.remove(prefix + "_metadata.json")

    if out["eclipse"] is not None:
        header = make_header(params, out, out["eclipse"])
        write_spectrum(prefix, header, out)
        write_albedos(prefix, header, out)
        if out["contributions"] is not None:
            write_contributions(prefix, out)
    write_temperature_profiles(prefix, out)
    write_columns(prefix, out)
    if out["phase_curve"] is not None:
        write_phase_curve(prefix, make_header(params, out, out["phase_curve"]), params, out)
    write_metadata(prefix, params, out)
