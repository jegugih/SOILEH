"""
Tests of SOILEH against analytic limits and conservation laws, on a synthetic star and synthetic optics.

Usage, from the repository root:  python -m pytest tests          (needs pytest; about a minute)
"""
import os
import re
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import soileh
from soileh_source import phys_const as pc

T_STAR = 3500.0
SMALL = dict(n_lam=200, n_mu=5, n_theta=5, n_phi=6, n_threads=1)


# ---------------------------------------------------------------- synthetic inputs
@pytest.fixture(scope="module")
def make_params(tmp_path_factory):
    """ returns make(optics rows or None, **changes): the parameters of a small run on synthetic tables """

    folder = tmp_path_factory.mktemp("tables")
    lam = np.geomspace(0.1, 250.0, 3000)
    star = str(folder / "star.txt")
    np.savetxt(star, np.column_stack([lam, np.pi * soileh.planck.calculate_planck(lam, np.array(T_STAR)) * 1e6]))

    # bright at short wavelengths, dark in the thermal infrared: omega*, then delta* [um]
    default_rows = [[0.1, 0.7, 80.0], [2.0, 0.7, 80.0], [5.0, 0.1, 40.0], [250.0, 0.1, 40.0]]

    def make(rows=None, **changes):
        optics = str(folder / f"optics_{len(os.listdir(folder))}.txt")
        np.savetxt(optics, default_rows if rows is None else rows)
        return dict(soileh.PARAMS, stellar_file=star, optics_file=optics, Rstar=0.4, Rp=1.2, a=0.025, roughness_rms=20.0, **SMALL) | changes

    return make


def run(params):
    """ runs SOILEH with every warning an error """

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return soileh.run_soileh(params, verbose=False)


# ---------------------------------------------------------------- analytic limits
def test_blackbody_follows_lambert(make_params):
    """ a smooth blackbody in local equilibrium sends 2/3 S at full phase, and falls off as a Lambert sphere, down to a thin crescent """

    angles = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0])
    out = run(make_params(blackbody=True, soft_shadows=False, eclipse_phase_angle=0.0, phase_curve_angles=angles, n_mu=20))
    assert out["beaming"] == pytest.approx(1.0, abs=1e-6) and out["f_eff"] == pytest.approx(2 / 3, abs=1e-6)
    alpha = np.radians(angles)
    lambert = (np.sin(alpha) + (np.pi - alpha) * np.cos(alpha)) / np.pi
    bolometric = out["phase_curve"]["Fp"] @ out["dlam"]
    assert np.allclose(bolometric / bolometric[0], lambert, rtol=0, atol=1e-4)
    assert np.allclose(bolometric / bolometric[0], lambert, rtol=5e-3, atol=0)


@pytest.mark.parametrize("omega", [0.3, 0.8])
def test_grey_regolith_reflects_as_chandrasekhar(make_params, omega):
    """ with exact angles, the spherical albedo of isotropic scatterers is 1 - 2 sqrt(1 - omega) int H(mu) mu dmu """

    node, weight = np.polynomial.legendre.leggauss(64)
    mu, weight = 0.5 * (node + 1), 0.5 * weight
    H = np.ones(mu.size)
    for _ in range(500):
        H = 1 / (np.sqrt(1 - omega) + 0.5 * omega * (mu * H * weight / (mu[:, None] + mu)).sum(axis=1))
    expected = 1 - 2 * np.sqrt(1 - omega) * np.sum(weight * H * mu)
    out = run(make_params([[0.1, omega, 50.0], [250.0, omega, 50.0]], roughness_rms=0.0, exact_angles=True, n_layers=None, z_max_mult=None,
                          soft_shadows=False, n_mu=12))
    assert out["A_B"] == pytest.approx(expected, abs=2e-3)


def test_night_side_sends_out_the_internal_heat(make_params):
    """ seen from behind, a planet shows the flux sigma T_int^4 """

    out = run(make_params(roughness_rms=0.0, soft_shadows=False, T_int=200.0, phase_curve_angles=[180.0], return_eclipse=False, n_mu=12,
                          exact_angles=True))
    assert out["phase_curve"]["Fp"][0] @ out["dlam"] / (pc.SIGMA_SB * 200.0**4) == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------- conservation and symmetry
@pytest.mark.parametrize("changes", [dict(), dict(roughness_rms=40.0, T_int=150.0), dict(roughness_length=0.01, k_cond=2.0),
                                     dict(exact_angles=True), dict(melt_T=650.0), dict(lit_sky_fractions=False, soft_shadows=False)])
def test_energy_is_conserved(make_params, changes):
    """ each disk point sends out what it receives """

    assert np.allclose(run(make_params(**changes))["energy_ratio"], 1.0, atol=1e-3)


def test_scaling_the_column_changes_nothing(make_params):
    """ delta*, k_cond and roughness_length scaled together stretch the column and leave every flux as it is """

    rows = np.array([[0.1, 0.7, 80.0], [2.0, 0.7, 80.0], [5.0, 0.1, 40.0], [250.0, 0.1, 40.0]])
    one, three = [run(make_params(rows * [1, 1, scale], k_cond=0.1 * scale, roughness_length=0.01 * scale)) for scale in (1.0, 3.0)]
    assert np.allclose(one["depth"], three["depth"], rtol=1e-9, atol=0)


# ---------------------------------------------------------------- shortcuts that must change nothing
ONE_DEPTH = [[0.1, 0.7, 60.0], [2.0, 0.7, 60.0], [5.0, 0.1, 60.0], [250.0, 0.1, 60.0]]      # one extinction length


@pytest.mark.parametrize("soft_shadows", [True, False])
def test_one_extinction_length_changes_nothing(make_params, soft_shadows):
    """ with one extinction length at every wavelength the beam is worked out once for all of them, to the same result """

    # the same optics but for one extinction length that differs by rounding, which takes the general path
    nearly_one_depth = ONE_DEPTH[:-1] + [[250.0, 0.1, 60.0 * (1 + 1e-13)]]
    common = dict(soft_shadows=soft_shadows, phase_curve_angles=[60.0, 120.0], exact_angles=True)
    one, nearly = run(make_params(ONE_DEPTH, **common)), run(make_params(nearly_one_depth, **common))
    assert one["response"].uniform_depths and not nearly["response"].uniform_depths
    for name in ("depth", "depth_thermal", "depth_reflected", "A_g"):
        assert np.allclose(one[name], nearly[name], rtol=1e-9, atol=0, equal_nan=True), name
    assert np.allclose(one["phase_curve"]["flux_ratio"], nearly["phase_curve"]["flux_ratio"], rtol=1e-9, atol=0)
    assert one["A_B"] == pytest.approx(nearly["A_B"], rel=1e-11)
    for point, other in zip(one["disk_points"], nearly["disk_points"]):
        assert np.allclose(point["T"], other["T"], rtol=1e-9, atol=0)
        assert point["energy_ratio"] == pytest.approx(other["energy_ratio"], rel=1e-9)
        assert point["bottom_leak"] == pytest.approx(other["bottom_leak"], rel=1e-7, abs=1e-30)


@pytest.mark.parametrize("soft_shadows", [True, False])
@pytest.mark.parametrize("rows, z_max_mult", [(ONE_DEPTH, 10.0), (None, 40.0)])
def test_single_scattering_needs_no_table(make_params, monkeypatch, soft_shadows, rows, z_max_mult):
    """ with one optical depth, or with columns thick at every wavelength, the single scattering seen is summed without its table """

    params = make_params(rows, soft_shadows=soft_shadows, z_max_mult=z_max_mult, phase_curve_angles=[60.0, 120.0])
    tabulate, tables = soileh.observer.tabulate_single_scattering, []

    def count_tables(*arguments, **options):
        tables.append(1)
        return tabulate(*arguments, **options)

    monkeypatch.setattr(soileh.observer, "tabulate_single_scattering", count_tables)
    short = run(params)
    assert not tables

    # the same run with the shortcut off: every lit point builds its table
    monkeypatch.setattr(soileh.observer, "sum_seen_single_scattering", lambda *arguments: None)
    by_table = run(params)
    assert tables
    assert np.allclose(short["depth_reflected"], by_table["depth_reflected"], rtol=1e-12, atol=0)
    assert np.allclose(short["phase_curve"]["flux_ratio_reflected"], by_table["phase_curve"]["flux_ratio_reflected"], rtol=1e-12, atol=0)


def test_tabulated_planck_function_gives_the_facets_light(make_params):
    """ the thermal flux that the facets exchange, from the Planck function on the heating table's temperatures, is that of the Planck function """

    response = run(make_params())["response"]
    generator = np.random.default_rng(1)
    T, weight = generator.uniform(150.0, 1500.0, (response.n_layers, 30)), generator.uniform(0.0, 1.0, 30)
    exact = response.calculate_thermal_flux(soileh.planck.calculate_planck(response.lam, T)) @ weight
    tabulated = response.sum_thermal_flux(T, weight)
    assert np.sum(np.abs(tabulated - exact) * response.dlam) < 2e-7 * np.sum(exact * response.dlam)
    for floor, tolerance in ((1e-2, 4e-5), (1e-6, 7e-4)):                   # least accurate far out in the Wien tail
        bright = exact > floor * exact.max()
        assert np.allclose(tabulated[bright], exact[bright], rtol=tolerance, atol=0), floor

    # one temperature for all, and temperatures beyond the table, which take its ends
    T_min, T_max = soileh.column.T_TABLE_MIN, soileh.column.T_TABLE_MAX
    even = response.calculate_thermal_flux(soileh.planck.calculate_planck(response.lam, np.full_like(T, 300.0))) @ weight
    assert np.sum(np.abs(response.sum_thermal_flux(np.full_like(T, 300.0), weight) - even) * response.dlam) < 3e-7 * np.sum(even * response.dlam)
    assert np.array_equal(response.sum_thermal_flux(np.full_like(T, 5.0), weight), response.sum_thermal_flux(np.full_like(T, T_min), weight))
    assert np.array_equal(response.sum_thermal_flux(np.full_like(T, 5000.0), weight), response.sum_thermal_flux(np.full_like(T, T_max), weight))


# ---------------------------------------------------------------- roughness and conduction between facets
def test_roughness_beams_and_conduction_evens_it_out(make_params):
    """ a rough surface is brighter toward the star; the closer its crests, the less of that is left, in rock more than in powder """

    def measure(**changes):
        return run(make_params(**changes))["beaming_thermal"]

    smooth, rough = measure(k_cond=2.0, roughness_rms=0.0), measure(k_cond=2.0, roughness_rms=30.0)
    by_length = [measure(k_cond=2.0, roughness_rms=30.0, roughness_length=length) for length in (1e6, 1.0, 0.1, 0.01)]
    assert rough > 1.05 * smooth and by_length[0] == pytest.approx(rough, rel=1e-5)
    assert np.all(np.diff(by_length) < 0) and by_length[-1] > smooth
    assert measure(roughness_rms=30.0, roughness_length=0.01) == pytest.approx(measure(roughness_rms=30.0), rel=0.01)


def test_roughness_conventions_convert():
    """ the slope along one direction, the total slope and the slope angle state the same surface, and convert back """

    rms = np.array([0.0, 5.0, 20.0, 40.0, 60.0])
    total, angle = soileh.facets.convert_rms_to_total(rms), soileh.facets.convert_rms_to_angle(rms)
    assert angle[0] == 0 and np.all(rms[1:] < angle[1:]) and np.all(angle[1:] < total[1:])
    assert soileh.facets.convert_rms_from_angle(angle) == pytest.approx(rms, abs=1e-9)

    # a smooth surface stays exactly smooth, and what is no slope is refused
    assert soileh.facets.convert_rms_from_angle(0.0) == 0 and soileh.facets.convert_rms_from_angle(angle)[0] == 0
    for bad in (-1.0, np.nan, np.inf, 90.0):
        for convert in (soileh.facets.convert_rms_to_angle, soileh.facets.convert_rms_from_angle):
            with pytest.raises(ValueError):
                convert(bad)
    assert soileh.facets.convert_rms_from_total(total) == pytest.approx(rms, abs=1e-9)

    # gentle slopes: the angle is its tangent, and two directions add
    assert soileh.facets.convert_rms_to_angle(0.01) == pytest.approx(np.sqrt(2.0) * 0.01, rel=1e-6)

    # the facets the model builds have that slope angle
    grid = soileh.facets.FacetGrid(30.0, 64, 8)
    assert np.degrees(np.sqrt(np.sum(grid.theta_weight * grid.theta**2))) == pytest.approx(soileh.facets.convert_rms_to_angle(30.0), rel=1e-4)


def test_smooth_surface_has_no_roughness_length(make_params):
    """ without facets there is nothing to conduct between """

    one, other = run(make_params(roughness_rms=0.0)), run(make_params(roughness_rms=0.0, roughness_length=0.001, k_cond=1e-3))
    assert np.array_equal(one["depth"], other["depth"])


# ---------------------------------------------------------------- geometry
def test_eclipse_is_the_phase_curve_at_first_contact(make_params):
    """ the eclipse spectrum is the phase curve at its angle: first contact, or eclipse_phase_angle """

    params = make_params()
    contact = np.arcsin((params["Rstar"] * pc.R_SUN + params["Rp"] * pc.R_EARTH) / (params["a"] * pc.AU))
    out = run(dict(params, phase_curve_angles=[0.0, np.degrees(contact)]))
    zero = run(dict(params, eclipse_phase_angle=0.0))
    assert out["alpha"] == pytest.approx(contact) and zero["alpha_contact"] == pytest.approx(contact)
    assert np.allclose(out["depth"], out["phase_curve"]["flux_ratio"][1], rtol=1e-12, atol=0)
    assert np.allclose(zero["depth"], out["phase_curve"]["flux_ratio"][0], rtol=1e-12, atol=0)
    assert np.sum(zero["Fp"] * zero["dlam"]) > np.sum(out["Fp"] * out["dlam"])


def test_orbital_phases(make_params):
    """ cos(alpha) = -sin(i) cos(2 pi phi): 180 deg at transit, 0 at mid-eclipse, 90 always on a face-on orbit """

    params = make_params(orbital_phases=[0.0, 0.25, 0.5], return_eclipse=False)
    edge_on, face_on = run(params)["phase_curve"], run(dict(params, inclination=0.0))["phase_curve"]
    assert np.allclose(edge_on["phase_angle"], [180.0, 90.0, 0.0], atol=1e-5) and np.allclose(face_on["phase_angle"], 90.0)
    assert np.allclose(face_on["flux_ratio"], edge_on["flux_ratio"][1], rtol=1e-9, atol=0)


def test_orbital_phases_are_symmetric(make_params):
    """ an edge-on orbit looks the same before and after the eclipse, also where sin(alpha) rounds onto a disk node """

    curve = run(make_params(n_mu=7, orbital_phases=[1 / 12, 11 / 12], return_eclipse=False))["phase_curve"]
    assert np.allclose(curve["flux_ratio"][0], curve["flux_ratio"][1], rtol=1e-12, atol=0)


def test_rings_in_sight_add_up_to_the_lit_disk():
    """ the arcs of the rings that the observer sees, with the weights of the disk, add up to the lit share of the disk seen and to Lambert's law, in one zone or two """

    alpha = np.radians(np.arange(0.0, 180.1, 5.0))
    lit, lambert = (1 + np.cos(alpha)) / 2, (np.sin(alpha) + (np.pi - alpha) * np.cos(alpha)) / np.pi
    for mu0, weight in (soileh.grids.make_gauss_nodes(20), soileh.sinter_melt.make_zone_nodes([0.0, 0.3, 1.0], 20)[:2]):
        seen = np.array([np.sum(ring_weight * mu, axis=1) for mu, _, ring_weight in
                         (soileh.observer.make_ring_nodes(value, alpha) for value in mu0)])           # (k, a)
        assert seen.T @ weight / np.pi == pytest.approx(lit, abs=2e-4)
        assert seen.T @ (weight * mu0) / (2 * np.pi / 3) == pytest.approx(lambert, abs=2e-4)

        # whole rings at zero phase, and nothing of the day side from behind
        assert seen[:, 0] == pytest.approx(2 * np.pi * mu0, rel=1e-12) and not seen[:, -1].any()


def test_day_side_is_the_gauss_sum_of_its_rings(make_params):
    """
    seven rings with their Gauss weights are within 0.2% of the full-phase flux of four times as many at every phase, and
    within 0.4% of the flux at that phase up to 90 deg and 1.5% up to 120 deg
    """

    angles = np.arange(0.0, 180.1, 6.0)
    coarse, fine = [run(make_params(n_mu=n_mu, phase_curve_angles=angles, return_eclipse=False)) for n_mu in (7, 28)]
    curve = coarse["phase_curve"]
    for micron in (4.5, 15.0):
        at = np.argmin(np.abs(coarse["lam"] - micron))
        difference = curve["flux_ratio"][:, at] - fine["phase_curve"]["flux_ratio"][:, at]
        assert np.abs(difference).max() < 2e-3 * fine["phase_curve"]["flux_ratio"][0, at], micron
        within = angles <= 120.0
        relative = np.abs(difference[within] / fine["phase_curve"]["flux_ratio"][within, at])
        assert relative[angles[within] <= 90.0].max() < 4e-3 and relative.max() < 1.5e-2, micron
    assert np.all(curve["Fp_thermal"] >= 0) and np.all(curve["Fp_reflected"] >= 0)


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_bad_fluxes_are_caught(make_params, monkeypatch):
    """ a thermal or a reflected flux of the planet that is negative or not finite is warned of, and is an error with strict """

    params = make_params(phase_curve_angles=[60.0])
    kept = soileh.phase_curve.pick_ring_flux
    for spoil, name in ((lambda thermal, reflected: (-thermal, reflected), "thermal"),
                        (lambda thermal, reflected: (thermal, reflected * np.nan), "reflected")):
        monkeypatch.setattr(soileh.phase_curve, "pick_ring_flux", lambda point: spoil(*kept(point)))
        with pytest.warns(soileh.phase_curve.FluxWarning, match=name):
            soileh.run_soileh(params, verbose=False, show_progress=False)
        with pytest.raises(soileh.phase_curve.FluxWarning, match=name):
            soileh.run_soileh(dict(params, strict=True), verbose=False, show_progress=False)


def test_flux_check_allows_rounding_only():
    """ a flux below zero by less than 1e-6 of the largest at its phase angle passes, and so does a dark planet; more, or a flux that is not finite, is named with its angle """

    check = soileh.phase_curve.check_fluxes
    alpha, good, flux = np.radians([0.0, 90.0, 180.0]), np.ones((3, 4)), np.ones((3, 4))
    flux[2], flux[1, 0] = 0.0, -0.5e-6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check(alpha, dict(thermal=flux, reflected=good))
    for bad in (-2e-6, np.inf, np.nan):
        flux[1, 0] = bad
        for fluxes, name in ((dict(thermal=flux, reflected=good), "thermal"), (dict(thermal=good, reflected=flux), "reflected")):
            with pytest.warns(soileh.phase_curve.FluxWarning, match=rf"{name} flux is not finite or is negative at 1 of 3 phase angles \(90 deg\)"):
                check(alpha, fluxes)


def test_phase_curve_does_not_step_at_a_quarter_phase(make_params):
    """ angles that rounding puts either side of 90 deg agree: the sum has no special case at a quarter phase """

    curve = run(make_params(n_mu=7, phase_curve_angles=[90.0 - 1e-12, 90.0, 90.0 + 1e-12], return_eclipse=False))["phase_curve"]
    assert np.allclose(curve["flux_ratio"][0], curve["flux_ratio"][2], rtol=1e-9, atol=0)


# ---------------------------------------------------------------- sintering and melt
def test_twilight_melt_is_lit_by_the_stellar_disk(make_params):
    """ melt that reaches past the terminator keeps the starlight of the part of the disk that is up: a trace of internal heat changes nothing """

    outs = [run(make_params(roughness_rms=0.0, a=0.004, melt_T=1200.0, T_int=T_int, phase_curve_angles=[90.0], return_eclipse=False))
            for T_int in (0.0, 20.0)]
    curves = [out["phase_curve"] for out in outs]
    assert curves[0]["twilight_points"][0].get("melt", False) and curves[0]["twilight_points"][0]["T"].max() > 1000.0
    at_15um = np.argmin(np.abs(outs[0]["lam"] - 15.0))                       # where a 23 K night side adds nothing
    assert curves[1]["flux_ratio_thermal"][0, at_15um] == pytest.approx(curves[0]["flux_ratio_thermal"][0, at_15um], rel=1e-5)


def test_melt_ignores_the_depth_of_the_column(make_params):
    """ with internal heat the bottom of the column warms with its depth; what melts depends on the layers the starlight heats """

    replaced = []
    for z_max_mult, n_layers in ((10.0, 80), (20.0, 80), (20.0, 160)):
        out = run(make_params(roughness_rms=0.0, T_int=600.0, melt_T=1200.0, k_cond=1e-3, z_max_mult=z_max_mult, n_layers=n_layers))
        replaced.append(out["melt"]["f_replaced"])
    assert 0.1 < replaced[0] < 0.3 and np.ptp(replaced) < 0.01


def test_sintering_reaches_past_the_terminator(make_params):
    """ a day side sintered down to the terminator leaves rock past it where it is as hot, and that night side is the rock's """

    rock = [[0.1, 0.2, 30.0], [2.0, 0.2, 30.0], [5.0, 0.05, 20.0], [250.0, 0.05, 20.0]]
    common = dict(roughness_rms=0.0, T_int=700.0, phase_curve_angles=[90.0, 180.0])
    out = run(make_params(sinter_T=600.0, sinter_optics_file=make_params(rock)["optics_file"], sinter_k_cond=2.0, k_cond=1e-3, **common))
    all_rock = run(make_params(rock, k_cond=2.0, shoe_B0=0.0, **common))                    # rock has no shadow-hiding surge
    assert out["sinter"]["f_sintered"] == 1.0 and out["phase_curve"]["night_point"]["sintered"]
    assert all(point["sintered"] for point in out["phase_curve"]["twilight_points"])
    assert np.allclose(out["phase_curve"]["flux_ratio"][1], all_rock["phase_curve"]["flux_ratio"][1], rtol=1e-9, atol=0)


def test_contributions_add_up(make_params):
    """ the layers, the light of other facets, melt and the night side add up to the thermal flux, for a thin crescent too """

    for angle in (None, 60.0, 170.0):
        out = run(make_params(eclipse_phase_angle=angle, T_int=150.0, return_contributions=True))
        seen = out["Fp_thermal"] > 1e-12 * out["Fp_thermal"].max()
        assert np.abs(out["contributions"]["emission_closure"][seen]).max() < 1e-9


# ---------------------------------------------------------------- what a user meets first
def test_readme_example(tmp_path, monkeypatch, capsys):
    """ the example of README.md runs, and gives the numbers that the text states """

    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as file:
        text = file.read()
    example = next(block for block in re.findall(r"```python\n(.*?)```", text, re.S) if "example_star.txt" in block)
    total, lam, reflected = [float(value) for value in re.search(
        r"expect about \*\*([\d.]+) ppm at ([\d.]+) µm\*\*, including ([\d.]+) ppm of reflected light", text).groups()]
    monkeypatch.chdir(tmp_path)
    names = {}
    exec(example, names)
    results = [line for line in capsys.readouterr().out.splitlines() if not line.startswith("disk points")]    # not the progress line
    printed = [float(value) for value in re.findall(r": ([\d.]+)", "\n".join(results))]
    assert printed[0] == pytest.approx(lam, abs=0.006)
    assert printed[1] == pytest.approx(total, abs=0.5) and printed[3] == pytest.approx(reflected, abs=0.5)    # stated to the ppm


@pytest.mark.parametrize("bad", [dict(roughness_rms=95.0), dict(soft_shadows="yes"), dict(no_such_parameter=1), dict(inclination=100.0),
                                 dict(phase_curve_angles=[0.0], orbital_phases=[0.5]), dict(roughness_length=0.0)])
def test_bad_parameters_are_refused(make_params, bad):
    with pytest.raises(ValueError):
        soileh.run_soileh(make_params(**bad), verbose=False)
