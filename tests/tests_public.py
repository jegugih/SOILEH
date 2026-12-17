"""
Tests of SOILEH against analytic limits and conservation laws, on a synthetic star and synthetic optics.

Usage, from the repository root:  python -m pytest tests/tests_public.py          (needs pytest; about a minute)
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
    """ a smooth blackbody in local equilibrium sends 2/3 S at full phase, and falls off as a Lambert sphere """

    angles = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    out = run(make_params(blackbody=True, soft_shadows=False, eclipse_phase_angle=0.0, phase_curve_angles=angles, n_mu=20))
    assert out["beaming"] == pytest.approx(1.0, abs=1e-3) and out["f_eff"] == pytest.approx(2 / 3, abs=1e-3)
    alpha = np.radians(angles)
    lambert = (np.sin(alpha) + (np.pi - alpha) * np.cos(alpha)) / np.pi
    bolometric = out["phase_curve"]["Fp"] @ out["dlam"]
    assert np.allclose(bolometric / bolometric[0], lambert, atol=1e-3)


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
    assert np.allclose(one["depth"], three["depth"], rtol=1e-9)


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
    assert np.allclose(out["depth"], out["phase_curve"]["flux_ratio"][1], rtol=1e-12)
    assert np.allclose(zero["depth"], out["phase_curve"]["flux_ratio"][0], rtol=1e-12)
    assert np.sum(zero["Fp"] * zero["dlam"]) > np.sum(out["Fp"] * out["dlam"])


def test_orbital_phases(make_params):
    """ cos(alpha) = -sin(i) cos(2 pi phi): 180 deg at transit, 0 at mid-eclipse, 90 always on a face-on orbit """

    params = make_params(orbital_phases=[0.0, 0.25, 0.5], return_eclipse=False)
    edge_on, face_on = run(params)["phase_curve"], run(dict(params, inclination=0.0))["phase_curve"]
    assert np.allclose(edge_on["phase_angle"], [180.0, 90.0, 0.0], atol=1e-5) and np.allclose(face_on["phase_angle"], 90.0)
    assert np.allclose(face_on["flux_ratio"], edge_on["flux_ratio"][1], rtol=1e-9)


def test_contributions_add_up(make_params):
    """ the layers, the light of other facets, melt and the night side add up to the thermal flux, for a thin crescent too """

    for angle in (None, 60.0, 179.0):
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
    printed = [float(value) for value in re.findall(r": ([\d.]+)", capsys.readouterr().out)]
    assert printed[0] == pytest.approx(lam, abs=0.006)
    assert printed[1] == pytest.approx(total, abs=0.06) and printed[3] == pytest.approx(reflected, abs=0.06)


@pytest.mark.parametrize("bad", [dict(roughness_rms=95.0), dict(soft_shadows="yes"), dict(no_such_parameter=1), dict(inclination=100.0),
                                 dict(phase_curve_angles=[0.0], orbital_phases=[0.5]), dict(roughness_length=0.0)])
def test_bad_parameters_are_refused(make_params, bad):
    with pytest.raises(ValueError):
        soileh.run_soileh(make_params(**bad), verbose=False)
