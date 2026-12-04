#!/usr/bin/env python3
r"""
Exact one-dimensional wave-packet dynamics of ⁷⁹Br₂⁺ in a coherent, equal-weight
superposition of the D₃ (doublet) and Q₁ (quartet) electronic states, built on
the Wavepacket library (https://github.com/ulflor/wavepacket).

Physical model
--------------
The nuclear coordinate is the internuclear distance R of the diatomic cation
(rotation neglected, J = 0). In the Born–Huang expansion over the two retained
electronic states, the total wave function reads

    Ψ(R, r, σ, t) = χ_D(R, t) φ_D(r, σ; R) + χ_Q(R, t) φ_Q(r, σ; R) ,

and the nuclear amplitudes obey (atomic units, ħ = 1)

    i ∂/∂t [χ_D]   [ T + V_D(R)      0        ] [χ_D]
           [χ_Q] = [     0       T + V_Q(R)   ] [χ_Q] ,   T = -(1/2μ) ∂²/∂R² .

The off-diagonal block vanishes identically. Without spin–orbit coupling the
Hamiltonian is spin-free, so it commutes with Ŝ² and cannot connect a doublet
(S = 1/2) with a quartet (S = 3/2). Non-adiabatic derivative couplings between
the two states also vanish, because the spin parts of the electronic
functions are orthogonal. Consequently:

* the electronic populations P_D = ⟨χ_D|χ_D⟩ and P_Q = ⟨χ_Q|χ_Q⟩ are exact
  constants of motion (in the absence of an absorbing boundary);
* the only non-trivial electronic observable is the coherence
  ρ_DQ(t) = ⟨χ_Q(t)|χ_D(t)⟩. Its modulus decays as the nuclear wave packets on
  the two surfaces separate (decoherence driven by nuclear motion). Its phase
  rotates at roughly the vertical energy gap.

Initial state (sudden / Franck–Condon approximation)
---------------------------------------------------
    χ_D(R, 0) = c_D χ₀(R),   χ_Q(R, 0) = c_Q χ₀(R),
    c_D = 1/√2,  c_Q = e^{iφ}/√2,

where χ₀ is the vibrational ground state of the Br₂⁺ reference potential (by
default the fourth column of the input file, i.e. the cation ground state). χ₀
is obtained by exact diagonalisation on the same grid.

Numerical method
----------------
* Fourier (plane-wave) DVR for R (Kosloff & Kosloff 1983; Colbert & Miller 1992).
* Chebyshev expansion of the propagator exp(-iHΔt) (Tal-Ezer & Kosloff 1984),
  which is exact to the expansion tolerance (1e-12) for a time-independent
  Hermitian H.
* Optional absorbing boundary at large R, applied between Chebyshev steps as a
  multiplicative mask exp(-W(R) Δt), i.e. a first-order Trotter splitting of
  a negative imaginary potential (Riss & Meyer 1996).
* Optional verification: an independent propagation by full diagonalisation
  of each channel Hamiltonian, ψ(t) = U exp(-iEt) U† ψ(0).

Input data
----------
A whitespace-separated text file (lines beginning with '#' are ignored):

    R    V_D3    V_Q1    [V_ref]

All energies must share ONE common zero of energy. The phase of ρ_DQ(t)
depends on the absolute gap V_D − V_Q, so independently shifted curves corrupt
it. Units are selected on the command line.

Usage
-----
    python br2p_d3_q1_dynamics.py PES.dat --r-unit angstrom --e-unit eV \
        --tmax-fs 200 --dt-fs 0.05 --out results/

Run ``python br2p_d3_q1_dynamics.py -h`` for all options.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys

import numpy as np
import scipy.interpolate

import wavepacket as wp
import wavepacket.unit as wpu

# ----------------------------------------------------------------------------------------
# Physical constants specific to the system
# ----------------------------------------------------------------------------------------
#: Atomic mass of ⁷⁹Br in unified atomic mass units (AME2020; Wang et al., Chin. Phys. C 45,
#: 030003 (2021)). Electron-mass corrections to the nuclear mass are neglected; for a cation
#: the difference between atomic and nuclear masses is far below any PES uncertainty.
MASS_BR79_U = 78.9183376

#: Reduced mass of the homonuclear ⁷⁹Br–⁷⁹Br pair, converted to atomic units (m_e = 1).
REDUCED_MASS_AU = 0.5 * MASS_BR79_U * wpu.amu

CHANNELS = ("D3", "Q1")

R_UNITS = {"bohr": 1.0, "angstrom": wpu.AA}
E_UNITS = {"hartree": 1.0, "eV": wpu.eV, "cm-1": wpu.cm_1}


# ----------------------------------------------------------------------------------------
# 1.  Potential energy curves
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class PotentialCurves:
    """Tabulated curves converted to atomic units, plus their interpolants."""

    r: np.ndarray  # (n_data,) bohr
    v: dict[str, np.ndarray]  # name -> (n_data,) hartree
    interpolants: dict[str, scipy.interpolate.PPoly | scipy.interpolate.PchipInterpolator]

    def evaluate(self, name: str, r_grid: np.ndarray) -> np.ndarray:
        r"""
        Evaluates curve ``name`` on arbitrary points, extrapolating safely.

        Inside the tabulated interval the spline is used. Outside it:

        * R < R_min: linear continuation with the end-point slope (a repulsive wall that keeps
          rising; the energy cut-off later bounds it).
        * R > R_max: constant continuation at the last tabulated value (asymptotic plateau).

        Extrapolation is a crutch: the grid should ideally lie inside the data interval.
        """
        spline = self.interpolants[name]
        r_lo, r_hi = self.r[0], self.r[-1]
        out = np.empty_like(r_grid, dtype=float)

        inside = (r_grid >= r_lo) & (r_grid <= r_hi)
        out[inside] = spline(r_grid[inside])

        left = r_grid < r_lo
        slope_lo = spline.derivative()(r_lo)
        out[left] = spline(r_lo) + slope_lo * (r_grid[left] - r_lo)

        right = r_grid > r_hi
        out[right] = spline(r_hi)
        return out


def load_potentials(
    path: pathlib.Path, r_unit: str, e_unit: str, interpolation: str
) -> PotentialCurves:
    """
    Reads the PES file and builds interpolants in atomic units.

    Columns: R, V_D3, V_Q1 and optionally V_ref (the curve whose vibrational ground state is
    the initial nuclear wave function).
    """
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] < 3:
        raise ValueError(f"{path}: need at least 3 columns (R, V_D3, V_Q1), got {data.shape[1]}")

    order = np.argsort(data[:, 0])
    data = data[order]
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path}: R values must be unique.")

    r = data[:, 0] * R_UNITS[r_unit]
    names = ["D3", "Q1"] + (["ref"] if data.shape[1] >= 4 else [])
    v = {name: data[:, i + 1] * E_UNITS[e_unit] for i, name in enumerate(names)}

    if interpolation == "cubic":
        # not-a-knot cubic spline: C2-continuous, but may overshoot near sparse points.
        interpolants = {n: scipy.interpolate.CubicSpline(r, y) for n, y in v.items()}
    elif interpolation == "pchip":
        # Shape-preserving monotone Hermite interpolation (Fritsch & Carlson 1980): no
        # spurious wiggles, but only C1-continuous, so the forces are less smooth.
        interpolants = {n: scipy.interpolate.PchipInterpolator(r, y) for n, y in v.items()}
    else:
        raise ValueError(f"Unknown interpolation '{interpolation}'")

    return PotentialCurves(r=r, v=v, interpolants=interpolants)


# ----------------------------------------------------------------------------------------
# 2.  Grid, operators and Hamiltonian
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass
class Model:
    """All discretised objects of the simulation."""

    dof: wp.grid.PlaneWaveDof
    grid: wp.grid.Grid  # (R) x (channel)
    grid_1d: wp.grid.Grid  # (R) only; used for the reference state and verification
    r: np.ndarray  # DVR points, bohr
    v_grid: dict[str, np.ndarray]  # clipped potentials on the DVR grid, hartree
    kinetic_cutoff: float
    hamiltonian: wp.operator.OperatorBase
    spectrum: tuple[float, float]


def build_model(curves: PotentialCurves, args: argparse.Namespace) -> Model:
    r"""
    Sets up the Fourier grid, the two-channel Hamiltonian and its spectral bounds.

    The Hamiltonian is assembled as

        H = T ⊗ 1_el + V_D(R) ⊗ |D3⟩⟨D3| + V_Q(R) ⊗ |Q1⟩⟨Q1| .

    In Wavepacket, ``Channel(grid, name)`` is the projector |name⟩⟨name| on the electronic
    index, and the product of a ``Potential1D`` with it is the tensor product above. No
    ``Coupling`` operator appears, which is the operator statement of the missing spin–orbit
    coupling.
    """
    r_lo = curves.r[0] if args.rmin is None else args.rmin * R_UNITS[args.r_unit]
    r_hi = curves.r[-1] if args.rmax is None else args.rmax * R_UNITS[args.r_unit]
    if r_lo < curves.r[0] or r_hi > curves.r[-1]:
        print(
            "WARNING: grid extends beyond the tabulated R range; extrapolated potential "
            "values are used there (see PotentialCurves.evaluate).",
            file=sys.stderr,
        )

    dof = wp.grid.PlaneWaveDof(r_lo, r_hi, args.npoints)
    grid = wp.grid.Grid([dof, wp.grid.ChannelDof(list(CHANNELS))])
    grid_1d = wp.grid.Grid(dof)
    r = dof.dvr_points

    # ---- energy cut-offs ---------------------------------------------------------------
    # Potentials are clipped at V_cut = (highest vertical energy in the Franck–Condon region)
    # + margin. Kinetic energies are clipped at (largest energy that can be released) + margin.
    # Both keep the Chebyshev spectral range small without affecting the dynamics, provided
    # the margin is a few eV.
    raw = {name: curves.evaluate(name, r) for name in curves.v}
    margin = args.cutoff_margin_ev * wpu.eV
    v_min = min(raw["D3"].min(), raw["Q1"].min())
    v_fc = max(raw["D3"].max(initial=-np.inf, where=_franck_condon_mask(r, curves)),
               raw["Q1"].max(initial=-np.inf, where=_franck_condon_mask(r, curves)))
    v_cut = v_fc + margin
    kinetic_cutoff = (v_fc - v_min) + margin

    v_grid = {name: np.minimum(vals, v_cut) for name, vals in raw.items()}

    # ---- sampling check: can the grid represent the fastest classically allowed momentum? ---
    # A packet released at V_FC can gain at most (V_FC - V_min) of kinetic energy; 1 eV is added
    # for the zero-point/initial momentum spread. The a-posteriori check is the momentum-edge
    # population printed at the end of the run.
    dx = (r_hi - r_lo) / args.npoints
    k_grid = np.pi / dx
    k_needed = np.sqrt(2.0 * REDUCED_MASS_AU * (v_fc - v_min + 1.0 * wpu.eV))
    print(f"Grid: R ∈ [{r_lo:.3f}, {r_hi:.3f}] bohr, N = {args.npoints}, dx = {dx:.4f} bohr")
    print(f"      k_max(grid) = {k_grid:.1f} a.u. ; classical k_max needed ≈ {k_needed:.1f} a.u.")
    if k_grid < 1.3 * k_needed:
        print("WARNING: grid may be too coarse for the momenta reached; increase --npoints.",
              file=sys.stderr)

    # ---- operators ---------------------------------------------------------------------------
    kinetic = wp.operator.CartesianKineticEnergy(
        grid, 0, mass=REDUCED_MASS_AU, cutoff=kinetic_cutoff
    )
    # Bind each array through a default argument, so that each lambda returns its own curve.
    pot_d = wp.operator.Potential1D(grid, 0, lambda _x, a=v_grid["D3"]: a)
    pot_q = wp.operator.Potential1D(grid, 0, lambda _x, a=v_grid["Q1"]: a)
    hamiltonian = (
        kinetic
        + pot_d * wp.operator.Channel(grid, "D3")
        + pot_q * wp.operator.Channel(grid, "Q1")
    )

    # ---- spectral bounds for Chebyshev --------------------------------------------------------
    # H is block diagonal and T ≥ 0, so  min(V) ≤ E ≤ max(V) + max(T).
    t_max = min(kinetic_cutoff, k_grid**2 / (2 * REDUCED_MASS_AU))
    e_lo = min(v_grid["D3"].min(), v_grid["Q1"].min())
    e_hi = max(v_grid["D3"].max(), v_grid["Q1"].max()) + t_max
    pad = 0.01 * (e_hi - e_lo)
    spectrum = (e_lo - pad, e_hi + pad)

    return Model(dof, grid, grid_1d, r, v_grid, kinetic_cutoff, hamiltonian, spectrum)


def _franck_condon_mask(r: np.ndarray, curves: PotentialCurves) -> np.ndarray:
    """
    Grid points within ±0.25 bohr of the reference minimum (or of the grid centre if there is
    no reference curve). For ⁷⁹Br₂⁺ the zero-point spread is σ_R ≈ 0.07 bohr, so this window is
    roughly ±3.5σ_R. It is used only to set the energy cut-offs, never in the dynamics.
    """
    if "ref" in curves.v:
        r0 = curves.r[np.argmin(curves.v["ref"])]
    else:
        r0 = 0.5 * (r[0] + r[-1])
    return np.abs(r - r0) < 0.25


# ----------------------------------------------------------------------------------------
# 3.  Initial state
# ----------------------------------------------------------------------------------------
def reference_ground_state(model: Model, args: argparse.Namespace) -> tuple[np.ndarray, float]:
    r"""
    Returns χ₀ (weighted-DVR coefficients on the 1-D grid) and its energy.

    * ``--initial ref``: lowest eigenvector of T + V_ref by dense diagonalisation
      (``wp.diagonalize`` wraps ``numpy.linalg.eigh``; O(N³), trivial for N ≲ 2000).
    * ``--initial gaussian``: harmonic-oscillator ground state centred at ``--r0`` with
      frequency ``--omega-cm``, ψ ∝ exp[-μω(R-R₀)²/2], i.e. Gaussian rms parameter 1/√(μω).
    """
    if args.initial == "ref":
        if "ref" not in model.v_grid:
            raise SystemExit("--initial ref requires a 4th column (reference PES) in the data.")
        kinetic = wp.operator.CartesianKineticEnergy(
            model.grid_1d, 0, mass=REDUCED_MASS_AU, cutoff=model.kinetic_cutoff
        )
        pot = wp.operator.Potential1D(model.grid_1d, 0, lambda _x: model.v_grid["ref"])
        energy, state = next(wp.diagonalize(kinetic + pot))
        chi0 = state.data
    else:
        if args.r0 is None or args.omega_cm is None:
            raise SystemExit("--initial gaussian requires --r0 and --omega-cm.")
        omega = args.omega_cm * wpu.cm_1
        width = 1.0 / np.sqrt(REDUCED_MASS_AU * omega)
        r0 = args.r0 * R_UNITS[args.r_unit]
        chi0 = wp.builder.product_wave_function(
            model.grid_1d, wp.special.Gaussian(r0, rms=width)
        ).data
        energy = np.nan

    # Fix the arbitrary global phase of the eigenvector so that χ₀ is real and positive at
    # its maximum; this only matters for reproducibility of the printed coefficients.
    k = np.argmax(np.abs(chi0))
    chi0 = chi0 * np.exp(-1j * np.angle(chi0[k]))
    chi0 = chi0 / np.linalg.norm(chi0)
    return chi0, energy


def superposition_state(model: Model, chi0: np.ndarray, phi: float) -> wp.grid.State:
    r"""
    Builds Ψ(0) = (|D3⟩ ⊗ χ₀ + e^{iφ} |Q1⟩ ⊗ χ₀) / √2 on the (R, channel) grid.

    Array layout: ``psi.data[i, c]`` is the weighted-DVR coefficient at R_i in channel c
    (c = 0 → D3, c = 1 → Q1). In weighted DVR, inner products are plain sums,
    ⟨a|b⟩ = Σ_i a_i* b_i, which is why ``np.vdot`` is used throughout.
    """
    data = np.zeros(model.grid.shape, dtype=complex)
    data[:, 0] = chi0 / np.sqrt(2.0)
    data[:, 1] = chi0 * np.exp(1j * phi) / np.sqrt(2.0)
    return wp.grid.State(model.grid, data)


# ----------------------------------------------------------------------------------------
# 4.  Observables
# ----------------------------------------------------------------------------------------
def observables(psi: wp.grid.State, r: np.ndarray) -> dict[str, complex | float]:
    r"""
    Electronic reduced density matrix, nuclear wave-packet overlaps and nuclear moments.

    Label the states 1 = D3 and 2 = Q1. The full density operator ρ̂ = |Ψ⟩⟨Ψ| has the
    electronic blocks ρ_12(R, R'; t) = χ_1(R, t) χ_2*(R', t). Tracing over the nuclear
    coordinate gives the electronic reduced density matrix:

        Tr_R[ρ_12(t)] = ∫ χ_1(R,t) χ_2*(R,t) dR = ⟨χ_2|χ_1⟩  →  Σ_i χ_2(R_i)* χ_1(R_i)
        Tr_R[ρ_cc(t)] = ⟨χ_c|χ_c⟩ = P_c                            (populations)

    In the weighted DVR the quadrature weights are already absorbed into the coefficients,
    so the integral is the plain sum ``np.vdot(chi_2, chi_1)``.

    Wave-packet overlaps (both normalised, so they lie in [0, 1] in modulus):

        S(t) = ⟨χ_2|χ_1⟩ / √(P_1 P_2)          nuclear wave-packet overlap (complex);
                                                |S| = γ, the degree of electronic coherence,
                                                because Tr_R[ρ_12] = √(P_1 P_2) S.
        O(t) = ∫ |χ_1| |χ_2| dR / √(P_1 P_2)   density (Bhattacharyya) overlap; phase-blind.

    By the triangle inequality |S| ≤ O. Thus O ≈ 1 with |S| ≪ 1 means the packets still
    coincide in space but carry different local phases or momenta (dephasing). O → 0 means
    they have separated in space. Further:  ⟨R⟩_c = Σ_i R_i |χ_c(R_i)|² / P_c.
    """
    chi_d, chi_q = psi.data[:, 0], psi.data[:, 1]
    p_d = np.vdot(chi_d, chi_d).real
    p_q = np.vdot(chi_q, chi_q).real
    rho_dq = np.vdot(chi_q, chi_d)  # Tr_R[ρ_12]
    norm = np.sqrt(p_d * p_q)
    dens_d, dens_q = np.abs(chi_d) ** 2, np.abs(chi_q) ** 2
    r_d = (r * dens_d).sum() / p_d
    r_q = (r * dens_q).sum() / p_q
    return {
        "P_D3": p_d,
        "P_Q1": p_q,
        "rho_DQ": rho_dq,
        "S": rho_dq / norm,
        "O": (np.abs(chi_d) * np.abs(chi_q)).sum() / norm,
        "gamma": abs(rho_dq) / norm,
        "R_D3": r_d,
        "R_Q1": r_q,
        "dR_D3": np.sqrt((r**2 * dens_d).sum() / p_d - r_d**2),
        "dR_Q1": np.sqrt((r**2 * dens_q).sum() / p_q - r_q**2),
    }


def momentum_edge_population(psi: wp.grid.State) -> float:
    """
    Fraction of the norm in the outer 10 % of the Fourier momentum grid (both ends). A
    converged Fourier grid keeps this negligible; a growing value signals aliasing.
    """
    density = wp.fbr_density(psi, dof=0)
    n = density.size
    k = max(1, n // 20)
    return float((density[:k].sum() + density[-k:].sum()) / density.sum())


def frozen_nuclei_overlap(chi0: np.ndarray, delta_v: np.ndarray, t: np.ndarray) -> np.ndarray:
    r"""
    Short-time ("frozen-nuclei", inhomogeneous-broadening) estimate of the nuclear overlap,

        S_frozen(t) = ⟨χ₀| exp[-i (V_D - V_Q) t] |χ₀⟩ = Σ_i |χ₀(R_i)|² exp[-i ΔV(R_i) t] ,

    obtained by neglecting [T, V_D - V_Q] (valid while the nuclei have not moved). For a linear
    gap ΔV ≈ ΔV₀ - ΔF (R - R₀) and a Gaussian χ₀ with position spread σ_R this gives
    |S| = exp(-ΔF² σ_R² t² / 2). Comparison with the exact result shows when nuclear motion,
    rather than the static spread of gaps, controls the decoherence.
    """
    weights = np.abs(chi0) ** 2
    return np.exp(-1j * np.outer(t, delta_v)) @ weights


# ----------------------------------------------------------------------------------------
# 5.  Independent verification by spectral decomposition
# ----------------------------------------------------------------------------------------
def exact_by_diagonalisation(
    model: Model, psi0: wp.grid.State, times: np.ndarray
) -> np.ndarray:
    r"""
    Propagates each (uncoupled) channel exactly:  χ_c(t) = U_c exp(-i E_c t) U_c† χ_c(0).

    Returns an array of shape (n_times, N, 2). This is the reference against which the
    Chebyshev result is checked (closed system only, i.e. no absorber).
    """
    kinetic = wp.operator.CartesianKineticEnergy(
        model.grid_1d, 0, mass=REDUCED_MASS_AU, cutoff=model.kinetic_cutoff
    )
    out = np.empty((len(times),) + model.grid.shape, dtype=complex)
    for c, name in enumerate(CHANNELS):
        pot = wp.operator.Potential1D(model.grid_1d, 0, lambda _x, a=model.v_grid[name]: a)
        pairs = list(wp.diagonalize(kinetic + pot))
        energies = np.array([e for e, _ in pairs])
        u = np.stack([s.data for _, s in pairs], axis=1)  # columns = eigenvectors
        coeff = u.conj().T @ psi0.data[:, c]  # projection onto eigenbasis
        # (n_t, n_eig) phases times coefficients, then back-transform: (N, n_eig) @ (n_eig, n_t)
        out[:, :, c] = (u @ (np.exp(-1j * np.outer(times, energies)) * coeff).T).T
    return out


# ----------------------------------------------------------------------------------------
# 6.  Driver
# ----------------------------------------------------------------------------------------
def absorber_filter(model: Model, args: argparse.Namespace, dt: float):
    r"""
    Mask exp(-W(R) Δt), with W(R) = η (R - R_a)² / L² for R > R_a = R_max - L.

    The mask is applied after each Chebyshev step (first-order Trotter splitting of
    H - iW). η (``--absorber-strength``, hartree) must be weak enough to avoid reflection from
    the onset of W, yet strong enough to absorb before the grid edge (Riss & Meyer 1996).
    """
    if args.absorber_width <= 0:
        return None
    width = args.absorber_width * R_UNITS[args.r_unit]
    r_a = model.r[-1] - width
    w = np.where(model.r > r_a, args.absorber_strength * ((model.r - r_a) / width) ** 2, 0.0)
    mask = wp.operator.Potential1D(model.grid, 0, lambda _x: np.exp(-w * dt))
    return lambda psi: mask.apply(psi, 0.0)


def run(args: argparse.Namespace) -> None:
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = load_potentials(pathlib.Path(args.pes), args.r_unit, args.e_unit, args.interp)
    model = build_model(curves, args)
    chi0, e0 = reference_ground_state(model, args)
    psi0 = superposition_state(model, chi0, args.phase)

    # ---- diagnostics of the initial state -------------------------------------------------
    obs0 = observables(psi0, model.r)
    gap = model.v_grid["D3"] - model.v_grid["Q1"]
    w0 = np.abs(chi0) ** 2
    gap_mean = (w0 * gap).sum()
    gap_std = np.sqrt((w0 * gap**2).sum() - gap_mean**2)
    print(f"Reduced mass μ = {REDUCED_MASS_AU:.2f} m_e  (⁷⁹Br₂)")
    print(f"⟨R⟩₀ = {obs0['R_D3'] / wpu.AA:.4f} Å, σ_R = {obs0['dR_D3'] / wpu.AA:.4f} Å"
          + ("" if np.isnan(e0) else f", E₀(ref) = {e0 / wpu.eV:.5f} eV"))
    print(f"Vertical gap ⟨V_D3 - V_Q1⟩ = {gap_mean / wpu.eV:.4f} eV "
          f"(electronic period 2π/ΔV = {2 * np.pi / abs(gap_mean) / wpu.fs:.3f} fs)")
    print(f"Spread of the gap over χ₀: σ_ΔV = {gap_std / wpu.eV:.4f} eV "
          f"→ frozen-nuclei decoherence time 1/σ_ΔV ≈ {1 / gap_std / wpu.fs:.2f} fs")
    print(f"Chebyshev spectral window: [{model.spectrum[0] / wpu.eV:.2f}, "
          f"{model.spectrum[1] / wpu.eV:.2f}] eV")

    # ---- propagation -------------------------------------------------------------------------
    dt = args.dt_fs * wpu.fs
    n_steps = int(round(args.tmax_fs / args.dt_fs))
    equation = wp.expression.SchroedingerEquation(model.hamiltonian)
    solver = wp.solver.ChebychevSolver(equation, dt, model.spectrum)
    print(f"Chebyshev: Δt = {args.dt_fs} fs, α = {solver.alpha:.1f}, order = {solver.order}, "
          f"{n_steps} steps")

    filt = absorber_filter(model, args, dt)
    times, records, snapshots, check_states = [], [], [], {}
    k_edge = 0.0
    snap_every = max(1, n_steps // args.n_snapshots)
    check_every = max(1, n_steps // 20)
    for step, (t, psi) in enumerate(solver.propagate(psi0, 0.0, n_steps, filter=filt)):
        times.append(t)
        records.append(observables(psi, model.r))
        if step % snap_every == 0:
            snapshots.append((t, psi.data.copy()))
            k_edge = max(k_edge, momentum_edge_population(psi))
        if args.verify and step % check_every == 0:
            check_states[t] = psi.data.copy()
        if step % max(1, n_steps // 10) == 0:
            o = records[-1]
            print(f"  t = {t / wpu.fs:8.2f} fs  P_D3 = {o['P_D3']:.6f}  P_Q1 = {o['P_Q1']:.6f}"
                  f"  |Tr_R ρ_12| = {abs(o['rho_DQ']):.6f}  |S| = {abs(o['S']):.4f}"
                  f"  O = {o['O']:.4f}")

    print(f"Convergence: max population in the outer 10% of the momentum grid = {k_edge:.1e} "
          "(should be ≲ 1e-6; otherwise increase --npoints)")
    if args.absorber_width <= 0:
        edge = max(np.abs(d[: args.npoints // 20]).max() + np.abs(d[-args.npoints // 20 :]).max()
                   for _, d in snapshots)
        print(f"            max |ψ| in the outer 5% of the R grid = {edge:.1e} "
              "(reflections from the grid edge if not small; enlarge grid or add absorber)")

    times = np.asarray(times)
    rho_dq = np.array([o["rho_DQ"] for o in records])
    # Demodulated coherence: remove the fast rotation at the mean vertical gap. The modulus is
    # unchanged; the residual phase is the slow, nuclear-motion-induced part.
    rho_dq_slow = rho_dq * np.exp(1j * gap_mean * times)
    s_frozen = 0.5 * np.exp(-1j * args.phase) * frozen_nuclei_overlap(chi0, gap, times)

    overlap_s = np.array([o["S"] for o in records])
    overlap_o = np.array([o["O"] for o in records])
    table = np.column_stack([
        times / wpu.fs,
        [o["P_D3"] for o in records],
        [o["P_Q1"] for o in records],
        rho_dq.real, rho_dq.imag, np.abs(rho_dq),
        rho_dq_slow.real, rho_dq_slow.imag,
        overlap_s.real, overlap_s.imag, np.abs(overlap_s),
        overlap_o,
        np.abs(s_frozen),
        np.array([o["R_D3"] for o in records]) / wpu.AA,
        np.array([o["R_Q1"] for o in records]) / wpu.AA,
        np.array([o["dR_D3"] for o in records]) / wpu.AA,
        np.array([o["dR_Q1"] for o in records]) / wpu.AA,
    ])
    header = (
        "Columns: 1=D3, 2=Q1.  TrR_rho12 = Tr_R[rho_12(t)] = <chi_2|chi_1>;  "
        "S = <chi_2|chi_1>/sqrt(P1 P2) (|S| = degree of coherence);  "
        "O = int|chi_1||chi_2|dR/sqrt(P1 P2);  demod = TrR_rho12 * exp(+i <dV> t);  "
        "frozen = |TrR_rho12| in the frozen-nuclei limit\n"
        "t_fs P_D3 P_Q1 Re_TrR_rho12 Im_TrR_rho12 abs_TrR_rho12 Re_TrR_rho12_demod "
        "Im_TrR_rho12_demod Re_S Im_S abs_S O abs_TrR_rho12_frozen "
        "R_D3_A R_Q1_A dR_D3_A dR_Q1_A"
    )
    np.savetxt(out_dir / "observables.dat", table, header=header, fmt="%.10e")
    np.savez_compressed(
        out_dir / "wavefunctions.npz",
        r_bohr=model.r,
        v_D3=model.v_grid["D3"], v_Q1=model.v_grid["Q1"],
        chi0=chi0,
        t_au=np.array([t for t, _ in snapshots]),
        psi=np.array([d for _, d in snapshots]),  # (n_snap, N, 2), weighted DVR
    )
    print(f"Wrote {out_dir / 'observables.dat'} and {out_dir / 'wavefunctions.npz'}")

    # ---- verification ---------------------------------------------------------------------
    if args.verify:
        if filt is not None:
            print("Verification skipped: it applies to the closed system (--absorber-width 0).")
        else:
            check_t = np.array(list(check_states))
            ref = exact_by_diagonalisation(model, psi0, check_t)
            err = max(np.linalg.norm(check_states[t] - ref[k]) for k, t in enumerate(check_t))
            drift = max(abs(o["P_D3"] - 0.5) + abs(o["P_Q1"] - 0.5) for o in records)
            print(f"Verification: max ‖ψ_Cheb - ψ_exact‖ = {err:.2e};  "
                  f"max population drift = {drift:.2e}")

    if not args.no_plot:
        plot(out_dir, model, chi0, times, records, rho_dq, rho_dq_slow, s_frozen, snapshots)


def plot(out_dir, model, chi0, times, records, rho_dq, rho_dq_slow, s_frozen, snapshots):
    """Static summary figure (PES + densities, populations, coherence, overlaps)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_fs = times / wpu.fs
    r_a = model.r / wpu.AA
    fig, ax = plt.subplots(3, 2, figsize=(11, 11), constrained_layout=True)

    a = ax[0, 0]
    for name, col in (("D3", "C0"), ("Q1", "C3")):
        a.plot(r_a, model.v_grid[name] / wpu.eV, col, label=f"V_{name}")
    scale = 0.3 * np.ptp(np.concatenate([model.v_grid["D3"], model.v_grid["Q1"]])) / wpu.eV
    base = model.v_grid["D3"].min() / wpu.eV
    a.fill_between(r_a, base, base + scale * np.abs(chi0) ** 2 / np.abs(chi0).max() ** 2,
                   color="0.6", alpha=0.5, label="|χ₀|² (scaled)")
    a.set(xlabel="R / Å", ylabel="E / eV", title="Potentials and initial density")
    a.legend()

    a = ax[0, 1]
    for k, (t, data) in enumerate(snapshots[:: max(1, len(snapshots) // 5)]):
        a.plot(r_a, np.abs(data[:, 0]) ** 2, "C0", alpha=0.3 + 0.7 * k / 5)
        a.plot(r_a, np.abs(data[:, 1]) ** 2, "C3--", alpha=0.3 + 0.7 * k / 5)
    a.set(xlabel="R / Å", ylabel="|χ_c|² (weighted DVR)",
          title="Densities (solid D3, dashed Q1; later = darker)")

    a = ax[1, 0]
    a.plot(t_fs, [o["P_D3"] for o in records], "C0", label="P_D3")
    a.plot(t_fs, [o["P_Q1"] for o in records], "C3--", label="P_Q1")
    a.set(xlabel="t / fs", ylabel="population", ylim=(0, 0.6),
          title="Populations (constant if no absorber)")
    a.legend()

    a = ax[1, 1]
    a.plot(t_fs, np.abs(rho_dq), "k", label="|Tr_R ρ_12| exact")
    a.plot(t_fs, rho_dq_slow.real, "C2", lw=0.8, label="Re Tr_R ρ_12 (demodulated)")
    a.plot(t_fs, np.abs(s_frozen), "C1:", label="|Tr_R ρ_12| frozen nuclei")
    a.set(xlabel="t / fs", ylabel="coherence", title="Electronic coherence Tr_R[ρ_12(t)]")
    a.legend()

    a = ax[2, 0]
    a.plot(t_fs, rho_dq.real, "C0", lw=0.6, label="Re Tr_R ρ_12")
    a.plot(t_fs, rho_dq.imag, "C3", lw=0.6, label="Im Tr_R ρ_12")
    a.plot(t_fs, np.abs(rho_dq), "k", label="|Tr_R ρ_12|")
    a.set(xlabel="t / fs", ylabel="coherence", title="Raw Tr_R[ρ_12(t)] (fast electronic beat)")
    a.legend()

    a = ax[2, 1]
    a.plot(t_fs, [abs(o["S"]) for o in records], "k", label="|S| = |⟨χ_2|χ_1⟩|/√(P₁P₂)")
    a.plot(t_fs, [o["O"] for o in records], "C4--", label="O = ∫|χ_1||χ_2|dR/√(P₁P₂)")
    a.set(xlabel="t / fs", ylabel="overlap", ylim=(0, 1.05),
          title="Wave-packet overlaps (|S| ≤ O)")
    a.legend()

    fig.savefig(out_dir / "summary.png", dpi=150)
    print(f"Wrote {out_dir / 'summary.png'}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("pes", help="PES file: columns R, V_D3, V_Q1 [, V_ref]")
    p.add_argument("--r-unit", choices=R_UNITS, default="angstrom")
    p.add_argument("--e-unit", choices=E_UNITS, default="eV")
    p.add_argument("--interp", choices=("cubic", "pchip"), default="cubic")
    p.add_argument("--rmin", type=float, help="grid start (default: first R in data)")
    p.add_argument("--rmax", type=float, help="grid end (default: last R in data)")
    p.add_argument("--npoints", type=int, default=512, help="number of Fourier grid points")
    p.add_argument("--cutoff-margin-ev", type=float, default=5.0,
                   help="energy margin above the Franck-Condon energies for V and T cut-offs")
    p.add_argument("--initial", choices=("ref", "gaussian"), default="ref",
                   help="'ref': ground state of 4th-column PES; 'gaussian': HO ground state")
    p.add_argument("--r0", type=float, help="Gaussian centre (r-unit), for --initial gaussian")
    p.add_argument("--omega-cm", type=float, help="HO frequency / cm⁻¹, for --initial gaussian")
    p.add_argument("--phase", type=float, default=0.0, help="relative phase φ of c_Q1 (rad)")
    p.add_argument("--tmax-fs", type=float, default=100.0)
    p.add_argument("--dt-fs", type=float, default=0.05,
                   help="output/Chebyshev step; must resolve 2π/ΔV if the raw phase matters")
    p.add_argument("--absorber-width", type=float, default=0.0,
                   help="width of absorbing region at large R (r-unit); 0 disables it")
    p.add_argument("--absorber-strength", type=float, default=0.01,
                   help="η in W = η (ΔR/L)² (hartree)")
    p.add_argument("--n-snapshots", type=int, default=50)
    p.add_argument("--verify", action="store_true",
                   help="compare with exact diagonalisation (closed system only)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
