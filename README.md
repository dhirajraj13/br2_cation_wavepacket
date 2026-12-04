# ⁷⁹Br₂⁺ D₃ / Q₁ coherent superposition: exact 1-D wave-packet dynamics

A driver script built on the [Wavepacket](https://github.com/ulflor/wavepacket) library (U. Lorenz, MIT licence), which is installed as a dependency. It propagates the nuclear wave packets of
a 50:50 superposition of the D₃ (doublet) and Q₁ (quartet) states of ⁷⁹Br₂⁺, with no spin–orbit coupling.
It reports two families of quantities:

* the electronic coherence Tr_R[ρ₁₂(t)] = ⟨χ_Q1(t)|χ_D3(t)⟩;
* the wave-packet overlaps S(t) (complex, normalised) and O(t) (density overlap).

## Files

| File | Purpose |
|---|---|
| `br2p_d3_q1_dynamics.py` | Main script: PES loading, two-channel Hamiltonian, Chebyshev propagation, observables, plots, verification |
| `make_synthetic_test_pes.py` | Writes **synthetic Morse curves for testing only (not Br₂⁺ data)** |

## Input format

Plain text, `#` for comments, one row per R value, all energies on **one common zero**:

```
# R      V_D3      V_Q1      V_ref (optional: Br2+ ground state, defines chi_0)
  1.60   ...       ...       ...
```

Units are chosen with `--r-unit {angstrom,bohr}` and `--e-unit {eV,hartree,cm-1}`.

## Quick start

```bash
pip install -r requirements.txt        # installs Wavepacket from GitHub (pinned commit)
python make_synthetic_test_pes.py test.dat
python br2p_d3_q1_dynamics.py test.dat --tmax-fs 150 --dt-fs 0.05 --verify --out test_results
```

Outputs:

* `observables.dat` contains, per time step:
  * the populations;
  * Re, Im and |·| of Tr_R[ρ₁₂], and the same quantity demodulated by the mean vertical gap;
  * S and its modulus |S|, and O;
  * the frozen-nuclei estimate;
  * ⟨R⟩ and ΔR on each surface.
* `wavefunctions.npz` holds the grid, the potentials, χ₀ and snapshots of ψ(R, channel, t).
* `summary.png` is a summary figure.

## Checks to perform with the real data

1. `--verify` (closed system): the deviation from exact diagonalisation and the population drift should both be
   ~1e-10 or smaller.
2. The momentum-edge population printed at the end should be ≲ 1e-6. If not, increase `--npoints`.
3. The |ψ| in the outer 5% of the R grid should be small. If not, enlarge `--rmax` or add an absorber
   (`--absorber-width`, `--absorber-strength`).
4. Repeat with `--interp pchip`. If the results change, the spline interpolation of the ab initio points is the
   limiting error.
