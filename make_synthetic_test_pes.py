#!/usr/bin/env python3
"""
Writes a SYNTHETIC Morse-type PES file used only to test the pipeline of
``br2p_d3_q1_dynamics.py``.

THESE CURVES ARE NOT Br2+ DATA. The parameters are invented so that all code paths run: one
bound reference curve, one bound and one weakly bound upper curve with displaced minima.
Replace this file with the real ab initio D3 / Q1 / reference curves before drawing any
physical conclusion.

Output columns: R / Å, V_D3 / eV, V_Q1 / eV, V_ref / eV (common energy zero).
"""

import sys

import numpy as np


def morse(r, d_e, a, r_e, offset):
    """V(R) = D_e [1 - exp(-a (R - R_e))]^2 + offset."""
    return d_e * (1.0 - np.exp(-a * (r - r_e))) ** 2 + offset


def main(path: str = "synthetic_test_pes.dat") -> None:
    r = np.linspace(1.6, 6.0, 221)  # Å
    v_ref = morse(r, d_e=3.0, a=1.7, r_e=2.20, offset=0.0)
    v_d3 = morse(r, d_e=1.5, a=1.5, r_e=2.45, offset=3.2)
    v_q1 = morse(r, d_e=0.6, a=1.3, r_e=2.70, offset=2.6)
    header = (
        "SYNTHETIC TEST DATA - NOT PHYSICAL Br2+ CURVES\n"
        "R/Angstrom  V_D3/eV  V_Q1/eV  V_ref/eV  (common energy zero)"
    )
    np.savetxt(path, np.column_stack([r, v_d3, v_q1, v_ref]), header=header, fmt="%.8f")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
