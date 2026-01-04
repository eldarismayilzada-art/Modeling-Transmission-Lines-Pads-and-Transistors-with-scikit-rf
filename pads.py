"""
pads.py — Backend for PAD extraction + line isolation.

Usage:
  python pads.py <file_L> <file_2L> <year> <length> <output_dir>

Outputs (written into output_dir):
  left_pad_<year>_<length>.s2p
  right_pad_<year>_<length>.s2p
  <year>_<length>_isolated.s2p

Stdout:
  Prints the three output filenames (with .s2p) on separate lines (for GUI parsing).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

try:
    import skrf as rf
except Exception as e:
    raise RuntimeError("scikit-rf (skrf) is required. Install with: pip install scikit-rf") from e


def enforce_reciprocal_symmetric(network: "rf.Network") -> "rf.Network":
    """Force reciprocity (S12=S21) and symmetry (S11=S22) for a 2-port."""
    s = network.s.copy()
    nf = s.shape[0]
    for i in range(nf):
        s_i = s[i]
        s_i = (s_i + s_i.T) / 2  # reciprocity
        d = (s_i[0, 0] + s_i[1, 1]) / 2  # symmetry
        s_i[0, 0] = d
        s_i[1, 1] = d
        s[i] = s_i
    return rf.Network(f=network.f, s=s, z0=network.z0)


def _safe_sqrt(x: np.ndarray) -> np.ndarray:
    return np.sqrt(x.astype(complex))


def extract_pad_tee_impedances(net: "rf.Network"):
    """
    Extract Tee impedances Z1, Z2, Z3 per frequency from a 2-port pad network.
    Root selection: choose Z1 with Im(Z1) >= 0.
    """
    Z = net.z
    Z11 = Z[:, 0, 0]
    Z21 = Z[:, 1, 0]
    f = net.f

    denom = (2 * Z21 * Z11 + Z21**2)
    k = np.where(denom != 0, (Z21**2) / denom, 1.0 + 0j)

    a = 1.0
    b = -2 * (Z11 + Z21 * k)
    c = (Z11 * Z11 - Z21 * Z21)
    disc = b * b - 4 * a * c

    x1 = (-b + _safe_sqrt(disc)) / (2 * a)
    x2 = (-b - _safe_sqrt(disc)) / (2 * a)

    Z1 = np.where(np.imag(x1) >= 0, x1, x2)
    Z2 = Z11 + Z21 - Z1
    Z3 = k * Z1

    return f, Z1, Z2, Z3


def tee_network(freqs_hz, Z1, Z2, Z3, Z0=50) -> "rf.Network":
    """Create a 2-port tee network from per-frequency impedances."""
    f = rf.Frequency.from_f(freqs_hz, unit="Hz")
    n = len(freqs_hz)
    z = np.zeros((n, 2, 2), dtype=complex)
    z[:, 0, 0] = Z1 + Z2
    z[:, 0, 1] = Z2
    z[:, 1, 0] = Z2
    z[:, 1, 1] = Z2 + Z3
    return rf.Network(frequency=f, z=z, z0=Z0)


def _scalar_z0(z0, default: float = 50.0) -> float:
    """Return a scalar Z0 from scikit-rf's z0 container."""
    try:
        arr = np.asarray(z0)
        v = arr.reshape(-1)[0]
        return float(np.real(v))
    except Exception:
        return float(default)


@dataclass(frozen=True)
class Outputs:
    left_pad_name: str
    right_pad_name: str
    isolated_line_name: str


def run(file_L: str, file_2L: str, year: int, length: int, output_dir: str) -> Outputs:
    os.makedirs(output_dir, exist_ok=True)

    L = rf.Network(file_L)
    L2 = rf.Network(file_2L)

    # 1) Isolate pads from (L, 2L)
    pads = L ** L2.inv ** L
    pads = enforce_reciprocal_symmetric(pads)

    # 2) Extract tee impedances and rebuild left/right pads
    f, Z1, Z2, Z3 = extract_pad_tee_impedances(pads)
    z0 = _scalar_z0(L.z0)

    left_pad = tee_network(f, Z1=Z1, Z2=Z2, Z3=Z3, Z0=z0)
    right_pad = tee_network(f, Z1=Z3, Z2=Z2, Z3=Z1, Z0=z0)

    # 3) De-embed pads from file_L to produce an isolated line
    isolated = left_pad.inv ** L ** right_pad.inv

    # 4) Write outputs
    left_base = os.path.join(output_dir, f"left_pad_{year}_{length}")
    right_base = os.path.join(output_dir, f"right_pad_{year}_{length}")
    iso_base = os.path.join(output_dir, f"{year}_{length}_isolated")

    left_pad.write_touchstone(left_base)
    right_pad.write_touchstone(right_base)
    isolated.write_touchstone(iso_base)

    return Outputs(
        left_pad_name=os.path.basename(left_base) + ".s2p",
        right_pad_name=os.path.basename(right_base) + ".s2p",
        isolated_line_name=os.path.basename(iso_base) + ".s2p",
    )


def _usage() -> str:
    return (
        "Usage:\n"
        "  python pads.py <file_L> <file_2L> <year> <length> <output_dir>\n"
        "Example:\n"
        "  python pads.py 2015_300.S2P 2015_600.S2P 2015 300 out\n"
    )


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(_usage(), file=sys.stderr)
        sys.exit(2)

    file_L = sys.argv[1]
    file_2L = sys.argv[2]
    year = int(sys.argv[3])
    length = int(sys.argv[4])
    output_dir = sys.argv[5]

    outs = run(file_L, file_2L, year, length, output_dir)

    print(outs.left_pad_name)
    print(outs.right_pad_name)
    print(outs.isolated_line_name)
