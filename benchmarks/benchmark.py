"""Benchmark tables for streamdec-lab (stdlib only).

Run: python3 benchmarks/benchmark.py
Exact rational arithmetic except the 120-round streaming DP, which
propagates the exact distribution in float (cross-checked against
Fraction at small T in the tests).
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamdec.core import (
    bb72_code,
    class_weights,
    corner_pairs,
    ensemble_choice,
    event_moments,
    failure_of_choice,
    iid_weights,
    logical_qubits,
    map_choice,
    minweight_choices,
    minweight_failure,
    pair_correlated_weights,
    readout_only_failure,
    repetition_code,
    stream_failure,
    toric_code,
)


def pct(x):
    return f"{100 * float(x):.2f}%"


def table_iid():
    print("== 1. I.i.d. noise, toric L=3: MAP vs min-weight (exact) ==")
    n, Hz, Hx = toric_code(3)
    for p in (Fraction(1, 1000), Fraction(1, 100),
              Fraction(1, 20), Fraction(1, 10)):
        g = class_weights(n, Hz, Hx, iid_weights(n, p))
        print(f"p={float(p):.3f} MAP={float(failure_of_choice(g, map_choice(g))):.6f} "
              f"MWlex={float(minweight_failure(g, n, Hz, Hx)):.6f} "
              f"MWrandtie={float(minweight_failure(g, n, Hz, Hx, True)):.6f}")


def table_correlated():
    print("\n== 2. Hook-pair correlated noise: knowing q is the gain ==")
    cases = [
        ("rep7 adjacent pairs", repetition_code(7), [(0, 1), (2, 3), (4, 5)]),
        ("toric3 corner pairs", toric_code(3), corner_pairs(3)),
    ]
    for name, (n, Hz, Hx), pairs in cases:
        for p, q in ((Fraction(1, 1000), Fraction(1, 100)),
                     (Fraction(1, 100), Fraction(1, 100)),
                     (Fraction(1, 100), Fraction(1, 20))):
            g = class_weights(n, Hz, Hx,
                              pair_correlated_weights(n, pairs, p, q))
            map_f = failure_of_choice(g, map_choice(g))
            mw_f = minweight_failure(g, n, Hz, Hx)
            print(f"{name} p={float(p):.3f} q={float(q):.3f} "
                  f"MAP={float(map_f):.6f} MW={float(mw_f):.6f} "
                  f"reduction={pct((mw_f - map_f) / mw_f)}")


def table_mismatch_ensemble():
    print("\n== 3. Mismatched q and 3-decoder ensemble (toric3, p=1%, q=5%) ==")
    n, Hz, Hx = toric_code(3)
    pairs = corner_pairs(3)
    p, q = Fraction(1, 100), Fraction(1, 20)
    g = class_weights(n, Hz, Hx, pair_correlated_weights(n, pairs, p, q))
    print(f"MAP(true q)   {float(failure_of_choice(g, map_choice(g))):.6f}")
    lex, _ = minweight_choices(n, Hz, Hx)
    choices = [lex]
    for label, qq in (("q/2", q / 2), ("2q", 2 * q), ("0 (iid)", Fraction(0))):
        ga = class_weights(n, Hz, Hx,
                           pair_correlated_weights(n, pairs, p, qq))
        ch = map_choice(ga)
        if label != "0 (iid)":
            choices.append(ch)
        print(f"MAP(assume {label:8s}) {float(failure_of_choice(g, ch)):.6f}")
    print(f"MW uncorrelated {float(minweight_failure(g, n, Hz, Hx)):.6f}")
    print(f"ensemble MW+MAP(q/2)+MAP(2q) "
          f"{float(failure_of_choice(g, ensemble_choice(choices))):.6f}")


def table_sparse_cost():
    print("\n== 4. Sparse detector events per round (exact moments, q=p) ==")
    codes = [("toric3", toric_code(3)), ("toric7", toric_code(7)),
             ("toric11", toric_code(11)), ("BB[[72,12,6]]", bb72_code())]
    for name, (n, Hz, Hx) in codes:
        m = len(Hz)
        print(f"{name}: n={n} detectors={m} k={logical_qubits(n, Hz, Hx)}")
        for p in (Fraction(1, 1000), Fraction(1, 100),
                  Fraction(1, 20), Fraction(1, 10)):
            ek, ek2 = event_moments(Hz, p, p)
            print(f"  p={float(p):.3f} E[k]={float(ek):8.4f} "
                  f"E[k]/m={float(ek / m):.4f} dense/sparse linear="
                  f"{float(m / ek):7.2f}x quadratic={float(m * m / ek2):8.1f}x")


def table_streaming():
    print("\n== 5. Streaming window decoder, 120 rounds (float DP) ==")
    for d, ws in ((3, range(0, 6)), (5, range(0, 2))):
        for p, q in ((0.01, 0.01), (0.01, 0.05)):
            row = " ".join(f"W{W}={stream_failure(d, W, 120, p, q):.6f}"
                           for W in ws)
            print(f"d={d} p={p} q={q}: {row} "
                  f"minweightW1={stream_failure(d, 1, 120, p, q, 'minweight'):.6f}")
    print("\n== 6. Readout-only memory (no correction during 120 rounds) ==")
    for W in (0, 3, 6):
        f = readout_only_failure(3, W, 120, Fraction(1, 100), Fraction(1, 100))
        print(f"d=3 p=q=1% W={W}: failure={float(f):.6f} (exact Fraction)")
    print("\n== 7. Full history vs window, T=6 rounds, d=3, p=q=1% ==")
    full = stream_failure(3, 6, 6, 0.01, 0.01, policy="none")
    print(f"full-history optimal={full:.6f} " + " ".join(
        f"W{W}greedy={stream_failure(3, W, 6, 0.01, 0.01):.6f}"
        for W in (1, 2, 3)))


def table_abstract_arithmetic():
    print("\n== 8. Abstract arithmetic checks ==")
    print(f"120 rounds at 3.9-18.3 us/round = "
          f"{120 * 3.9 / 1000:.3f}-{120 * 18.3 / 1000:.3f} ms per shot")
    print(f"0.24 us/logical/round x 64 blocks = {0.24 * 64:.2f} us/round "
          f"(inside the 3.9-18.3 range); also dividing by 12 logical "
          f"qubits would give {0.24 / 12:.3f} us/logical/round")
    print(f"68% lower than MWPM = factor {1 / (1 - 0.68):.2f}x; "
          f"37% higher than Relay-BP at 83x throughput")


if __name__ == "__main__":
    table_iid()
    table_correlated()
    table_mismatch_ensemble()
    table_sparse_cost()
    table_streaming()
    table_abstract_arithmetic()
