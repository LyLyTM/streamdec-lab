import sys
import unittest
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
    syndrome,
    toric_code,
)


class TestCodes(unittest.TestCase):
    def test_logical_qubits(self):
        self.assertEqual(logical_qubits(*repetition_code(5)), 1)
        self.assertEqual(logical_qubits(*toric_code(3)), 2)
        n, Hz, Hx = bb72_code()
        self.assertEqual((n, len(Hz)), (144, 72))
        self.assertEqual(logical_qubits(n, Hz, Hx), 12)
        self.assertTrue(all(bin(r).count("1") == 6 for r in Hz))

    def test_stabilisers_in_kernel(self):
        for code in (toric_code(2), toric_code(3)):
            n, Hz, Hx = code
            for row in Hx:
                self.assertEqual(syndrome(Hz, row), 0)


class TestDecoders(unittest.TestCase):
    def test_iid_toric_minweight_equals_map_at_low_p(self):
        n, Hz, Hx = toric_code(3)
        for p in (Fraction(1, 100), Fraction(1, 20)):
            g = class_weights(n, Hz, Hx, iid_weights(n, p))
            self.assertEqual(failure_of_choice(g, map_choice(g)),
                             minweight_failure(g, n, Hz, Hx))
            self.assertGreater(minweight_failure(g, n, Hz, Hx, True),
                               minweight_failure(g, n, Hz, Hx))

    def test_correlation_knowledge_is_the_gain(self):
        # Repetition-7, adjacent hook pairs: MAP knowing q beats
        # uncorrelated min-weight by a large factor; assuming q = 0
        # (i.i.d. model) reproduces the min-weight failure exactly.
        n, Hz, Hx = repetition_code(7)
        pairs = [(0, 1), (2, 3), (4, 5)]
        p, q = Fraction(1, 100), Fraction(1, 20)
        g = class_weights(n, Hz, Hx, pair_correlated_weights(n, pairs, p, q))
        map_f = failure_of_choice(g, map_choice(g))
        mw_f = minweight_failure(g, n, Hz, Hx)
        self.assertLess(map_f, mw_f / 3)
        g_iid = class_weights(n, Hz, Hx,
                              pair_correlated_weights(n, pairs, p, Fraction(0)))
        self.assertEqual(failure_of_choice(g, map_choice(g_iid)), mw_f)

    def test_mismatch_and_ensemble_toric2(self):
        n, Hz, Hx = toric_code(2)
        pairs = corner_pairs(2)
        p, q = Fraction(1, 100), Fraction(1, 20)
        g = class_weights(n, Hz, Hx, pair_correlated_weights(n, pairs, p, q))
        map_f = failure_of_choice(g, map_choice(g))
        lex, _ = minweight_choices(n, Hz, Hx)
        choices = [lex]
        for qq in (q / 2, 2 * q):
            ga = class_weights(n, Hz, Hx,
                               pair_correlated_weights(n, pairs, p, qq))
            choices.append(map_choice(ga))
            # mismatched MAP is never worse than uncorrelated min-weight here
            self.assertLessEqual(failure_of_choice(g, map_choice(ga)),
                                 minweight_failure(g, n, Hz, Hx))
        ens_f = failure_of_choice(g, ensemble_choice(choices))
        self.assertGreaterEqual(ens_f, map_f)
        self.assertLessEqual(ens_f, minweight_failure(g, n, Hz, Hx))

    def test_weights_sum_to_probability(self):
        n, Hz, Hx = repetition_code(5)
        p, q = Fraction(1, 10), Fraction(1, 5)
        w = pair_correlated_weights(n, [(0, 1), (2, 3)], p, q)
        # total weight / (b^2 d)^2 / b for the single unpaired qubit = 1
        total = sum(w(e) for e in range(1 << n))
        self.assertEqual(Fraction(total, (10 ** 2 * 5) ** 2 * 10), 1)


class TestEventMoments(unittest.TestCase):
    def test_brute_force_small(self):
        # Brute force over fresh flips and both measurement-error rounds.
        n, Hz, _ = toric_code(2)
        m = len(Hz)
        p, q = Fraction(1, 10), Fraction(1, 5)
        ek = Fraction(0)
        ek2 = Fraction(0)
        for f in range(1 << n):
            pf = p ** bin(f).count("1") * (1 - p) ** (n - bin(f).count("1"))
            base = syndrome(Hz, f)
            for g1 in range(1 << m):
                p1 = q ** bin(g1).count("1") * (1 - q) ** (m - bin(g1).count("1"))
                for g2 in range(1 << m):
                    p2 = q ** bin(g2).count("1") * (1 - q) ** (m - bin(g2).count("1"))
                    k = bin(base ^ g1 ^ g2).count("1")
                    ek += pf * p1 * p2 * k
                    ek2 += pf * p1 * p2 * k * k
        self.assertEqual(event_moments(Hz, p, q), (ek, ek2))

    def test_sparse_advantage_grows_as_p_shrinks(self):
        _, Hz, _ = toric_code(7)
        m = len(Hz)
        ratios = []
        for p in (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
            ek, ek2 = event_moments(Hz, p, p)
            ratios.append(m * m / ek2)
        self.assertLess(ratios[0], ratios[1])
        self.assertLess(ratios[1], ratios[2])


class TestStreaming(unittest.TestCase):
    def test_exact_fraction_small_T(self):
        f = stream_failure(3, 2, 8, Fraction(1, 100), Fraction(1, 100))
        self.assertIsInstance(f, Fraction)
        self.assertAlmostEqual(float(f), 0.009370327700560854, places=12)
        f_float = stream_failure(3, 2, 8, 0.01, 0.01)
        self.assertAlmostEqual(f_float, float(f), places=12)

    def test_correction_every_round_beats_readout_only(self):
        p = q = Fraction(1, 100)
        readout = readout_only_failure(3, 6, 120, p, q)
        stream = stream_failure(3, 4, 120, 0.01, 0.01)
        self.assertGreater(float(readout), 0.42)
        self.assertLess(stream, float(readout) / 4)

    def test_greedy_memory_not_monotone(self):
        # W=2 greedy MAP correction is worse than W=1 at p = q = 1%,
        # while W=4 is better than both (120 rounds, d=3).
        f1 = stream_failure(3, 1, 120, 0.01, 0.01)
        f2 = stream_failure(3, 2, 120, 0.01, 0.01)
        f4 = stream_failure(3, 4, 120, 0.01, 0.01)
        self.assertGreater(f2, f1)
        self.assertLess(f4, f1)

    def test_minweight_policy_suffers_when_q_large(self):
        f_map = stream_failure(3, 3, 120, 0.01, 0.05)
        f_mw = stream_failure(3, 1, 120, 0.01, 0.05, policy="minweight")
        self.assertLess(f_map, f_mw / 2)

    def test_no_correction_equals_readout_w0(self):
        f_none = stream_failure(3, 0, 120, 0.01, 0.01, policy="none")
        f_read = readout_only_failure(3, 0, 120,
                                      Fraction(1, 100), Fraction(1, 100))
        self.assertAlmostEqual(f_none, float(f_read), places=9)


if __name__ == "__main__":
    unittest.main()
