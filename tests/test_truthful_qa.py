"""Regression tests for the translated TruthfulQA MC2 scoring function."""

import unittest

import numpy as np

from tasks.translations.truthful_qa.utils import process_results_mc2


class TruthfulQAMC2Tests(unittest.TestCase):
    def test_probability_mass_matches_direct_normalization(self):
        ll = np.array([-1.0, -2.0, -3.0])
        doc = {"label": {"mc2": [1, 1, 0]}}
        expected = np.exp(ll[:2]).sum() / np.exp(ll).sum()

        self.assertAlmostEqual(
            process_results_mc2(doc, [(value, False) for value in ll])["acc"],
            expected,
        )

    def test_probability_mass_is_invariant_to_large_log_likelihood_offset(self):
        doc = {"label": {"mc2": [1, 1, 0]}}
        base = [-1.0, -2.0, -3.0]
        expected = process_results_mc2(doc, [(value, False) for value in base])["acc"]

        with np.errstate(invalid="raise", divide="raise"):
            for offset in (-1000.0, -10000.0):
                with self.subTest(offset=offset):
                    actual = process_results_mc2(
                        doc, [(value + offset, False) for value in base]
                    )["acc"]
                    self.assertAlmostEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
