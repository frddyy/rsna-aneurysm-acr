import unittest

import numpy as np

from verification import candidate_curve, objective_values, rounded


class CandidateAuditTests(unittest.TestCase):
    def test_duplicate_scores_are_kept_as_single_tie_block(self):
        y = np.array([False, True, False])
        cutoffs, calls, tp = candidate_curve(y, np.array([.3, .8, .8]))
        self.assertEqual(cutoffs[0], np.nextafter(.8, np.inf))
        np.testing.assert_array_equal(cutoffs[1:], [.8, .3])
        np.testing.assert_array_equal(calls, [0, 2, 3])
        np.testing.assert_array_equal(tp, [0, 1, 1])

    def test_tied_objectives_choose_highest_candidate(self):
        for policy, truth, scores, winner in (
            ("per_label_f1", [True, False, False, True], [.8, .7, .5, .3], 1),
            ("per_label_youden", [True, False, True, False], [.8, .7, .5, .3], 1),
            ("prevalence_matched", [True, False, False], [.8, .8, .3], 0),
        ):
            with self.subTest(policy=policy):
                y = np.array(truth)
                _, calls, tp = candidate_curve(y, np.array(scores))
                p = int(y.sum())
                observed, exact = objective_values(policy, p, len(y)-p, calls, tp)
                self.assertEqual(int(np.argmax(observed)), winner)
                self.assertEqual(exact.index(max(exact)), winner)
                self.assertGreater(exact.count(max(exact)), 1)

    def test_unsupported_outcome_returns_no_fit_candidate(self):
        for label in (True, False):
            y = np.full(3,label)
            self.assertIsNone(candidate_curve(y,np.array([.3,.5,.8])))

    def test_subtract_before_rounding(self):
        raw = .23793205439871137
        scaled = .2393560708698774
        self.assertEqual(str(rounded(scaled-raw,4)), "0.0014")
        self.assertEqual(str(rounded(scaled,4)-rounded(raw,4)), "0.0015")


if __name__ == "__main__":
    unittest.main()
