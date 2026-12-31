import unittest

import numpy as np

from clustered import (MIN_FINITE, REPLICATES, discordance, interval_fields,
                       macro_distributions, pair_row, point_and_draws, threshold_status)
from metrics import draws_for, operating_point, score_metrics


class ClusterBootstrapTests(unittest.TestCase):
    def test_singletons_equal_historical_series_bootstrap(self):
        groups = np.array(["p1","p2","p3","p4"])
        truth = np.array([[True],[True],[False],[False]])
        decisions = np.array([[True],[False],[True],[False]])
        weights = draws_for(groups,np.random.default_rng(42),32)
        counts, values = point_and_draws(truth,decisions,weights)
        old_counts, old_values = operating_point(truth,decisions,weights)
        for metric in counts:
            self.assertEqual(counts[metric],old_counts[metric])
        for metric,distribution in old_values.items():
            np.testing.assert_allclose(distribution,values[metric][1:],equal_nan=True)

    def test_multiple_series_are_resampled_together(self):
        groups = np.array(["a","a","b"])
        weights = draws_for(groups,np.random.default_rng(42),64)
        np.testing.assert_array_equal(weights[:,0],weights[:,1])
        np.testing.assert_array_equal(weights[:,0]+weights[:,2],np.full(64,2))
        self.assertEqual(set(weights.sum(1)),{2.,3.,4.})
        self.assertTrue((weights[:,0]==2).any())
        np.testing.assert_array_equal(weights,draws_for(groups,np.random.default_rng(42),64))

    def test_denominator_changes_and_identical_pair_has_zero_difference(self):
        y = np.array([[True],[False],[False]])
        p = np.array([[True],[True],[False]])
        w = np.array([[2.,2.,0.],[0.,0.,2.]])
        _,values = point_and_draws(y,p,w)
        np.testing.assert_array_equal(values["fp_per_series"],[1/3,.5,0.])
        np.testing.assert_allclose(values["specificity"],[.5,0.,1.])
        self.assertTrue(np.isnan(values["sensitivity"][2]))
        _,repeat = point_and_draws(y,p,w)
        np.testing.assert_allclose(values["fp_per_series"]-repeat["fp_per_series"],0.)
        np.testing.assert_allclose(values["sensitivity"]-repeat["sensitivity"],[0.,0.,np.nan],equal_nan=True)

    def test_undefined_label_propagates_to_macro_but_not_brier(self):
        y = np.array([True,False,True])
        w = np.array([[1.,1.,1.],[0.,2.,0.]])
        v1,_ = score_metrics(y,np.array([.8,.3,.4]),w)
        v2,_ = score_metrics(np.array([False,True,False]),np.array([.1,.4,.2]),w)
        macro = macro_distributions({"a":v1,"b":v2},["a","b"])
        self.assertTrue(np.isnan(macro["roc_auc"][1]))
        self.assertTrue(np.isnan(macro["average_precision"][1]))
        self.assertTrue(np.isfinite(macro["brier"]).all())
        self.assertTrue(np.isfinite(macro["ece_15"]).all())

    def test_ci_validity_exact_cutoff_and_degenerate_status(self):
        values = np.r_[np.ones(MIN_FINITE),np.full(REPLICATES-MIN_FINITE,np.nan)]
        ok = interval_fields("x",values,"no class")
        self.assertEqual(ok["x_ci_status"],"reported")
        self.assertEqual(ok["x_replicates_invalid"],100)
        self.assertTrue(ok["x_ci_degenerate"])
        values[0] = np.nan
        withheld = interval_fields("x",values,"no class")
        self.assertEqual(withheld["x_ci_status"],"withheld_lt_95pct")
        self.assertIsNone(withheld["x_ci_lower"])
        self.assertEqual(withheld["x_replicates_finite"],1899)

    def test_unmatched_observed_pair_has_no_matched_fp_effect(self):
        y = np.array([[False],[True]])
        ca_pred,re_pred = np.array([[True],[True]]),np.array([[False],[False]])
        groups = np.array(["p","q"])
        ca_dist = dict(sensitivity=np.full(REPLICATES+1,.90),fp_per_series=np.full(REPLICATES+1,.5))
        re_dist = dict(sensitivity=np.full(REPLICATES+1,.80),fp_per_series=np.zeros(REPLICATES+1))
        def entry(pred,values):
            return pred,values,{key: arr[0] for key,arr in values.items()} | {"floors":"0.01|0.10"}
        actual = pair_row(dict(endpoint="aneurysm_present",modality="overall",minimum_support_met=True),
                          "volumetric_transformer","acr","global_threshold",entry(ca_pred,ca_dist),
                          entry(re_pred,re_dist),y,groups,{},False,.80,.02)
        self.assertEqual(actual["status"],"unmatched")
        self.assertIsNone(actual["matched_fp_per_series_delta"])
        self.assertEqual(actual["matched_fp_per_series_delta_replicates_total"],0)
        self.assertEqual(actual["matched_fp_per_series_delta_ci_status"],"NA")
        self.assertEqual(threshold_status(.80,.80,False),"insufficient_support")

    def test_observed_match_retains_off_target_bootstrap_draws(self):
        y = np.array([[False],[True]])
        prediction = np.array([[True],[True]])
        groups = np.array(["p","q"])
        ca_sens = np.r_[.80,np.zeros(REPLICATES)]
        re_sens = np.r_[.81,np.ones(REPLICATES)]
        ca_fp = np.r_[.5,np.linspace(.1,.9,REPLICATES)]
        re_fp = np.zeros(REPLICATES+1)
        def entry(sensitivity, fp):
            return prediction,dict(sensitivity=sensitivity,fp_per_series=fp),{
                "fp_per_series":fp[0],"sensitivity":sensitivity[0],"floors":"0.01|0.10"}
        actual = pair_row(dict(endpoint="aneurysm_present",modality="overall",minimum_support_met=True),
                          "volumetric_transformer","acr","global_threshold",entry(ca_sens,ca_fp),
                          entry(re_sens,re_fp),y,groups,{},False,.80,.02)
        self.assertEqual(actual["status"],"matched")
        self.assertEqual(actual["matched_fp_per_series_delta_replicates_finite"],REPLICATES)
        self.assertAlmostEqual(actual["matched_fp_per_series_delta_ci_lower"],.12)

    def test_discordant_groups_are_counted_by_direction(self):
        y = np.array([[False],[False],[False],[True]])
        a,b = np.array([[True],[False],[True],[True]]),np.array([[False],[True],[False],[False]])
        result = discordance(y,a,b,np.array(["a","a","b","c"]))
        self.assertEqual(result["negative_series_candidate_only"],2)
        self.assertEqual(result["negative_series_reference_only"],1)
        self.assertEqual(result["discordant_patient_groups_either"],2)
        self.assertEqual(result["discordant_patient_groups_both_directions"],1)


if __name__ == "__main__":
    unittest.main()
