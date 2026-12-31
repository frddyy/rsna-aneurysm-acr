"""Replay frozen secondary candidates and verify score rounding."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from math import exp

import numpy as np

from inputs import MODELS, require
from metrics import sigmoid

POLICIES = ("per_label_f1", "per_label_youden", "prevalence_matched")

def rounded(value, precision):
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)


def candidate_curve(truth, scores):
    """One candidate per distinct score plus an explicit zero-call endpoint."""
    require(truth.shape == scores.shape and truth.ndim == 1 and np.isfinite(scores).all(),
            "Expected finite aligned one-dimensional binary scores")
    positives = int(truth.sum())
    if not 0 < positives < len(truth):
        return None
    order = np.argsort(-scores, kind="stable")
    descending = scores[order]
    ends = np.flatnonzero(np.r_[descending[1:] != descending[:-1], True])
    thresholds = np.r_[np.nextafter(descending[0], np.inf), descending[ends]]
    predicted = np.r_[0, ends+1]
    tp = np.r_[0, np.cumsum(truth[order])[ends]]
    return thresholds, predicted, tp


def objective_values(policy, positives, negatives, predicted, tp):
    """Notebook float objectives and independent exact count-based objectives."""
    fp = predicted - tp
    if policy == "per_label_f1":
        nums, dens = 2*tp, predicted+positives
        return nums/dens, [Fraction(int(a),int(b)) for a,b in zip(nums,dens,strict=True)]
    if policy == "per_label_youden":
        # The denominator P*N is common. Integer numerators give exact ties.
        return tp/positives-fp/negatives, (tp*negatives-fp*positives).tolist()
    require(policy == "prevalence_matched", "Unknown archived threshold policy")
    distance = -np.abs(predicted-positives)
    return distance, distance.tolist()


def audit_candidates(protocol, calibration, test, archive):
    truth, logits, _, _, _ = calibration
    labels = protocol["labels"]
    test_logits = test[1]
    expected = {(r["model"],r["method"],r["label"]):r for r in archive if r["method"] in POLICIES}
    require(len(expected) == sum(r["method"] in POLICIES for r in archive) == 84,
            "Incomplete or duplicate label-specific archive thresholds")
    results = []
    for idx,model in enumerate(MODELS):
        score_matrix = sigmoid(logits[:,idx])
        test_scores = sigmoid(test_logits[:,idx])
        for j,label in enumerate(labels):
            actual_y, scores = truth[:,j], score_matrix[:,j]
            curve = candidate_curve(actual_y,scores)
            require(curve is not None, "Archived label has all-one-class calibration")
            cutoffs, predicted, tp = curve
            p = int(actual_y.sum())
            n = len(actual_y)-p
            for policy in POLICIES:
                obj, exact = objective_values(policy,p,n,predicted,tp)
                winner = int(np.argmax(obj))  # Candidates run highest to lowest.
                best_exact = max(exact)
                exact_winners = [i for i,value in enumerate(exact) if value == best_exact]
                r = expected[model,policy,label]
                archived = float(r["threshold"])
                replayed = cutoffs[winner]
                distance = np.abs(cutoffs-archived)
                nearest = np.flatnonzero(distance==distance.min())
                ulp_distance = abs(int(np.float64(archived).view(np.uint64))-int(np.float64(replayed).view(np.uint64)))
                target_scores = test_scores[:,j]
                changed = int(np.count_nonzero((scores>=archived) != (scores>=replayed)))
                test_changed = int(np.count_nonzero((target_scores>=archived) != (target_scores>=replayed)))
                expected_support = int(r["calibration_positive"])
                nearest_is_winner = nearest.tolist() == [winner]
                scalar_winning_rank = None
                scalar_threshold = None
                sentinel_collision_resolved = False
                if nearest.tolist() == [0] and winner == 1 and ulp_distance == 1:
                    # Diagnostic only: algebraically equivalent scalar sigmoid may round differently.
                    scalar = np.array([1.0/(1.0+exp(-float(z))) for z in logits[:,idx,j]])
                    alt_cutoffs, alt_predicted, alt_tp = candidate_curve(actual_y, scalar)
                    alt_obj, _ = objective_values(policy,p,n,alt_predicted,alt_tp)
                    scalar_winning_rank = int(np.argmax(alt_obj))
                    scalar_threshold = alt_cutoffs[scalar_winning_rank]
                    sentinel_collision_resolved = (scalar_winning_rank == winner
                                                   and scalar_threshold == archived
                                                   and alt_predicted[winner] == predicted[winner]
                                                   and alt_tp[winner] == tp[winner])
                rank_consistent = exact_winners[0] == winner and (nearest_is_winner or sentinel_collision_resolved)
                if expected_support != p or not rank_consistent or test_changed or ulp_distance > 1:
                    status = "MISMATCH"
                elif sentinel_collision_resolved:
                    status = "MATCH_RANK_1_ULP_SENTINEL"
                elif ulp_distance == 1:
                    status = "MATCH_RANK_1_ULP"
                else:
                    status = "MATCH"
                results.append(dict(model=model, policy=policy, label=label, calibration_series=len(scores),
                                    calibration_positives=p, calibration_negatives=n, unique_scores=len(cutoffs)-1,
                                    candidates_including_zero_calls=len(cutoffs), winning_candidate_index=winner,
                                    threshold_archive=r["threshold"], threshold_replayed=replayed,
                                    archive_exact_float_status="MATCH" if ulp_distance==0 else "MISMATCH",
                                    threshold_ulp_distance=ulp_distance,
                                    archive_nearest_candidate_index="|".join(map(str,nearest)),
                                    archived_nearest_candidate_matches_winner=nearest_is_winner,
                                    scalar_sigmoid_diagnostic_winning_index=scalar_winning_rank,
                                    scalar_sigmoid_diagnostic_threshold=scalar_threshold,
                                    threshold_exact_highest=cutoffs[exact_winners[0]],
                                    notebook_float_tied_optima=int(np.count_nonzero(obj==obj[winner])),
                                    exact_tied_optima=len(exact_winners), notebook_matches_exact_highest=winner==exact_winners[0],
                                    notebook_winner_is_exact_optimum=winner in exact_winners,
                                    zero_call_winner=winner==0, all_positive_winner=winner==len(cutoffs)-1,
                                    calibration_decisions_differ_from_archive=changed, heldout_decisions_differ_from_archive=test_changed,
                                    predicted_calibration_positive=predicted[winner],
                                    calibration_tp=tp[winner], calibration_fp=predicted[winner]-tp[winner],
                                    calibration_fn=p-tp[winner], calibration_tn=n-(predicted[winner]-tp[winner]),
                                    selected_objective=obj[winner] if policy!="prevalence_matched" else -obj[winner],
                                    objective_direction="minimize" if policy=="prevalence_matched" else "maximize",
                                    status=status))
    return results

def paired_brier(truth, logits, temperature):
    """Return raw, scaled and unrounded paired per-label Brier estimates."""
    raw = (sigmoid(logits) - truth) ** 2
    scaled = (sigmoid(logits / temperature) - truth) ** 2
    return raw.mean(0), scaled.mean(0), (scaled - raw).mean(0)


def cohort_metadata(train, members, labels):
    """Report series-level demographics and support without identifier values."""
    rows = [train[uid] for uid in sorted(members)]
    age = np.array([int(row["PatientAge"]) for row in rows if row["PatientAge"]])
    q1, median, q3 = np.quantile(age, [.25, .5, .75])
    return dict(series=len(rows), age_mean=float(age.mean()), age_sample_sd=float(age.std(ddof=1)),
                age_median=float(median), age_q1=float(q1), age_q3=float(q3),
                age_min=int(age.min()), age_max=int(age.max()), age_missing=len(rows)-len(age),
                sex_missing=sum(not row["PatientSex"] for row in rows),
                sex=dict(Counter(row["PatientSex"] for row in rows)),
                modality=dict(Counter(row["Modality"] for row in rows)),
                positives={label:sum(int(row[label]) for row in rows) for label in labels})
