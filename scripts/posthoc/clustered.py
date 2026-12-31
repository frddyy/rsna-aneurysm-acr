"""Operating-point and score analysis with paired patient-cluster resampling."""
import numpy as np

from inputs import MODELS, read_csv, require
from metrics import draws_for, interval, matched, mcnemar, ratio, score_metrics, sigmoid, wilson

REPLICATES = 2000
SEED = 42
MIN_FINITE = 1900
PRESENCE = "aneurysm_present"
ANATOMY = "anatomical_micro"
GLOBAL = "global_threshold"
ACR = "acr"
SCORE_METRICS = ("roc_auc", "average_precision", "brier", "ece_15")
OPS_CSV = "p0_clustered_operating_points.csv"
PAIR_CSV = "p0_clustered_paired_comparisons.csv"
SCORE_CSV = "p0_clustered_score_diagnostics.csv"
SUPPORT_CSV = "p0_clustered_cohort_support.csv"
HISTORY = "V15 held-out full cohort"


def interval_fields(name, values, undefined_reason, *, not_applicable=None):
    n = int(np.isfinite(values).sum())
    require(not_applicable or len(values) == REPLICATES, "Unexpected bootstrap replicate count")
    eligible = not not_applicable and n >= MIN_FINITE
    lo, hi, _ = interval(values) if eligible else (None,None,0)
    return {
        name + "_ci_lower": lo,
        name + "_ci_upper": hi,
        name + "_replicates_total": 0 if not_applicable else REPLICATES,
        name + "_replicates_finite": n,
        name + "_replicates_invalid": 0 if not_applicable else REPLICATES-n,
        name + "_ci_status": "NA" if not_applicable else "reported" if eligible else "withheld_lt_95pct",
        name + "_invalid_reason": not_applicable or (undefined_reason if n < REPLICATES else ""),
        name + "_ci_degenerate": bool(lo == hi) if eligible else None,
    }


def point_and_draws(truth, prediction, weights):
    tp = (truth & prediction).sum(1)
    fp = (~truth & prediction).sum(1)
    pos = truth.sum(1)
    neg = truth.shape[1]-pos
    terms = np.column_stack((tp,fp,pos,neg))
    terms = np.vstack((terms.sum(0), weights @ terms))
    tp_all,fp_all,pos_all,neg_all = terms.T
    sizes = np.r_[len(truth),weights.sum(1)]
    distributions = dict(sensitivity=ratio(tp_all,pos_all), fp_per_series=fp_all/sizes,
                         specificity=ratio(neg_all-fp_all,neg_all), f1=ratio(2*tp_all,pos_all+tp_all+fp_all))
    counts = dict(tp=int(tp_all[0]),fp=int(fp_all[0]),fn=int(pos_all[0]-tp_all[0]),
                  tn=int(neg_all[0]-fp_all[0]))
    return counts, distributions


def threshold_status(a, b, support, target=.8, tolerance=.02):
    if not support:
        return "insufficient_support"
    return "matched" if matched(a,b,target,tolerance) else "unmatched"


def historical_ci(row, name, destination=None, count_suffix="_ci_valid_replicates"):
    destination = destination or name
    return {destination+"_historical_ci_lower": row.get(name+"_ci_lower",""),
            destination+"_historical_ci_upper": row.get(name+"_ci_upper",""),
            destination+"_historical_replicates_finite": row.get(name+count_suffix,"")}


def paper_ci(name, lower, upper, count=None, method=None):
    return {name+"_historical_ci_lower": lower,name+"_historical_ci_upper": upper,
            name+"_historical_replicates_finite": count,name+"_historical_method": method}


def reference_tables(reference_dir):
    def keyed(path, fields):
        return {tuple(row[k] for k in fields):row for row in read_csv(reference_dir/path)}
    point = ("model","endpoint","floor","modality","anatomical_label","method")
    pair = ("model","endpoint","floor","modality","anatomical_label","candidate","reference")
    secondary = ("model","endpoint","method")
    score = ("model","partition","scaling","modality","label")
    return (
        {**keyed("frozen/overall_operating_points.csv",point),
         **keyed("frozen/stratified_operating_points.csv",point)},
        keyed("frozen/paired_comparisons.csv",pair),
        keyed("secondary/secondary_comparisons.csv",secondary),
        keyed("secondary/score_diagnostics.csv",score),
    )


def prepare_decisions(protocol, logits, secondary_thresholds):
    labels = protocol["labels"]
    frozen, columns = {}, {}
    for point in protocol["operating_points"]:
        model, endpoint, floor = (point[k] for k in ("model","scope","floor"))
        cols = [labels.index(label) for label in point["labels"]]
        columns[endpoint] = cols
        idx = MODELS.index(model)
        for method, rule in point["methods"].items():
            cutoff = rule.get("thresholds",rule.get("threshold"))
            pred = sigmoid(logits[:,idx,cols]/rule["temperature"]) >= cutoff
            key = model,endpoint,method
            rule_info = dict(floor=floor, cutoff=cutoff, temperature=rule["temperature"], alpha=rule.get("alpha"))
            if key not in frozen:
                frozen[key] = dict(pred=pred, rules=[rule_info])
            else:
                require(np.array_equal(frozen[key]["pred"],pred),
                        "Frozen floor decisions differ and require separate output")
                frozen[key]["rules"].append(rule_info)
    alternate = {}
    for row in secondary_thresholds:
        key = row["model"],row["method"]
        entries = alternate.setdefault(key,{})
        require(row["label"] not in entries, "Duplicate secondary threshold")
        entries[row["label"]] = float(row["threshold"])
    for (model,method),entries in alternate.items():
        require(set(entries) == set(labels), "Incomplete secondary thresholds")
        idx = MODELS.index(model)
        for endpoint,cols in columns.items():
            cutoff = [entries[labels[i]] for i in cols]
            frozen[model,endpoint,method] = dict(pred=sigmoid(logits[:,idx,cols])>=cutoff,
                                               rules=[dict(floor=None,cutoff=cutoff,temperature=1.,alpha=None)])
    return frozen, columns


def tier(model, endpoint, scaled=False, exploratory=False):
    if scaled or exploratory:
        return "exploratory"
    return "primary" if model == MODELS[0] and endpoint == PRESENCE else "secondary"


def support_row(cohort, modality, y, groups, endpoint, label="", min_pos=5, min_neg=5):
    positives = int(y.sum())
    negatives = int(y.size-positives)
    by_positive = np.any(y,axis=1)
    by_negative = np.any(~y,axis=1)
    return dict(cohort=cohort,modality=modality,endpoint=endpoint,label=label,series=len(y),
                patient_groups=len(np.unique(groups)),positive_decisions=positives,negative_decisions=negatives,
                groups_with_positive_decisions=len(np.unique(groups[by_positive])),
                groups_with_negative_decisions=len(np.unique(groups[by_negative])),
                minimum_support_met=positives>=min_pos and negatives>=min_neg,
                positive_fraction=positives/y.size if y.size else None, historical_cohort=HISTORY)


def discordance(y, a, b, groups):
    require(y.shape[1] == 1, "Discordance counts require a single binary endpoint")
    actual, a, b = y[:,0],a[:,0],b[:,0]
    left = ~actual & a & ~b
    right = ~actual & b & ~a
    left_groups, right_groups = set(groups[left]),set(groups[right])
    return dict(negative_series_candidate_only=int(left.sum()),negative_series_reference_only=int(right.sum()),
                discordant_patient_groups_candidate_only=len(left_groups),
                discordant_patient_groups_reference_only=len(right_groups),
                discordant_patient_groups_either=len(left_groups|right_groups),
                discordant_patient_groups_both_directions=len(left_groups&right_groups))


def op_row(meta, model, method, rules, counts, boot, archive):
    endpoint,label,modality = (meta[k] for k in ("endpoint","label","modality"))
    scaled = method.startswith("temperature_")
    alternate = rules[0]["floor"] is None
    result = dict(**meta, model=model, method=method, condition="temperature_scaled" if scaled else "raw",
                  tier=tier(model,endpoint,scaled,alternate or bool(label) or modality!="overall"),
                  floors="|".join(f"{rule['floor']:.2f}" for rule in rules if rule["floor"] is not None),
                  **counts)
    reasons = dict(sensitivity="no positive decisions", specificity="no negative decisions",
                   fp_per_series="no sampled series", f1="no positive decisions and no predicted positives")
    for name,values in boot.items():
        result[name] = values[0]
        result.update(interval_fields(name,values[1:],reasons[name]))
        result.update(historical_ci(archive,name))
    if endpoint == PRESENCE and modality == "overall" and not alternate and archive:
        tn,fp = int(archive["tn"]),int(archive["fp"])
        result.update(paper_ci("specificity",*wilson(tn,tn+fp),method="V15 nominal Wilson"))
    return result


def pair_row(meta, model, ca, re, candidate, reference, y, groups, archive, alt, target, tolerance):
    ca_pred,ca_boot,ca_row = candidate
    re_pred,re_boot,re_row = reference
    endpoint,modality = meta["endpoint"],meta["modality"]
    status = threshold_status(ca_boot["sensitivity"][0],re_boot["sensitivity"][0],
                              meta["minimum_support_met"],target,tolerance)
    scaled = ca.startswith("temperature_") or re.startswith("temperature_")
    result = dict(**meta, model=model,candidate=ca,reference=re,
                  tier=tier(model,endpoint,scaled,alt or modality!="overall"), status=status,
                  floors=ca_row["floors"] if not alt else "",
                  reference_floors="0.01" if alt else re_row["floors"],
                  target_sensitivity=target,absolute_sensitivity_tolerance=tolerance,
                  candidate_sensitivity=ca_row["sensitivity"],reference_sensitivity=re_row["sensitivity"],
                  candidate_fp_per_series=ca_row["fp_per_series"],reference_fp_per_series=re_row["fp_per_series"],
                  historical_status=archive.get("status",""))
    sensitivity = ca_boot["sensitivity"]-re_boot["sensitivity"]
    result.update(sensitivity_delta=sensitivity[0],
                  **interval_fields("sensitivity_delta",sensitivity[1:],"no positive decisions"),
                  **historical_ci(archive,"sensitivity_delta",
                                  count_suffix="_valid_replicates" if alt else "_ci_valid_replicates"))
    fp = ca_boot["fp_per_series"]-re_boot["fp_per_series"]
    result.update(matched_fp_per_series_delta=fp[0] if status=="matched" else None,
                  **interval_fields("matched_fp_per_series_delta",fp[1:] if status=="matched" else [],
                                    "no sampled series",not_applicable=None if status=="matched" else status),
                  **historical_ci(archive,"matched_delta" if alt else "matched_fp_per_series_delta",
                                  destination="matched_fp_per_series_delta",
                                  count_suffix="_valid_replicates" if alt else "_ci_valid_replicates"))
    if alt:
        f1 = ca_boot["f1"]-re_boot["f1"]
        result.update(f1_delta=f1[0],
                      **interval_fields("f1_delta",f1[1:],"no positive decisions and no predicted positives"),
                      **historical_ci(archive,"f1_delta",count_suffix="_valid_replicates"))
    if endpoint == PRESENCE:
        result.update(discordance(y,ca_pred,re_pred,groups))
    if (endpoint == PRESENCE and modality == "overall" and meta.get("cohort") == "full"
            and model == MODELS[0] and (ca, re) in ((ACR, GLOBAL), ("temperature_acr", "temperature_global_threshold"))):
        result["reconstructed_nominal_exact_mcnemar_p"] = mcnemar(
            result["negative_series_candidate_only"], result["negative_series_reference_only"])
    return result


def evaluate_operating(cohort, cohort_mask, truth, modalities, groups, protocol, frozen, columns, point_old,
                       pair_old, alt_old):
    operating, pairs, supports = [],[],[]
    diagnostics = {}
    policy = protocol["calibration_protocol"]
    for modality in ["overall",*sorted(set(modalities[cohort_mask]))]:
        mask = cohort_mask if modality=="overall" else cohort_mask & (modalities==modality)
        patient = groups[mask]
        weights = draws_for(patient,np.random.default_rng(SEED),REPLICATES)
        sample_sizes = weights.sum(1)
        diagnostics[modality] = dict(series=int(mask.sum()),patient_groups=len(set(patient)),
                                     sampled_series_min=int(sample_sizes.min()),sampled_series_max=int(sample_sizes.max()),
                                     weights=weights)
        for endpoint,cols in columns.items():
            endpoints = [("",slice(None))]
            if endpoint == ANATOMY:
                endpoints.extend((protocol["labels"][col],slice(i,i+1)) for i,col in enumerate(cols))
            for label,index in endpoints:
                y = truth[mask][:,cols][:,index]
                meta = support_row(cohort,modality,y,patient,endpoint,label,
                                   policy["minimum_positives"],policy["minimum_negatives"])
                supports.append(meta)
                historical_mod = "" if modality=="overall" else modality
                for model in MODELS:
                    results = {}
                    for (locked_model,locked_endpoint,method), rule in frozen.items():
                        if (locked_model,locked_endpoint) != (model,endpoint):
                            continue
                        alt = rule["rules"][0]["floor"] is None
                        if alt and (label or modality!="overall"):
                            continue
                        prediction = rule["pred"][mask,index]
                        counts, distributions = point_and_draws(y,prediction,weights)
                        old = point_old.get((model,endpoint,"0.01",historical_mod,label,method),{})
                        row = op_row(meta,model,method,rule["rules"],counts,distributions,old)
                        if cohort=="full" and not alt and old:
                            for field in (*counts,"sensitivity","fp_per_series"):
                                expected = old[field]
                                require(np.isnan(row[field]) if expected=="" else
                                        abs(row[field]-float(expected)) <= 1e-12,
                                        "Full-cohort point disagrees with frozen CSV")
                        results[method] = prediction,distributions,row
                        operating.append(row)
                    if label:
                        continue
                    for ca,re in protocol["test_reporting"]["comparisons_candidate_minus_reference"]:
                        old = pair_old.get((model,endpoint,"0.01",historical_mod,"",ca,re), {})
                        compare = pair_row(meta,model,ca,re,results[ca],results[re],y,patient,old,False,
                                           policy["targets"][endpoint],policy["absolute_sensitivity_tolerance"])
                        if cohort=="full" and old:
                            require(compare["status"]==old["status"],"Full-cohort matching disagrees with V15")
                            for field in ("sensitivity_delta","matched_fp_per_series_delta"):
                                expected = old[field]
                                value = compare[field]
                                require((value is None or np.isnan(value)) if expected=="" else
                                        abs(value-float(expected)) <= 1e-12,"Paired point disagrees with V15")
                        pairs.append(compare)
                    if modality=="overall":
                        for model_key,endpoint_key,method in alt_old:
                            if (model_key,endpoint_key) != (model,endpoint):
                                continue
                            old = alt_old[model,endpoint,method]
                            compare = pair_row(meta,model,method,GLOBAL,results[method],results[GLOBAL],y,patient,
                                               old,True,policy["targets"][endpoint],
                                               policy["absolute_sensitivity_tolerance"])
                            if cohort=="full" and old:
                                for metric in ("candidate_sensitivity","reference_sensitivity","candidate_fp_per_series",
                                               "reference_fp_per_series","sensitivity_delta"):
                                    require(abs(compare[metric]-float(old[metric]))<=1e-12,
                                            "Secondary comparison point disagrees with V15")
                                require(compare["status"]==old["status"],"Secondary matching disagrees with V15")
                            pairs.append(compare)
    for modality in sorted(set(modalities) - set(modalities[cohort_mask])):
        diagnostics[modality] = dict(series=0,patient_groups=0,status="empty stratum; no bootstrap")
        for endpoint,cols in columns.items():
            for label, width in [("",len(cols)), *((protocol["labels"][col],1) for col in cols if endpoint==ANATOMY)]:
                supports.append(support_row(cohort,modality,np.empty((0,width),dtype=bool),
                                            np.array([],dtype=str),endpoint,label))
    return operating,pairs,supports,diagnostics


def macro_distributions(by_label, labels):
    # A missing class in any anatomical label invalidates the AUROC/AP macro draw.
    return {metric:np.mean([by_label[label][metric] for label in labels],axis=0) for metric in SCORE_METRICS}


def score_row(meta, kind, model, scaling, metric, values, original):
    reason = ("all-one-class sample for the label or any anatomical macro component"
              if metric in ("roc_auc","average_precision") else "undefined score metric")
    return dict(**meta, analysis=kind, model=model, scaling=scaling, metric=metric, estimate=values[0],
                tier="exploratory", **interval_fields("estimate",values[1:],reason), **original)


def evaluate_scores(cohort,cohort_mask,truth,logits,modalities,groups,protocol,archive,diagnostics):
    rows = []
    labels = protocol["labels"]
    macro = "anatomical_macro"
    for modality in ["overall",*sorted(set(modalities[cohort_mask]))]:
        mask = cohort_mask if modality=="overall" else cohort_mask & (modalities==modality)
        patient = groups[mask]
        draws = diagnostics[modality]["weights"]
        weights = np.vstack((np.ones((1,mask.sum())),draws))
        y = truth[mask]
        all_scores = {}
        meta = {}
        for i,label in enumerate(labels):
            endpoint = PRESENCE if i==13 else "anatomical_label"
            meta[label] = support_row(cohort,modality,y[:,i:i+1],patient,endpoint,label)
        meta[macro] = support_row(cohort,modality,y[:,:13],patient,macro)
        meta[macro]["minimum_support_met"] = all(meta[label]["minimum_support_met"] for label in labels[:-1])
        meta[macro]["anatomical_labels_meeting_minimum_support"] = sum(meta[label]["minimum_support_met"] for label in labels[:-1])
        for idx,model in enumerate(MODELS):
            for condition,t in (("raw",1.),("temperature_scaled",protocol["temperatures"][model])):
                scores = sigmoid(logits[mask,idx]/t)
                by_label = {}
                for j,label in enumerate(labels):
                    values,_ = score_metrics(y[:,j],scores[:,j],weights)
                    by_label[label] = values
                    old = archive.get((model,"heldout_secondary",condition,modality,label), {})
                    for metric,distribution in values.items():
                        if cohort=="full" and old:
                            expected = old[metric]
                            require(np.isnan(distribution[0]) if expected=="" else
                                    abs(distribution[0]-float(expected))<=1e-12,
                                    "Full-cohort score metric disagrees with archived estimate")
                        rows.append(score_row(meta[label],"point",model,condition,metric,distribution,
                                              historical_ci(old,metric,"estimate")))
                if modality=="overall":
                    by_label[macro] = macro_distributions(by_label,labels[:-1])
                    for metric in SCORE_METRICS:
                        rows.append(score_row(meta[macro],"point",model,condition,metric,by_label[macro][metric],
                                              {}))
                all_scores[model,condition] = by_label
        if modality!="overall":
            continue
        for model in MODELS:
            for label,endpoint in ((labels[-1],PRESENCE),(macro,macro)):
                for metric in ("brier","ece_15"):
                    values = all_scores[model,"temperature_scaled"][label][metric]-all_scores[model,"raw"][label][metric]
                    rows.append(score_row(meta[label],"temperature_scaled_minus_raw",model,
                                          "temperature_scaled_minus_raw",metric,values,
                                          {}))
        for label in (labels[-1],macro):
            values = all_scores[MODELS[0],"raw"][label]["roc_auc"]-all_scores[MODELS[1],"raw"][label]["roc_auc"]
            rows.append(score_row(meta[label], "transformer_minus_cnn",
                                  "volumetric_transformer_minus_volumetric_cnn", "raw", "roc_auc",
                                  values, {}))
    return rows
