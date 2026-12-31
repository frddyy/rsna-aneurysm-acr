"""Analyze synthetic examples or replay authorized historical inputs on CPU."""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

from clustered import (ACR, ANATOMY, GLOBAL, PRESENCE, REPLICATES, SEED, MIN_FINITE,
                       evaluate_operating, evaluate_scores, prepare_decisions, reference_tables)
from inputs import MODELS, historical_inputs, overlap_masks, read_csv, require, write_csv
from metrics import delong
from verification import audit_candidates, cohort_metadata, paired_brier, rounded

REPOSITORY = Path(__file__).resolve().parents[2]


def synthetic_inputs():
    rng = np.random.default_rng(202)
    n = 60
    labels = [f"Synthetic anatomy {i+1}" for i in range(13)] + ["Aneurysm Present"]
    truth = rng.random((n,14)) < .45
    logits = rng.normal(size=(n,2,14)) + truth[:,None,:]
    modalities = np.repeat(["Synthetic A","Synthetic B"],n//2)
    patient = np.array([f"patient-{i//2:02}" for i in range(n)])
    study = np.array([f"study-{i:02}" for i in range(n)])
    po, so, subset = overlap_masks(patient,study,{"patient-00"},{"study-02"})
    temperatures = dict(zip(MODELS,[.8,1.2],strict=True))
    points = []
    pairs = [[ACR,GLOBAL],["temperature_acr","temperature_global_threshold"],
             ["temperature_acr",ACR],["temperature_global_threshold",GLOBAL]]
    for model in MODELS:
        for endpoint, cols in ((PRESENCE, labels[-1:]), (ANATOMY, labels[:-1])):
            for floor in (.01,.1):
                points.append(dict(model=model,scope=endpoint,labels=cols,floor=floor,methods={
                    GLOBAL:dict(temperature=1.,threshold=.55),
                    ACR:dict(temperature=1.,thresholds=[.54]*len(cols)),
                    "temperature_global_threshold":dict(temperature=temperatures[model],threshold=.55),
                    "temperature_acr":dict(temperature=temperatures[model],thresholds=[.54]*len(cols)),
                }))
    protocol = dict(labels=labels, operating_points=points, temperatures=temperatures,
                    test_reporting={"comparisons_candidate_minus_reference":pairs},
                    calibration_protocol=dict(minimum_positives=5,minimum_negatives=5,
                                              absolute_sensitivity_tolerance=.02,targets={PRESENCE:.8,ANATOMY:.8}))
    data = {"test":(truth,logits,modalities,None,None)}
    linkage = dict(full_series=n,full_groups=len(set(patient)),overlap_patient=int(po.sum()),
                   overlap_study=int(so.sum()),subset_series=int(subset.sum()),subset_groups=len(set(patient[subset])))
    return protocol,data,patient,subset,linkage


def table_rows(pairs, scores):
    """Project overall ACR/global and paired score contrasts into manuscript schemas."""
    rule_pairs = {(ACR, GLOBAL):"raw", ("temperature_acr", "temperature_global_threshold"):"scaled"}
    relevant = [row for row in pairs
                if row["modality"] == "overall" and (row["candidate"], row["reference"]) in rule_pairs]
    keyed = {(r["cohort"],r["model"],r["endpoint"],r["candidate"],r["reference"]):r for r in relevant}
    operating = []
    for model in MODELS:
        for endpoint in (PRESENCE, ANATOMY):
            for (candidate,reference), scaling in rule_pairs.items():
                full = keyed["full",model,endpoint,candidate,reference]
                sub = keyed["no_observed_overlap",model,endpoint,candidate,reference]
                operating.append(dict(model=model,endpoint=endpoint,scaling=scaling,
                    full_status=full["status"],full_delta_fp=full["matched_fp_per_series_delta"],
                    full_ci_lower=full["matched_fp_per_series_delta_ci_lower"],
                    full_ci_upper=full["matched_fp_per_series_delta_ci_upper"],
                    full_finite=full["matched_fp_per_series_delta_replicates_finite"],
                    subset_status=sub["status"],subset_acr_sensitivity=sub["candidate_sensitivity"],
                    subset_global_sensitivity=sub["reference_sensitivity"],
                    subset_acr_fp_per_series=sub["candidate_fp_per_series"],
                    subset_global_fp_per_series=sub["reference_fp_per_series"]))
    contrast = {}
    for row in scores:
        if row["analysis"] == "point":
            continue
        key = tuple(row[k] for k in ("analysis","model","endpoint","metric"))
        entry = contrast.setdefault(key, dict(zip(("analysis","model","endpoint","metric"),key,strict=True)))
        prefix = "full" if row["cohort"]=="full" else "subset"
        for name in ("estimate","estimate_ci_lower","estimate_ci_upper","estimate_replicates_finite"):
            entry[f"{prefix}_{name}"] = row[name]
    return operating, list(contrast.values())


def run(args):
    output = args.output_dir.resolve()
    if args.mode == "synthetic":
        require(args.input_dir is None, "Synthetic mode does not accept historical inputs")
        protocol,data,patient,subset,linkage = synthetic_inputs()
        refs = ({}, {}, {}, {})
        secondary = []
        reports = {}
    else:
        require(args.input_dir is not None, "Historical mode requires --input-dir")
        require(not output.is_relative_to(REPOSITORY), "Keep historical output outside the release checkout")
        protocol,data,patient,subset,linkage,train,members,reports = historical_inputs(args.input_dir,REPOSITORY)
        refs = reference_tables(REPOSITORY/"results")
        secondary = read_csv(REPOSITORY/"results/secondary/secondary_thresholds.csv")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "Output directory must be empty to avoid replacing artifacts")
    truth,logits,modalities,_,_ = data["test"]
    frozen,columns = prepare_decisions(protocol,logits,secondary)
    operating,pairs,scores,support = [],[],[],[]
    for cohort,mask in (("full",np.ones(len(patient),dtype=bool)),("no_observed_overlap",subset)):
        op, pc, cs, draws = evaluate_operating(cohort,mask,truth,modalities,patient,protocol,frozen,columns,*refs[:3])
        operating.extend(op)
        pairs.extend(pc)
        support.extend(cs)
        scores.extend(evaluate_scores(cohort,mask,truth,logits,modalities,patient,protocol,refs[3],draws))
    table_x,table_xi = table_rows(pairs,scores)
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in (("operating_points",operating),("paired_comparisons",pairs),("score_diagnostics",scores),
                      ("cohort_support",support),("table_x",table_x),("table_xi",table_xi)):
        write_csv(output/f"{name}.csv",rows)
    if args.mode == "historical":
        candidates = audit_candidates(protocol,data["calibration"],data["test"],secondary)
        require(all(row["status"]!="MISMATCH" for row in candidates), "A frozen threshold did not replay")
        write_csv(output/"threshold_candidate_audit.csv",candidates)
        summaries = {part:cohort_metadata(train,uids,protocol["labels"]) for part,uids in members.items()}
        (output/"cohort_metadata.json").write_text(json.dumps(summaries,indent=2)+"\n")
        brier = []
        for i,model in enumerate(MODELS):
            t = protocol["temperatures"][model]
            for mod in ["overall",*sorted(set(modalities))]:
                mask = np.ones(len(patient),dtype=bool) if mod=="overall" else modalities==mod
                raw,scaled,delta = paired_brier(truth[mask],logits[mask,i],t)
                for endpoint in ([PRESENCE,ANATOMY] if mod=="overall" else [PRESENCE]):
                    select = slice(13,14) if endpoint==PRESENCE else slice(0,13)
                    raw_value, scaled_value, delta_value = (series[select].mean() for series in (raw,scaled,delta))
                    brier.append(dict(model=model, modality=mod,
                                      endpoint="aneurysm_presence" if endpoint==PRESENCE else "anatomical_macro",
                                      raw=raw_value,scaled=scaled_value,delta=delta_value,
                                      delta_4dp=rounded(delta_value,4),
                                      subtraction_of_rounded_parts=rounded(scaled_value,4)-rounded(raw_value,4)))
        write_csv(output/"brier_rounding.csv",brier)
        nominal = delong(truth[:,-1], logits[:,0,-1], logits[:,1,-1])
        (output/"nominal_delong.json").write_text(json.dumps(dict(zip(
            ("delta","ci_lower","ci_upper","z","p"),nominal,strict=True)),indent=2)+"\n")
    manifest = dict(mode=args.mode,python=platform.python_version(),numpy=np.__version__,device="CPU",
                    replicates=REPLICATES,seed=SEED,minimum_finite=MIN_FINITE,linkage=linkage,
                    report_checks=reports)
    (output/"run.json").write_text(json.dumps(manifest,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("synthetic","historical"))
    parser.add_argument("--input-dir",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        # Suppress paths and record keys for authorized historical runs.
        message = str(error) if isinstance(error,ValueError) else type(error).__name__
        sys.exit("Analysis failed: "+message)


if __name__ == "__main__":
    main()
