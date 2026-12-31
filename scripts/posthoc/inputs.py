"""Read and verify local study artifacts. Identifiers are never emitted."""
import csv
import hashlib
import json

import numpy as np

from metrics import sigmoid

UID = "SeriesInstanceUID"
GROUPS = ("PatientGroupID", "StudyGroupID")
MODELS = ("volumetric_transformer", "volumetric_cnn")
READY = {"development": 3034, "calibration": 649, "test": 651}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "Duplicate JSON object key")
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(path):
    rows = read_csv(path)
    table = {row[UID]: row for row in rows}
    require(len(table) == len(rows) and "" not in table, f"Empty or duplicate series UID in {path.name}")
    return table


def load_predictions(input_dir, part, protocol, split, labels, lock):
    stem = "heldout" if part == "test" else part
    with np.load(input_dir / f"{stem}_predictions.npz", allow_pickle=False) as npz:
        require(set(npz.files) == {"uids","modalities","model_names","folds","labels","logits","probabilities"},
                part + " unexpected NPZ keys")
        uids, mods, logits, probs = (npz[k] for k in ("uids","modalities","logits","probabilities"))
        for key, axis in zip(("model_names","folds","labels"),("models","folds","labels")):
            require(npz[key].tolist() == protocol[axis], part + " NPZ axis mismatch")
    n = READY[part]
    require(uids.shape == mods.shape == (n,) and len(set(uids)) == n and set(uids) == set(lock["included"]),
            part + " NPZ UID membership mismatch")
    require(mods.tolist() == [lock["included"][uid]["modality"] for uid in uids], part + " NPZ modality mismatch")
    for array in (logits, probs):
        require(array.shape == (n,2,5,14) and array.dtype == np.float32 and np.isfinite(array).all(),
                part + " NPZ shape, dtype or finiteness mismatch")
    require(np.all((probs >= 0) & (probs <= 1)) and np.max(abs(probs-sigmoid(logits.astype(float)))) <= 2e-7,
            part + " fold probabilities inconsistent with sigmoid(logits)")
    require(all(uid in labels and labels[uid]["Modality"] == mod for uid, mod in zip(uids, mods, strict=True)),
            part + " NPZ modality differs from historical annotations")
    raw = [[labels[uid][label] for label in protocol["labels"]] for uid in uids]
    require(all(value in ("0", "1") for row in raw for value in row), "Expected binary reference labels")
    truth = np.array(raw) == "1"
    groups = np.array([split[uid]["patient_key"] for uid in uids])
    require(all(groups) and len(set(groups)) == n, part + " historical series-level key assumption failed")
    return truth, logits.mean(axis=2, dtype=np.float64), mods, groups, logits


def overlap_masks(patient, study, known_patient, known_study):
    """Identify test series linked to either prior-cohort grouping."""
    patient_overlap = np.isin(patient, sorted(known_patient - {""}))
    study_overlap = np.isin(study, sorted(known_study - {""}))
    return patient_overlap, study_overlap, ~(patient_overlap | study_overlap)


def historical_inputs(root, repository):
    reference = repository / "reproducibility"
    envelope = read_json(repository / "configs/test_protocol_lock.json")
    protocol = envelope["payload"]
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(hashlib.sha256(canonical.encode()).hexdigest() == envelope["payload_sha256"],
            "Frozen protocol digest mismatch")
    require(protocol["models"] == list(MODELS) and protocol["axes"] == ["series","model","fold","label"]
            and len(protocol["labels"]) == 14 and protocol["labels"][-1] == "Aneurysm Present"
            and protocol["folds"] == [1,2,3,4,5], "Unexpected frozen protocol axes")
    identity = protocol["calibration_identity"]
    for name, expected in (
        ("train.csv", identity["source_train_csv_sha256"]),
        ("split_manifest.csv", identity["split_manifest_sha256"]),
        ("development_manifest_final.csv",
         read_json(reference/"development_cohort_lock.json")["files_sha256"]["development_manifest_final.csv"]),
        ("calibration_predictions.npz", protocol["source_sha256"]["calibration_predictions"]),
        ("calibration_cohort_lock.json", protocol["source_sha256"]["calibration_cohort_lock"]),
    ):
        require(sha(root/name) == expected, "Historical artifact fingerprint mismatch: " + name)
    train, split, mira = (indexed(root/name) for name in ("train.csv", "split_manifest.csv", "dataset.csv"))
    require(set(train) == set(split), "Split and ground-truth membership differ")
    expected_lock_hash = {r["filename"]: r["sha256"] for r in
                          read_json(reference/"source_artifact_hashes.json")["artifacts"]}
    locks = {part: read_json(root/f"{part}_cohort_lock.json") for part in ("calibration","test")}
    require(sha(root/"test_cohort_lock.json") == expected_lock_hash["test_cohort_lock.json"],
            "Test cohort lock differs from the release fingerprint")
    require(locks["test"]["identity"]["test_protocol_sha256"] == envelope["payload_sha256"],
            "Test cohort is bound to a different protocol")
    members = {"development":set(indexed(root/"development_manifest_final.csv")),
               **{part:set(lock["included"]) for part, lock in locks.items()}}
    require(all(len(members[part]) == READY[part] and
                all(uid in split and split[uid]["partition"] == part for uid in cohort)
                for part, cohort in members.items()), "Post-QC membership disagrees with the locked split")
    data = {}
    reports = {}
    for part, lock in locks.items():
        stem = "heldout" if part == "test" else part
        report = read_json(root/f"{stem}_inference_report.json")
        if part == "calibration":
            require(sha(root/f"{stem}_inference_report.json") == protocol["source_sha256"]["inference_report"],
                    "Calibration report fingerprint mismatch")
        fields = {
            "status":"complete", "mode":"full", "identity":lock["identity"], "series":READY[part],
            "model_names":protocol["models"], "folds":protocol["folds"], "labels":protocol["labels"],
            "axes":protocol["axes"], "checkpoints":protocol["checkpoints"], "dtype":"float32", "tf32":False,
            "logits_shape":[READY[part], 2, 5, 14],
            "cohort_lock_sha256":sha(root/f"{part}_cohort_lock.json"),
            "predictions_sha256":sha(root/f"{stem}_predictions.npz"),
        }
        require(all(report.get(key) == value for key, value in fields.items()),
                f"{part} inference report does not match the approved inputs")
        reports[part] = {"bound_to_predictions_and_cohort":True}
        data[part] = load_predictions(root, part, protocol, split, train, lock)
    require(all(uid in mira and all(mira[uid][key].strip() for key in GROUPS)
                for uid in members["calibration"] | members["test"]), "Incomplete calibration or test linkage")
    with np.load(root/"heldout_predictions.npz", allow_pickle=False) as npz:
        order = npz["uids"].tolist()
    prior = members["development"] | members["calibration"]
    known = [{mira.get(uid, {}).get(key, "").strip() for uid in prior} for key in GROUPS]
    patient, study = (np.array([mira[uid][key].strip() for uid in order]) for key in GROUPS)
    op, os, subset = overlap_masks(patient, study, *known)
    counts = np.unique(patient, return_counts=True)[1]
    unlinked = [sum(not mira.get(uid, {}).get(key, "").strip() for uid in members["development"]) for key in GROUPS]
    linkage = dict(full_series=len(order),full_groups=len(counts),two_series_groups=int(sum(counts==2)),
                   overlap_patient=int(op.sum()),overlap_study=int(os.sum()),
                   subset_series=int(subset.sum()),subset_groups=len(set(patient[subset])),
                   unlinked_development_patient=unlinked[0],unlinked_development_study=unlinked[1])
    return protocol, data, patient, subset, linkage, train, members, reports
