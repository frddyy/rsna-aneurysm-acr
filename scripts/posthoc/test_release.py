import csv
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from inputs import overlap_masks


class ReleaseTests(unittest.TestCase):
    def test_union_of_patient_and_study_overlap(self):
        patient = np.array(["p1", "p1", "p2", "p3"])
        study = np.array(["s1", "s2", "s3", "s4"])
        a, b, keep = overlap_masks(patient, study, {"p1"}, {"s3"})
        np.testing.assert_array_equal(a, [True, True, False, False])
        np.testing.assert_array_equal(b, [False, False, True, False])
        np.testing.assert_array_equal(keep, [False, False, False, True])

    def test_synthetic_cli_is_deterministic_and_aggregate_only(self):
        script = Path(__file__).with_name("run.py")
        with TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ("first", "second")]
            for out in roots:
                subprocess.run([sys.executable, "-EBs", str(script), "synthetic",
                                "--output-dir", str(out)], check=True, cwd=tmp)
            files = sorted(path.name for path in roots[0].iterdir())
            self.assertEqual(files, sorted(path.name for path in roots[1].iterdir()))
            for name in files:
                first, second = ((root/name).read_bytes() for root in roots)
                self.assertEqual(hashlib.sha256(first).digest(), hashlib.sha256(second).digest())
                for key in (b"SeriesInstanceUID", b"PatientGroupID", b"StudyGroupID",
                            b"patient-", b"study-", b"resampling_weights", b"rule_parameters"):
                    self.assertNotIn(key, first)
            for name, expected in (("table_x.csv", 8), ("table_xi.csv", 10)):
                with (roots[0]/name).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),expected)


if __name__ == "__main__":
    unittest.main()
