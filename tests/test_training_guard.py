import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class TrainingGuardTest(unittest.TestCase):
    def test_changed_data_blocks_training(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").symlink_to(Path(__file__).resolve().parents[1] / "scripts")
            raw = root / "data/raw/oulad"
            raw.mkdir(parents=True)

            for name in ("studentInfo", "studentRegistration", "studentVle"):
                (raw / f"{name}.csv").write_text("original\n")

            stub = root / "python"
            stub.write_text("#!/bin/sh\necho trained >> runs\n")
            stub.chmod(0o755)

            env = dict(os.environ, PATH=folder + os.pathsep + os.environ["PATH"])
            cmd = ["bash", "scripts/train_model.sh"]

            subprocess.run(cmd, cwd=root, env=env, check=True)

            (raw / "studentVle.csv").write_text("changed\n")
            result = subprocess.run(cmd, cwd=root, env=env, capture_output=True)

            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((root / "runs").read_text(), "trained\n")
