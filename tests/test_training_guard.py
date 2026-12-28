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

    def test_invalid_manifests(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").symlink_to(Path(__file__).resolve().parents[1] / "scripts")
            raw = root / "data/raw/oulad"
            raw.mkdir(parents=True)

            for name in ("studentInfo", "studentRegistration", "studentVle"):
                (raw / f"{name}.csv").write_text(f"{name}\n")

            cmd = ["bash", "scripts/verify_data.sh"]
            subprocess.run(cmd, cwd=root, check=True)

            manifest = root / "outputs/oulad.sha256"
            lines = manifest.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(lines), 3)

            cases = {
                "missing": b"".join(lines[:-1]),
                "duplicate": b"".join(lines + lines[:1]),
                "empty": b"",
            }

            for case, content in cases.items():
                with self.subTest(case=case):
                    manifest.write_bytes(content)
                    result = subprocess.run(cmd, cwd=root, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(manifest.read_bytes(), content)

            manifest.write_bytes(b"".join(lines))
            subprocess.run(cmd, cwd=root, check=True)
