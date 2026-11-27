"""Regression coverage for the Python environment selected by Lancer.py."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import Lancer


class LauncherTests(unittest.TestCase):
    def test_cuda_wheels_only_for_commands_using_the_gpu(self):
        for args in (["run"], ["doctor", "--arch", "86"], ["test", "--backend=cuda"], ["replay"], ["optimise", "--arch", "86"]):
            self.assertEqual(Lancer.requirements_for(args), "requirements-cuda.txt")
        for args in (["run", "--backend", "cpu"], ["price", "--backend=cpu"],
                     ["optimise", "--backend", "cpu"], ["verify"], ["compare"], ["collect"], ["status"], ["bench", "--help"]):
            self.assertEqual(Lancer.requirements_for(args), "requirements.txt")

    def test_checks_executable_version_bitness_and_real_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            directory = root / ".venv"
            executable = directory / Lancer.SCRIPTS / Lancer.PYTHON
            executable.parent.mkdir(parents=True)
            executable.touch()
            (directory / "pyvenv.cfg").write_text("version = 3.12.0\n")
            for version, bits, prefix, base, pip, expected in (
                ([3, 9, 25], 64, directory, root, True, False),
                ([3, 12, 1], 32, directory, root, True, False),
                ([3, 12, 1], 64, root, root, True, False),
                ([3, 12, 1], 64, root / "other", root, True, False),
                ([3, 12, 1], 64, directory, root, False, False),
                ([3, 12, 1], 64, directory, root, True, True),
            ):
                with self.subTest(version=version, bits=bits, prefix=prefix, pip=pip):
                    report = json.dumps(
                        [version, bits, str(prefix), str(base), pip, "cpython"]
                    )
                    with patch.object(
                        Lancer.subprocess,
                        "run",
                        return_value=subprocess.CompletedProcess([], 0, stdout=report),
                    ) as run:
                        self.assertEqual(
                            Lancer.inspect_environment(directory)[0], expected
                        )
                        self.assertEqual(
                            run.call_args.args[0][:3], [str(executable), "-I", "-c"]
                        )

    def test_reuses_existing_compatible_local_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            directory = root / ".venv"
            directory.mkdir()
            with (
                patch.object(
                    Lancer, "inspect_environment", return_value=(True, "Python 3.12")
                ),
                patch.object(Lancer, "command") as command,
            ):
                self.assertEqual(Lancer.select_environment(root), directory)
                command.assert_not_called()

    def test_parallel_launches_recover_and_preserve_occupied_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "Finance I&II"
            root.mkdir()
            old = root / ".venv"
            old.mkdir()
            marker = old / "hr-requirements.sha256"
            marker.write_text("ancien environnement")
            occupied = root / Lancer.DEDICATED
            occupied.write_text("autre projet")
            expected = root / (Lancer.DEDICATED + "-2")
            shutil.copyfile(Lancer.__file__, root / "Lancer.py")
            (root / "requirements.txt").write_text("")
            (root / "requirements-cuda.txt").write_text("-r requirements.txt\n")
            (root / "run.py").write_text(
                "import json, os, sys\n"
                "print(json.dumps([sys.executable, sys.prefix, os.environ['VIRTUAL_ENV'], "
                "os.environ['PATH'].split(os.pathsep), sys.argv[1:]]))\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update(
                VIRTUAL_ENV=str(old),
                PATH=str(old / Lancer.SCRIPTS) + os.pathsep + env["PATH"],
                PIP_NO_INDEX="1",
                PYTHONIOENCODING="utf-8",
            )
            args = [
                "run",
                "--backend",
                "cuda",
                "--arch",
                "86",
                "--out",
                "runs/avec espace",
            ]

            def launch(_):
                return subprocess.run(
                    [sys.executable, str(root / "Lancer.py"), *args],
                    cwd=root,
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(launch, range(2)))
            for result in results:
                self.assertEqual(
                    result.returncode, 0, msg=result.stderr + result.stdout
                )
                exe, prefix, activated, paths, child_args = json.loads(
                    result.stdout.splitlines()[-1]
                )
                self.assertEqual(Path(exe), expected / Lancer.SCRIPTS / Lancer.PYTHON)
                self.assertEqual(Path(prefix), expected)
                self.assertEqual(Path(activated), expected)
                self.assertEqual(Path(paths[0]), expected / Lancer.SCRIPTS)
                self.assertNotIn(old / Lancer.SCRIPTS, list(map(Path, paths)))
                self.assertEqual(child_args, args)
            self.assertEqual(marker.read_text(), "ancien environnement")
            self.assertEqual(occupied.read_text(), "autre projet")
            self.assertFalse((root / (Lancer.DEDICATED + "-3")).exists())


if __name__ == "__main__":
    unittest.main()
