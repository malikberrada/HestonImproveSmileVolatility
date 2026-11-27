"""Bootstrap the pip-based calibration with the selected 64-bit Python 3.12."""

import argparse
import errno
import json
import os
import struct
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import count
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEDICATED = ".venv-heston-py312"
SCRIPTS = "Scripts" if os.name == "nt" else "bin"
PYTHON = "python.exe" if os.name == "nt" else "python"
PROBE = """
import importlib.util, json, struct, sys
print(json.dumps([list(sys.version_info[:3]), struct.calcsize('P') * 8,
                  sys.prefix, sys.base_prefix, importlib.util.find_spec('pip') is not None,
                  sys.implementation.name]))
"""


def command(args, label, env, cwd=None):
    start = time.monotonic()
    with subprocess.Popen(args, env=env, cwd=cwd) as process:
        while True:
            try:
                rc = process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                print(f"{label} | {time.monotonic() - start:.0f} s", flush=True)
                continue
            if rc:
                raise subprocess.CalledProcessError(rc, args)
            return


@contextmanager
def preparation_lock(root):
    """Keep simultaneous launches out of the same venv until pip has finished."""
    if os.name == "nt":
        import msvcrt
    else:
        import fcntl

    with (root / ".heston-bootstrap.lock").open("a+b") as handle:
        start = time.monotonic()
        while True:
            try:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                print(
                    f"Attente de la préparation en cours | {time.monotonic() - start:.0f} s",
                    flush=True,
                )
                time.sleep(3)
        yield
        # Closing the handle also releases the OS lock after an interrupted launch.


def supported_python(implementation, version, bits):
    return implementation == "cpython" and tuple(version[:2]) == (3, 12) and bits == 64


def inspect_environment(directory):
    """Probe the executable itself; activation and pyvenv.cfg can both be stale."""
    executable = directory / SCRIPTS / PYTHON
    if not executable.is_file():
        return False, "interpréteur introuvable"
    try:
        result = subprocess.run(
            [str(executable), "-I", "-c", PROBE],
            capture_output=True,
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        version, bits, prefix, base, has_pip, implementation = json.loads(result.stdout)
        description = f"Python {'.'.join(map(str, version))} ({bits} bits)"
        actual_prefix = Path(prefix).resolve()
        if (
            actual_prefix != directory.resolve()
            or actual_prefix == Path(base).resolve()
        ):
            return False, f"{description}, environnement virtuel invalide"
        if not has_pip:
            return False, f"{description}, pip absent"
        return supported_python(implementation, version, bits), description
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return False, "interpréteur inutilisable"


def child_environment(directory):
    env = os.environ.copy()
    old_env = env.get("VIRTUAL_ENV")
    scripts = directory / SCRIPTS
    to_remove = {scripts}
    if old_env:
        to_remove.add(Path(old_env) / SCRIPTS)
    entries = [p for p in os.get_exec_path(env) if Path(p.strip('"')) not in to_remove]
    env.update(
        VIRTUAL_ENV=str(directory),
        PATH=os.pathsep.join([str(scripts), *entries]),
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
    )
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


def select_environment(root):
    for index in count():
        if index == 0:
            directory = root / ".venv"
        else:
            directory = root / (DEDICATED if index == 1 else f"{DEDICATED}-{index}")
        exists = os.path.lexists(directory)
        if not exists and index == 0:
            continue
        if not exists:
            print(f"Création de l’environnement | {directory}", flush=True)
            command(
                [sys.executable, "-I", "-m", "venv", str(directory)],
                "Création de l’environnement",
                child_environment(directory),
            )
        usable, description = inspect_environment(directory)
        if usable:
            executable = directory / SCRIPTS / PYTHON
            print(f"Python retenu | {description} | {executable}", flush=True)
            return directory
        if not exists:
            raise RuntimeError(
                f"Vérification de {directory} après création | {description}"
            )
        print(
            f"Environnement existant conservé | {directory} | {description}", flush=True
        )


def requirements_for(args):
    if args[0] in {"run", "test", "doctor", "bench", "price", "replay", "optimise", "limites", "discriminer", "par-contrat"} and not any(
        arg in ("--help", "-h") for arg in args
    ):
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
        backend = parser.parse_known_args(args[1:])[0].backend
        if backend == "cuda":
            return "requirements-cuda.txt"
    return "requirements.txt"


def main():
    bits = struct.calcsize("P") * 8
    print(
        f"[1/3] Lanceur Python {sys.version.split()[0]} ({bits} bits) | {sys.executable}",
        flush=True,
    )
    if not supported_python(sys.implementation.name, sys.version_info, bits):
        raise SystemExit(
            "Python 3.12 x64 est requis. Sous Windows, lancer py -3.12 Lancer.py."
        )
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        args = ["run", *args]
    requirements = requirements_for(args)
    with preparation_lock(ROOT):
        directory = select_environment(ROOT)
        py = str(directory / SCRIPTS / PYTHON)
        env = child_environment(directory)
        print(
            "[2/3] Vérification des dépendances et installation si nécessaire",
            flush=True,
        )
        # pip checks the installed distributions, including after a partial installation.
        command(
            [
                py,
                "-I",
                "-m",
                "pip",
                "--disable-pip-version-check",
                "install",
                "--only-binary=:all:",
                "--progress-bar",
                "on",
                "-r",
                str(ROOT / requirements),
            ],
            "Vérification / installation des dépendances",
            env,
            cwd=ROOT,
        )

    print("[3/3] Démarrage de la commande " + " ".join(args), flush=True)
    return subprocess.call([py, str(ROOT / "run.py"), *args], env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        print(
            f"Échec de la préparation | {exc.cmd[0]} | code {exc.returncode}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(exc.returncode)
    except (OSError, RuntimeError) as exc:
        sys.exit(f"Échec du lancement | {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
