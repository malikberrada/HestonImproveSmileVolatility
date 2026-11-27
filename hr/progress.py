import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_json(path, contents):
    path = Path(path)
    data = json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp.write(data)
    try:
        for attempt in range(5):
            try:
                os.replace(tmp.name, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class Progress:
    """The heartbeat also runs during native kernels, subprocesses and network waits."""

    def __init__(self, directory=None):
        self.dir = Path(directory) if directory else None
        self.lock = threading.RLock()
        self.started = time.monotonic()
        self.stage_time = self.started
        self.state = {
            "stage": "Initialisation",
            "detail": "",
            "done": 0,
            "total": None,
            "status": "running",
        }
        self.overall_done = 0
        self.overall_total = 0
        self.last = 0.0
        self.terminal = sys.stderr.isatty()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def plan(self, total):
        with self.lock:
            self.overall_done = 0
            self.overall_total = total

    def milestone(self):
        with self.lock:
            if self.overall_total:
                self.overall_done += 1
                self._emit(force=True)

    def stage(self, name, total=None, detail=""):
        with self.lock:
            self.stage_time = time.monotonic()
            self.state.update(stage=name, done=0, total=total, detail=detail)
            self._emit(force=True, newline=True)

    def tick(self, done, detail="", force=False):
        with self.lock:
            self.state.update(done=done, detail=detail)
            self._emit(force=force or done == self.state["total"])

    def _heartbeat(self):
        while not self.stopped.wait(3):
            with self.lock:
                self._emit(force=True)

    def _emit(self, force=False, newline=False):
        now = time.monotonic()
        if not force and now - self.last < (0.35 if self.terminal else 1.5):
            return
        self.last = now
        s = self.state.copy()
        elapsed = now - self.stage_time
        s.update(
            timestamp_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            elapsed_s=round(now - self.started, 2),
            stage_elapsed_s=round(elapsed, 2),
        )
        s.update(overall_done=self.overall_done, overall_total=self.overall_total)
        done, total = s["done"], s["total"]
        eta = elapsed * (total - done) / done if total and 0 < done <= total else None
        s["eta_stage_s"] = round(eta, 1) if eta is not None else None
        if total:
            frac = min(1.0, done / total)
            n = int(16 * frac)
            bar = f"[{'#' * n}{'-' * (16 - n)}] {done}/{total} ({frac:.0%})"
        else:
            bar = f"[{'|/-'[int(now) % 3]}] {done} unités"
        timing = f"{elapsed:.0f}s" + (f" | ETA ~{eta:.0f}s" if eta is not None else "")
        overall = f"Total {self.overall_done}/{self.overall_total} | " if self.overall_total else ""
        line = f"{overall}{s['stage']} {bar} | {timing} | {s['detail']}"
        if self.terminal:
            print(
                ("\n" if newline else "\r") + line.ljust(getattr(self, "last_len", 0)),
                file=sys.stderr,
                end="",
                flush=True,
            )
            self.last_len = len(line)
        else:
            print(line, file=sys.stderr, flush=True)
        if self.dir:
            atomic_json(self.dir / "progress.json", s)
            with (self.dir / "progress.log").open("a", encoding="utf-8") as f:
                f.write(s["timestamp_utc"] + " " + line + "\n")

    def close(self, error=None):
        self.stopped.set()
        self.thread.join()
        with self.lock:
            if error is None:
                self.state.update(
                    stage="Terminé", done=1, total=1, status="complete", detail="résultats écrits"
                )
            else:
                self.state.update(status="failed", detail=str(error) or type(error).__name__)
            self._emit(force=True, newline=True)
        if self.terminal:
            print(file=sys.stderr)


class Silent:
    def plan(self, *args, **kwargs):
        pass

    def milestone(self, *args, **kwargs):
        pass

    def stage(self, *args, **kwargs):
        pass

    def tick(self, *args, **kwargs):
        pass
