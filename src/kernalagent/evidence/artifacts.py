"""Compact completed Workbench source runs only. Never collect by extension or age."""

import io
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from kernalagent.benchmarking.experiment import load_object
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.evidence.archive import source_files, zip_bundle
from kernalagent.evidence.verify import open_source_evidence


def linked(path):
    return path.is_symlink() or path.is_junction()


def inventory(root):
    counts, jobs = Counter(), Counter()
    files = size = links = 0
    for folder, dirs, names in os.walk(root):
        path = Path(folder)
        safe = [d for d in dirs if not linked(path / d)]
        links += len(dirs) - len(safe)
        dirs[:] = safe
        for name in names:
            child = path / name
            if linked(child):
                links += 1
                continue
            files += 1
            size += child.stat().st_size
            counts[child.suffix] += 1
            if name == "job.json" and path.parent.name == ".jobs":
                job = load_object(child)
                jobs[job["worker"]] += 1
    return dict(files=files, bytes=size, types=counts, worker_states=jobs, skipped_links=links)


def compact(directory, *, apply):
    """Caller owns worker.lock. Publish the verified ZIP before unlinking identical members."""
    if linked(directory) or any(linked(Path(path) / n) for path, dirs, files in os.walk(directory)
                                for n in dirs + files):
        raise ValueError("linked run")
    packed = directory / "evidence.zip"
    existing = packed.exists()
    files = source_files(directory)
    if not files:
        return 0, 0
    if any(path.stat().st_nlink > 1 for path in files):
        raise ValueError("shared files in run")
    if not existing and not (directory / "summary.json").is_file():
        raise ValueError("run is incomplete")
    data = packed.read_bytes() if existing else zip_bundle(directory, files)
    with open_source_evidence(io.BytesIO(data)) as (bundle, proof):
        if proof["run_id"] != directory.name:
            raise ValueError("run identity differs")
        for path in files:
            if path.read_bytes() != (bundle / path.relative_to(directory)).read_bytes():
                raise ValueError("run changed since export")
        saving = sum(path.stat().st_size for path in files) - (0 if existing else len(data))
        if saving <= 0:
            return 0, 0
        if apply:
            if not existing:
                with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                    temp = Path(tmp.name)
                    tmp.write(data)
                try:
                    temp.replace(packed)
                finally:
                    temp.unlink(missing_ok=True)
            for path in files:
                path.unlink()
    return len(files) - int(not existing), saving


def publish_study(directory, target):
    """Give a completed research run a replay name without storing a second ZIP."""
    with execution_lock(directory.parent / ".jobs" / directory.name / "worker.lock"):
        with execution_lock(directory / "optimization.lock"):
            compact(directory, apply=True)
            target.hardlink_to(directory / "evidence.zip")


def prune(root, *, apply=False):
    """Only explicitly registered, finished jobs under this one local workbench root."""
    jobs = root / ".jobs"
    if not jobs.is_dir() or linked(jobs):
        raise ValueError("expected a local workbench root with .jobs")
    runs = files = savings = 0
    skipped = Counter()
    for folder in jobs.iterdir():
        if not re.fullmatch("[0-9a-f]{32}", folder.name) or linked(folder) or not folder.is_dir():
            skipped["unmanaged"] += 1
            continue
        path = folder / "job.json"
        lock = folder / "worker.lock"
        if linked(path) or linked(lock) or not path.is_file() or not lock.is_file():
            skipped["unmanaged"] += 1
            continue
        try:
            with execution_lock(lock):
                job = load_object(path)
                if (job.get("kind") != "source" or job.get("run_id") != folder.name
                        or job.get("worker") != "finished"):
                    skipped["protected"] += 1
                    continue
                directory = root / folder.name
                run_lock = directory / "optimization.lock"
                if linked(directory) or linked(run_lock) or not run_lock.is_file():
                    skipped["unmanaged"] += 1
                    continue
                with execution_lock(run_lock):
                    count, size = compact(directory, apply=apply)
                files += count
                savings += size
                runs += int(count > 0)
        except RuntimeError:
            skipped["busy"] += 1
        except (OSError, ValueError, KeyError, BadZipFile):
            skipped["unverified"] += 1
    return dict(apply=apply, runs=runs, net_files=files, saved_bytes=savings, skipped=skipped)
