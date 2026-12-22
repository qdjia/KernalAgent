import errno
import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from kernalagent.benchmarking.compare import check_conditions, read_run
from kernalagent.benchmarking.experiment import load_case, load_object, save_result, validate_block_size, validate_implementation
from kernalagent.benchmarking.workflow import bench


@contextmanager
def execution_lock(path: Path):
    """Hold an OS lock for the lifetime of the open handle, including across processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError(f"another executor holds {path}. Retry after it exits") from error
        yield


def fingerprint(document: dict) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class PairSpec:
    run_id: str
    scenario: str
    phase: str
    comparison: str
    round_number: int
    config: Path
    config_sha256: str
    input_sha256: str | None
    order: tuple[str, str]
    block_size: int

    @property
    def pair_id(self) -> str:
        return f"{self.run_id}/{self.scenario}/{self.phase}/{self.comparison}/{self.round_number}"

    @classmethod
    def from_file(cls, path: Path) -> "PairSpec":
        document = load_object(path)
        if document.keys() != cls.__dataclass_fields__.keys():
            raise ValueError(f"{path}: incomplete or unknown pair spec fields")
        config, order = document["config"], document["order"]
        if not isinstance(config, str) or not config or not isinstance(order, list):
            raise ValueError(f"{path}: pair spec requires a config path and an implementation order array")
        return cls(**{**document, "config": (path.parent / config.replace("\\", "/")).resolve(), "order": tuple(order)})

    def validate(self) -> dict:
        for name in (self.run_id, self.scenario, self.comparison):
            if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError(f"invalid pair identity component: {name!r}")
        if self.phase not in ("aa", "ab") or type(self.round_number) is not int or self.round_number < 1:
            raise ValueError("pair spec requires an aa/ab phase and a positive round_number")
        if (
            not isinstance(self.order, tuple) or len(self.order) != 2 or self.comparison not in self.order
            or (self.phase == "aa") != (self.order[0] == self.order[1])
        ):
            raise ValueError("pair spec order must match the phase and comparison implementation")
        validate_block_size(self.block_size)
        if not isinstance(self.config_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.config_sha256):
            raise ValueError("pair spec requires a config_sha256 fingerprint")
        config, recorded = load_case(self.config, config_sha256=self.config_sha256)
        if (recorded["sha256"] if recorded else None) != self.input_sha256:
            raise ValueError(f"{self.config}: input_sha256 differs from the pair spec")
        for implementation in self.order:
            validate_implementation(config.operator, implementation)
        return {**asdict(config), "shape": list(config.shape)}


def read_attempt(directory: Path, identity: dict, spec: PairSpec, config: dict) -> tuple[dict, list[dict]]:
    if load_object(directory / "attempt.json") != identity:
        raise ValueError(f"{directory}: attempt identity does not match the pair spec")
    runs, artifacts = [], []
    conditions = None
    for slot, name in enumerate(spec.order, start=1):
        path = directory / f"{slot}-{name}.json"
        data = path.read_bytes()
        raw = json.loads(data)
        if not isinstance(raw, dict) or raw.get("pair_execution") != {**identity, "slot": slot}:
            raise ValueError(f"{path}: result does not belong to this attempt and slot")
        run = read_run(path, result=raw)
        if (
            run.implementation != name or {**run.conditions["config"], "operator": run.conditions["operator"]} != config
            or run.conditions.get("input_sha256") != spec.input_sha256
            or run.conditions.get("calls_per_sample", 1) != spec.block_size
            or "trace_range" in raw
        ):
            raise ValueError(f"{path}: benchmark conditions or implementation differ from the pair spec")
        if conditions is None:
            conditions = run.conditions
        else:
            check_conditions(conditions, run.conditions)
        artifact = {"file": path.relative_to(directory.parent.parent).as_posix(), "sha256": hashlib.sha256(data).hexdigest()}
        artifacts.append(artifact)
        runs.append({
            "slot": slot, "implementation": name, "file": path, "sha256": artifact["sha256"],
            "median_ms": median(run.latencies_ms), "correctness": raw["correctness"],
            **({"samples_ms": list(run.latencies_ms)} if raw.get("quality_version") else {}),
            "timed_gpu_ms": sum(run.latencies_ms) * spec.block_size,
            "initialization": raw.get("implementation_details", {}),
        })
    return {
        "pair_id": spec.pair_id, "attempt": identity["attempt"], "order": list(spec.order),
        "timing_method": conditions["timing_method"], "calls_per_sample": spec.block_size,
        "conditions": conditions, "runs": runs,
    }, artifacts


def commit_pair(path: Path, identity: dict, artifacts: list[dict]) -> None:
    save_result(path, {**identity, "artifacts": artifacts})


def pair_directory(spec: PairSpec, run_directory: Path) -> Path:
    return run_directory.resolve() / spec.scenario / spec.phase / spec.comparison / str(spec.round_number)


def check_output_path(path: Path) -> None:
    # Leave room for atomic temporary filenames on Windows hosts using the classic path limit.
    if os.name == "nt" and len(os.path.abspath(path).encode("utf-16-le")) // 2 > 235:
        raise ValueError(f"Windows output path is too long: {path}. Use a short root such as D:\\ka or results/k.")


def spec_document(spec: PairSpec, directory: Path) -> dict:
    try:
        config_path = os.path.relpath(spec.config, directory)
    except ValueError:
        config_path = str(spec.config)
    return {**asdict(spec), "config": config_path, "order": list(spec.order)}


def pair_identity(spec: PairSpec, document: dict) -> dict:
    return {
        "pair_id": spec.pair_id, "spec_sha256": fingerprint(document),
        "config_sha256": spec.config_sha256, "input_sha256": spec.input_sha256,
    }


def saved_spec(path: Path, expected: dict) -> dict:
    document = load_object(path)
    config = document.get("config")
    if not isinstance(config, str) or {**document, "config": config.replace("\\", "/")} != {
        **expected, "config": expected["config"].replace("\\", "/"),
    }:
        raise ValueError(f"{path}: saved pair spec differs. Start in a new run directory")
    return document


def read_commit(path: Path, spec: PairSpec, config: dict, identity: dict, record: dict) -> dict:
    attempt = record.get("attempt")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("invalid committed attempt number")
    execution = {**identity, "attempt": attempt}
    pair, artifacts = read_attempt(path.parent / "attempts" / f"{attempt:06d}", execution, spec, config)
    if record != {**execution, "artifacts": artifacts}:
        raise ValueError("completion references differ from the verified artifacts")
    return {**pair, "completion": path}


def read_completed_pair(spec: PairSpec, run_directory: Path) -> dict:
    """Verify existing evidence without executing a benchmark or repairing an attempt."""
    config = spec.validate()
    directory = pair_directory(spec, run_directory)
    document = saved_spec(directory / "spec.json", spec_document(spec, directory))
    completion = directory / "complete.json"
    return read_commit(completion, spec, config, pair_identity(spec, document), load_object(completion))


def measure_pair(spec: PairSpec, run_directory: Path, *, benchmark=bench, expected_conditions: dict | None = None) -> dict:
    """Execute one pair or recover its verified artifacts. The result is independent of the experiment report."""
    config = spec.validate()
    run_directory = run_directory.resolve()
    directory = pair_directory(spec, run_directory)
    check_output_path(directory / "attempts" / "000001" / f"2-{max(spec.order, key=len)}.json")
    with execution_lock(directory / "pair.lock"):
        plan_path = run_directory / "plan.json"
        if plan_path.is_file() and load_object(plan_path).get("run_id") != spec.run_id:
            raise ValueError(f"{plan_path}: run_id differs from the pair spec")
        document = spec_document(spec, directory)
        spec_path = directory / "spec.json"
        if spec_path.exists():
            document = saved_spec(spec_path, document)
        else:
            save_result(spec_path, document)
        return _execute_pair(spec, config, directory, pair_identity(spec, document), benchmark, expected_conditions)


def _execute_pair(spec, config, directory, identity, benchmark, expected_conditions):
    attempts = directory / "attempts"
    attempts.mkdir(exist_ok=True)
    latest = max(
        (int(path.name) for path in attempts.iterdir() if path.is_dir() and path.name.isascii() and path.name.isdigit()),
        default=0,
    )
    completion = directory / "complete.json"
    committed = None

    def read(attempt: int):
        return read_attempt(attempts / f"{attempt:06d}", {**identity, "attempt": attempt}, spec, config)

    def result(pair: dict, disposition: str) -> dict:
        if expected_conditions is not None:
            check_conditions(expected_conditions, pair["conditions"])
        return {**pair, "disposition": disposition, "completion": completion}

    if completion.exists():
        try:
            record = load_object(completion)
            attempt = record.get("attempt")
            if type(attempt) is not int or attempt < 1:
                raise ValueError("invalid committed attempt number")
            committed = attempt
            pair = read_commit(completion, spec, config, identity, record)
        except (OSError, ValueError):
            pass
        else:
            return result(pair, "reused")

    # A damaged completion must never be used to bless that same attempt again.
    if latest and (not completion.exists() or (committed is not None and latest > committed)):
        try:
            pair, artifacts = read(latest)
        except (OSError, ValueError):
            pass
        else:
            pair = result(pair, "recovered")
            commit_pair(completion, {**identity, "attempt": latest}, artifacts)
            return pair

    attempt = max(latest, committed or 0) + 1
    attempt_dir = attempts / f"{attempt:06d}"
    attempt_dir.mkdir()
    execution = {**identity, "attempt": attempt}
    save_result(attempt_dir / "attempt.json", execution)
    for slot, name in enumerate(spec.order, start=1):
        benchmark(
            spec.config, name, attempt_dir / f"{slot}-{name}.json",
            block_size=spec.block_size, pair_execution={**execution, "slot": slot},
        )
    pair, artifacts = read(attempt)
    pair = result(pair, "measured")
    commit_pair(completion, execution, artifacts)
    return pair
