"""Verified, portable exports. Keep the same ZIP contract for live and archived runs."""

import hashlib
import io
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from kernelagent.agent.model_api import CONNECTION_FIELDS
from kernelagent.evidence.portfolio import expanded_evidence, pack_evidence, verify_evidence
from kernelagent.evidence.verify import open_source_evidence


def redact(value):
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()
                if key.lower() not in CONNECTION_FIELDS}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for key in ("KERNELAGENT_API_KEY", "KERNALAGENT_API_KEY", "API_KEY"):
            if secret := os.getenv(key):
                value = value.replace(secret, "[已脱敏]")
        return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [已脱敏]", value)
    return value


def zip_bundle(bundle, files=None):
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        manifest = []
        for path in sorted(bundle.rglob("*") if files is None else files):
            if not path.is_file():
                continue
            name = path.relative_to(bundle).as_posix()
            content = path.read_bytes()
            if files is not None:
                manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}")
            if name != "seed.zip":
                text = content.decode("utf-8")
                if redact(text) != text:
                    raise ValueError("证据包含凭据或认证字段值，无法安全导出。")
            archive.writestr(name, content)
        if files is not None:
            archive.writestr("SHA256SUMS", "\n".join(manifest) + "\n")
    return output.getvalue()


def export_zip(source, *, verified_bundle=False):
    with TemporaryDirectory(prefix="ka-") as temporary:
        bundle = source if verified_bundle else Path(temporary) / "b"
        if not verified_bundle:
            pack_evidence(source, bundle)
        with expanded_evidence(bundle) as folder:
            verify_evidence(folder)
            return zip_bundle(folder)


def source_files(source):
    names = {"original.py", "candidate.py", "patch.diff", "input-spec.json", "inputs.json", "summary.json", "report.md",
             "profile.json", "selection.json", "review.json", "plan.json", "final-review.json", "freeze.json", "probe.json", "process.json", "deployment.json", "execution.json", "seed.zip", "intake.json"}
    files = [path for path in source.iterdir() if path.name in names or path.match("check-*.json")]
    files.extend((source / "pairs").glob("*.json"))
    for trial in (source / "trials").glob("[0-9][0-9]"):
        files.extend(path for path in trial.iterdir() if path.name in {"candidate.py", "patch.diff", "choice.json", "attempt.json", "feedback.json", "trace.json", "screen.json"}
                     or path.match("check-*.json") or path.match("restart-*.json"))
        files.extend((trial / "pairs").glob("*.json"))
    return files


def export_source_zip(source):
    packed = source / "evidence.zip"
    data = packed.read_bytes() if packed.is_file() else zip_bundle(source, source_files(source))
    with open_source_evidence(io.BytesIO(data)) as (_, proof):
        if packed.is_file() and re.fullmatch("[0-9a-f]{32}", source.name) and proof["run_id"] != source.name:
            raise ValueError("archive belongs to another run")
    return data
