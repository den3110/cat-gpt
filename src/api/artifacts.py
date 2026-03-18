"""
Artifact persistence for chat completions.
"""

from __future__ import annotations

import csv
import json
import mimetypes
import re
import shutil
import time
from io import StringIO
from pathlib import Path
from typing import Any

from src.api.artifact_schemas import ArtifactManifestResponse, ArtifactObject
from src.config import Config
from src.log import setup_logging

log = setup_logging("artifacts")


def _artifacts_root() -> Path:
    Config.ensure_dirs()
    root = Config.ARTIFACTS_DIR / "completions"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _normalize_completion_id(completion_id: str) -> str:
    value = str(completion_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{8,128}", value):
        raise ValueError("invalid completion_id")
    return value


def _completion_dir(completion_id: str) -> Path:
    return _artifacts_root() / _normalize_completion_id(completion_id)


def _manifest_path(completion_id: str) -> Path:
    return _completion_dir(completion_id) / "manifest.json"


def _strip_markdown_wrapper(text: str) -> str:
    raw = str(text or "").strip()
    fenced = re.match(r"^```(?:json|csv|text)?\s*([\s\S]*?)```$", raw, re.IGNORECASE)
    return fenced.group(1).strip() if fenced else raw


def _parse_json_loose(text: str) -> Any | None:
    raw = _strip_markdown_wrapper(text)
    if not raw:
        return None

    for candidate in (raw,):
        try:
            return json.loads(candidate)
        except Exception:
            pass

    object_match = re.search(r"(\{[\s\S]*\})", raw)
    if object_match:
        try:
            return json.loads(object_match.group(1))
        except Exception:
            pass

    array_match = re.search(r"(\[[\s\S]*\])", raw)
    if array_match:
        try:
            return json.loads(array_match.group(1))
        except Exception:
            pass

    return None


def _detect_csv_delimiter(sample_lines: list[str]) -> str:
    candidates = [",", "\t", ";", "|"]
    best = ","
    best_score = -1
    for delimiter in candidates:
        counts = [line.count(delimiter) for line in sample_lines]
        if not counts or min(counts) <= 0:
            continue
        if len(set(counts)) > 2:
            continue
        score = sum(counts)
        if score > best_score:
            best = delimiter
            best_score = score
    return best


def _parse_csv_loose(text: str) -> str | None:
    raw = _strip_markdown_wrapper(text)
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    delimiter = _detect_csv_delimiter(lines[:5])
    try:
        rows = list(csv.reader(StringIO(raw), delimiter=delimiter))
    except Exception:
        return None

    rows = [row for row in rows if any(str(cell).strip() for cell in row)]
    if len(rows) < 2:
        return None

    width = len(rows[0])
    if width < 2:
        return None

    if any(len(row) != width for row in rows[1:]):
        return None

    buffer = StringIO()
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue().strip()


def _artifact_download_path(completion_id: str, key: str) -> str:
    return f"/artifacts/completions/{completion_id}/{key}"


def _public_artifact(entry: dict[str, Any]) -> ArtifactObject:
    return ArtifactObject(
        key=entry["key"],
        kind=entry["kind"],
        filename=entry["filename"],
        mime_type=entry["mime_type"],
        size_bytes=int(entry.get("size_bytes", 0) or 0),
        download_path=entry["download_path"],
    )


def _build_manifest_response(data: dict[str, Any]) -> ArtifactManifestResponse:
    return ArtifactManifestResponse(
        completion_id=data["completion_id"],
        model=data["model"],
        created_at=int(data["created_at"]),
        artifacts=[_public_artifact(entry) for entry in data.get("artifacts", [])],
    )


def _write_text_artifact(
    completion_id: str,
    key: str,
    filename: str,
    content: str,
    mime_type: str,
    kind: str,
) -> dict[str, Any]:
    target = _completion_dir(completion_id) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {
        "key": key,
        "kind": kind,
        "filename": filename,
        "mime_type": mime_type,
        "size_bytes": target.stat().st_size,
        "download_path": _artifact_download_path(completion_id, key),
        "storage_path": str(target.resolve()),
    }


def _validate_storage_path(path_text: str) -> Path:
    path = Path(path_text).resolve(strict=False)
    allowed_roots = [
        Config.ARTIFACTS_DIR.resolve(strict=False),
        Config.IMAGES_DIR.resolve(strict=False),
    ]
    for root in allowed_roots:
        try:
            path.relative_to(root)
            return path
        except Exception:
            continue
    raise ValueError("artifact path escapes managed roots")


def cleanup_expired_artifacts() -> None:
    root = _artifacts_root()
    ttl_seconds = max(0, int(Config.ARTIFACT_TTL_HOURS or 0)) * 3600
    if ttl_seconds <= 0:
        return

    now = int(time.time())
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        created_at = int(entry.stat().st_mtime)
        if manifest_path.exists():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                created_at = int(data.get("created_at", created_at))
            except Exception:
                pass
        if now - created_at <= ttl_seconds:
            continue
        try:
            shutil.rmtree(entry, ignore_errors=True)
        except Exception as exc:
            log.warning(f"Failed to cleanup artifact dir {entry}: {exc}")


def persist_completion_artifacts(
    completion_id: str,
    model: str,
    response_text: str,
    images: list[Any] | None = None,
) -> ArtifactManifestResponse:
    cleanup_expired_artifacts()
    completion_id = _normalize_completion_id(completion_id)
    created_at = int(time.time())
    directory = _completion_dir(completion_id)
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)

    raw_text = str(response_text or "").strip()
    artifacts: list[dict[str, Any]] = []
    artifacts.append(
        _write_text_artifact(
            completion_id=completion_id,
            key="raw_text",
            filename="raw_text.txt",
            content=raw_text,
            mime_type="text/plain; charset=utf-8",
            kind="text",
        )
    )

    parsed_json = _parse_json_loose(raw_text)
    if parsed_json is not None:
        artifacts.append(
            _write_text_artifact(
                completion_id=completion_id,
                key="parsed_json",
                filename="parsed_json.json",
                content=json.dumps(parsed_json, ensure_ascii=False, indent=2),
                mime_type="application/json; charset=utf-8",
                kind="json",
            )
        )

    parsed_csv = _parse_csv_loose(raw_text)
    if parsed_csv:
        artifacts.append(
            _write_text_artifact(
                completion_id=completion_id,
                key="parsed_csv",
                filename="parsed_csv.csv",
                content=parsed_csv,
                mime_type="text/csv; charset=utf-8",
                kind="csv",
            )
        )

    for index, image in enumerate(images or [], start=1):
        local_path = str(getattr(image, "local_path", "") or "").strip()
        if not local_path:
            continue
        try:
            image_path = _validate_storage_path(local_path)
        except ValueError:
            continue
        if not image_path.exists() or not image_path.is_file():
            continue
        mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        artifacts.append(
            {
                "key": f"image_{index}",
                "kind": "image",
                "filename": image_path.name,
                "mime_type": mime_type,
                "size_bytes": image_path.stat().st_size,
                "download_path": _artifact_download_path(completion_id, f"image_{index}"),
                "storage_path": str(image_path.resolve()),
            }
        )

    data = {
        "completion_id": completion_id,
        "model": str(model or "").strip() or "catgpt-browser",
        "created_at": created_at,
        "artifacts": artifacts,
    }
    _manifest_path(completion_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return _build_manifest_response(data)


def load_completion_manifest(completion_id: str) -> dict[str, Any]:
    cleanup_expired_artifacts()
    path = _manifest_path(completion_id)
    if not path.exists():
        raise FileNotFoundError("artifact manifest not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def get_completion_manifest_response(completion_id: str) -> ArtifactManifestResponse:
    return _build_manifest_response(load_completion_manifest(completion_id))


def resolve_completion_artifact(completion_id: str, artifact_key: str) -> dict[str, Any]:
    manifest = load_completion_manifest(completion_id)
    key = str(artifact_key or "").strip()
    for artifact in manifest.get("artifacts", []):
        if artifact.get("key") != key:
            continue
        storage_path = _validate_storage_path(artifact.get("storage_path", ""))
        if not storage_path.exists() or not storage_path.is_file():
            raise FileNotFoundError("artifact file not found")
        resolved = dict(artifact)
        resolved["storage_path"] = str(storage_path)
        return resolved
    raise FileNotFoundError("artifact key not found")
