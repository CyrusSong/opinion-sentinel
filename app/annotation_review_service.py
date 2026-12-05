import hashlib
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.annotation_review import (
    agreement_report,
    build_dataset,
    load_annotation_tasks,
    validate_arbitration,
    write_jsonl,
)


class AnnotationReviewService:
    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._annotation_root = project_root / "annotation"
        self._tasks_path = self._annotation_root / "sample_tasks.jsonl"
        self._arbitrations_path = self._annotation_root / "arbitration_decisions.jsonl"
        self._versions_root = self._annotation_root / "versions"
        self._lock = threading.Lock()

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes() if path.exists() else b"").hexdigest()

    def _load_tasks(self) -> list[dict[str, Any]]:
        return load_annotation_tasks(self._tasks_path)

    def _load_arbitrations(
        self,
        tasks: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._arbitrations_path.exists():
            return []
        tasks_by_id = {task["sample_id"]: task for task in tasks or self._load_tasks()}
        records = [
            json.loads(line)
            for line in self._arbitrations_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        for record in records:
            task = tasks_by_id.get(record.get("sample_id"))
            if task is None:
                raise ValueError(f"Unknown arbitration sample: {record.get('sample_id')}")
            validate_arbitration(task, record)
        return records

    def get_agreement(self) -> dict[str, Any]:
        return agreement_report(self._load_tasks())

    def get_review_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = self._load_tasks()
            arbitrations = self._load_arbitrations(tasks)
            return build_dataset(tasks, arbitrations=arbitrations)["needs_review"]

    def list_arbitrations(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._load_arbitrations()

    def arbitrate(
        self,
        *,
        sample_id: str,
        arbitrator: str,
        decision: str,
        sentiment: str | None,
        aspect_sentiments: list[dict[str, Any]],
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            tasks = self._load_tasks()
            tasks_by_id = {task["sample_id"]: task for task in tasks}
            task = tasks_by_id.get(sample_id)
            if task is None:
                raise ValueError(f"Unknown annotation sample: {sample_id}")
            original_conflicts = build_dataset(tasks)["needs_review"]
            if sample_id not in {item["sample_id"] for item in original_conflicts}:
                raise ValueError("Only conflicted or explicitly flagged samples need arbitration")
            record = {
                "arbitration_id": f"ARB-{uuid4().hex}",
                "sample_id": sample_id,
                "arbitrator": arbitrator.strip(),
                "decision": decision,
                "sentiment": sentiment,
                "aspect_sentiments": aspect_sentiments,
                "note": note.strip(),
                "created_at": datetime.now(UTC).isoformat(),
            }
            validate_arbitration(task, record)
            self._arbitrations_path.parent.mkdir(parents=True, exist_ok=True)
            with self._arbitrations_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            remaining = build_dataset(
                tasks,
                arbitrations=self._load_arbitrations(tasks),
            )["needs_review"]
            return {**record, "remaining_review_count": len(remaining)}

    @staticmethod
    def _write_outputs(directory: Path, result: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "agreement.json").write_text(
            json.dumps(result["agreement"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_jsonl(directory / "resolved.jsonl", result["resolved_samples"])
        write_jsonl(directory / "needs_review.jsonl", result["needs_review"])
        for name, samples in result["splits"].items():
            write_jsonl(directory / f"{name}.jsonl", samples)

    def _list_versions_unlocked(self) -> list[dict[str, Any]]:
        if not self._versions_root.exists():
            return []
        versions = []
        for directory in sorted(self._versions_root.iterdir()):
            manifest_path = directory / "manifest.json"
            if directory.is_dir() and manifest_path.exists():
                versions.append(json.loads(manifest_path.read_text(encoding="utf-8")))
        return versions

    def list_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._list_versions_unlocked()

    def get_version(self, version: str) -> dict[str, Any]:
        if not re.fullmatch(r"v\d{4}", version):
            raise ValueError("Version must use the form v0001")
        with self._lock:
            manifest_path = self._versions_root / version / "manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(f"Dataset version not found: {version}")
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    def build(self, seed: int = 42) -> dict[str, Any]:
        tasks = self._load_tasks()
        arbitrations = self._load_arbitrations(tasks)
        sources = {
            "tasks": "annotation/sample_tasks.jsonl",
            "tasks_sha256": self._sha256(self._tasks_path),
            "arbitrations": "annotation/arbitration_decisions.jsonl",
            "arbitrations_sha256": self._sha256(self._arbitrations_path),
        }
        return self.build_from_data(tasks, arbitrations, seed=seed, sources=sources)

    def build_from_data(
        self,
        tasks: list[dict[str, Any]],
        arbitrations: list[dict[str, Any]],
        *,
        seed: int,
        sources: dict[str, str],
    ) -> dict[str, Any]:
        with self._lock:
            result = build_dataset(tasks, seed=seed, arbitrations=arbitrations)
            previous_versions = self._list_versions_unlocked()
            version_number = len(previous_versions) + 1
            version = f"v{version_number:04d}"
            version_path = self._versions_root / version
            version_path.mkdir(parents=True, exist_ok=False)
            self._write_outputs(version_path, result)
            write_jsonl(version_path / "tasks_snapshot.jsonl", tasks)
            write_jsonl(version_path / "arbitrations_snapshot.jsonl", arbitrations)
            split_counts = {
                name: len(samples) for name, samples in result["splits"].items()
            }
            manifest = {
                "version": version,
                "parent_version": (
                    previous_versions[-1]["version"] if previous_versions else None
                ),
                "created_at": datetime.now(UTC).isoformat(),
                "seed": seed,
                "sources": sources,
                "sample_count": len(tasks),
                "arbitration_record_count": len(arbitrations),
                "resolved_count": len(result["resolved_samples"]),
                "agreed_count": sum(
                    sample["resolution_status"] == "AGREED"
                    for sample in result["resolved_samples"]
                ),
                "arbitrated_count": result["arbitrated_count"],
                "needs_review_count": len(result["needs_review"]),
                "split_counts": split_counts,
                "files": {
                    path.name: self._sha256(path)
                    for path in sorted(version_path.iterdir())
                    if path.is_file()
                },
            }
            (version_path / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            latest_path = self._annotation_root / "dataset"
            self._write_outputs(latest_path, result)
            write_jsonl(latest_path / "tasks_snapshot.jsonl", tasks)
            write_jsonl(latest_path / "arbitrations_snapshot.jsonl", arbitrations)
            (latest_path / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            index = {
                "latest_version": version,
                "versions": [*previous_versions, manifest],
            }
            self._versions_root.mkdir(parents=True, exist_ok=True)
            (self._versions_root / "index.json").write_text(
                json.dumps(index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            report_path = self._annotation_root / "reports" / "agreement.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(result["agreement"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return {
                "agreement": result["agreement"],
                "version": version,
                "version_path": str(version_path),
                "resolved_count": len(result["resolved_samples"]),
                "agreed_count": manifest["agreed_count"],
                "arbitrated_count": result["arbitrated_count"],
                "needs_review_count": len(result["needs_review"]),
                "split_counts": split_counts,
                "seed": seed,
                "report_path": str(report_path),
                "manifest": manifest,
            }
