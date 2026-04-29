"""Filesystem-backed model registry.

Versioned directory of XGBoost weight files plus an atomic pointer file
(active_version.txt) indicating the live version.
"""

import os
import tempfile
from pathlib import Path
from typing import Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession


class ModelRegistry:
    def __init__(self, registry_path: str) -> None:
        self._path = Path(registry_path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._pointer = self._path / "active_version.txt"

    # ------------------------------------------------------------------
    # Write side
    # ------------------------------------------------------------------

    async def save_version(
        self,
        version: str,
        weights_path: str,
        metrics: dict[str, Any],
        trained_on_count: int,
        synthetic_ratio: float,
        db: Optional[AsyncSession] = None,
    ) -> None:
        """Record version metadata in a side-car JSON file and optionally in DB."""
        import json
        from app.db.models import ModelVersion

        meta = {
            "version": version,
            "weights_path": weights_path,
            "metrics": metrics,
            "trained_on_count": trained_on_count,
            "synthetic_ratio": synthetic_ratio,
        }
        meta_path = self._path / f"{version}.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if db:
            row = ModelVersion(
                version=version,
                weights_path=weights_path,
                metrics=metrics,
                trained_on_count=trained_on_count,
                synthetic_ratio=float(synthetic_ratio),
                is_active=False,
            )
            db.add(row)
            await db.commit()

    async def activate(self, version: str, db: Optional[AsyncSession] = None) -> None:
        """Atomically update active_version.txt and optionally DB to point at *version*."""
        from sqlalchemy import update
        from app.db.models import ModelVersion

        # Verify version exists before activating
        meta_path = self._path / f"{version}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No metadata for version {version!r}")

        # Update DB first if session provided
        if db:
            from app.db.repositories.cache import CacheRepository
            
            try:
                old_version = self.get_active_version()
                await CacheRepository(db).invalidate_by_model_version(old_version)
            except FileNotFoundError:
                pass

            # Atomic flip in one transaction
            await db.execute(update(ModelVersion).values(is_active=False))
            await db.execute(
                update(ModelVersion)
                .where(ModelVersion.version == version)
                .values(is_active=True)
            )
            await db.commit()

        # Write to temp file in same dir, then rename (atomic on POSIX; best-effort on Windows)
        fd, tmp = tempfile.mkstemp(dir=self._path, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(version)
            os.replace(tmp, self._pointer)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------
    # Read side
    # ------------------------------------------------------------------

    def get_active_version(self) -> str:
        """Return the version string of the currently active model."""
        if not self._pointer.exists():
            raise FileNotFoundError("No active model version set.")
        return self._pointer.read_text(encoding="utf-8").strip()

    def get_active_path(self) -> str:
        """Return the filesystem path of the currently active weights file."""
        import json

        version = self.get_active_version()
        meta_path = self._path / f"{version}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file missing for version {version!r}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta["weights_path"]

    def get_version_meta(self, version: str) -> dict[str, Any]:
        """Return the full metadata dict for *version*."""
        import json

        meta_path = self._path / f"{version}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No metadata for version {version!r}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def get_active_meta(self) -> dict[str, Any]:
        """Return metadata for the currently active version."""
        return self.get_version_meta(self.get_active_version())

    def update_version_metrics(self, version: str, extra: dict[str, Any]) -> None:
        """Merge *extra* keys into the metrics dict of an existing version JSON."""
        import json

        meta = self.get_version_meta(version)
        meta.setdefault("metrics", {}).update(extra)
        meta_path = self._path / f"{version}.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def list_versions(self) -> list[dict[str, Any]]:
        """Return metadata for all saved versions, newest first."""
        import json

        versions = []
        for f in sorted(self._path.glob("*.json"), reverse=True):
            try:
                versions.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
        return versions
