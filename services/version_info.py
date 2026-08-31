"""Safe, best-effort runtime version information."""

import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


BOT_SEMANTIC_VERSION = "0.14.0"


@dataclass(frozen=True, slots=True)
class VersionInfo:
    bot_version: str
    git_commit: str
    build_timestamp_utc: str | None
    python_version: str
    platform_name: str
    config_schema_version: int
    usage_db_schema_version: int
    text_model: str
    vision_model: str
    uptime_seconds: int


class VersionInfoService:
    """Read non-secret process metadata without making a network call."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._project_root = project_root or Path(__file__).resolve().parents[1]

    def get(
        self,
        *,
        config_schema_version: int,
        usage_db_schema_version: int,
        text_model: str,
        vision_model: str,
        started_at_utc: datetime,
    ) -> VersionInfo:
        uptime = max(0, int((datetime.now(timezone.utc) - started_at_utc).total_seconds()))
        return VersionInfo(
            bot_version=BOT_SEMANTIC_VERSION,
            git_commit=self._git_short_hash(),
            build_timestamp_utc=None,
            python_version=sys.version.split()[0],
            platform_name=platform.system() or "unavailable",
            config_schema_version=config_schema_version,
            usage_db_schema_version=usage_db_schema_version,
            text_model=text_model,
            vision_model=vision_model,
            uptime_seconds=uptime,
        )

    def _git_short_hash(self) -> str:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=self._project_root,
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return "unavailable"
        value = completed.stdout.strip()
        return value if completed.returncode == 0 and value else "unavailable"
