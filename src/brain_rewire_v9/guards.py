from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

FORBIDDEN_PHASE2_COHORTS: frozenset[str] = frozenset({"ds008174", "ds003823", "ds009133"})
LEAKED_MSC_CAST_SUBJECTS: frozenset[str] = frozenset({"sub-MSC02", "sub-MSC06", "MSC02", "MSC06"})

V9_CORE_LOCKED_FILES: tuple[str, ...] = (
    "src/brain_rewire_v9/__init__.py",
    "src/brain_rewire_v9/guards.py",
    "src/brain_rewire_v9/lyapunov.py",
    "src/brain_rewire_v9/operator.py",
    "src/brain_rewire_v9/baselines.py",
    "src/brain_rewire_v9/eeg_adapter.py",
    "src/brain_rewire_v9/cohorts.py",
    "src/brain_rewire_v9/inversion.py",
    "src/brain_rewire_v9/experiments/__init__.py",
    "src/brain_rewire_v9/experiments/gate_a.py",
    "src/brain_rewire_v9/experiments/phase1_loop.py",
    "src/brain_rewire_v9/experiments/phase2_external.py",
    "results/v9_freeze/v9_locked_params.json",
)

ZENODO_DOI_PATTERN = re.compile(r"^10\.5281/zenodo\.\d+$")
OSF_DOI_PATTERN = re.compile(r"^10\.17605/OSF\.IO/[A-Za-z0-9]+$")
DOI_PATTERN = re.compile(r"^(?:10\.5281/zenodo\.\d+|10\.17605/OSF\.IO/[A-Za-z0-9]+)$")

_FREEZE_TABLE_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|$")
_FROZEN_UTC_RE = re.compile(r"^\-\s+\*\*Frozen UTC:\*\*\s+`([^`]+)`\s*$")
_GIT_COMMIT_RE = re.compile(r"^\-\s+\*\*Git Commit \(`HEAD`\):\*\*\s+`([^`]+)`\s*$")


class ExternalFirewallError(RuntimeError):
    pass


class SubjectLeakageError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_prereg_doi(doi: str | None) -> bool:
    if not doi or not isinstance(doi, str):
        return False
    s = doi.strip()
    return bool(ZENODO_DOI_PATTERN.match(s) or OSF_DOI_PATTERN.match(s))


def assert_not_external_cohort(identifier: str | Path) -> None:
    s = str(identifier).lower()
    for ds in FORBIDDEN_PHASE2_COHORTS:
        if ds in s:
            raise ExternalFirewallError(
                f"HARD EXTERNAL FIREWALL BLOCK: '{identifier}' references untouched Phase II cohort '{ds}'. "
                "Phase II cohorts may ONLY be accessed via `phase2_external --confirm-public-prereg-doi <DOI>` "
                "after `FREEZE_LOG_V9.md` SHA-256 verification."
            )


def assert_no_leaked_msc_subjects(subjects: Iterable[str]) -> None:
    bad = [s for s in subjects if str(s) in LEAKED_MSC_CAST_SUBJECTS]
    if bad:
        raise SubjectLeakageError(f"Mandatory Patch-3 violation: leaked MSC/Cast subjects detected: {bad}")


def parse_freeze_log_v9(freeze_md: Path) -> dict[str, Any]:
    text = freeze_md.read_text(encoding="utf-8")
    digests: dict[str, str] = {}
    frozen_utc = ""
    git_commit = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_row = _FREEZE_TABLE_ROW_RE.match(line)
        if m_row:
            digests[m_row.group(1)] = m_row.group(2)
            continue
        m_utc = _FROZEN_UTC_RE.match(line)
        if m_utc:
            frozen_utc = m_utc.group(1)
            continue
        m_git = _GIT_COMMIT_RE.match(line)
        if m_git:
            git_commit = m_git.group(1)
    return {
        "frozen_utc": frozen_utc,
        "git_commit": git_commit,
        "locked_file_sha256": digests,
    }


def seal_v9_freeze(
    repo_root: Path,
    locked_params: dict[str, Any],
    summary_metrics: dict[str, Any],
    git_commit: str = "UNCOMMITTED",
    pytest_summary: str = "",
    determinism_checksum: str = "",
    freeze_log_rel: str = "FREEZE_LOG_V9.md",
    locked_files: tuple[str, ...] = V9_CORE_LOCKED_FILES,
) -> dict[str, Any]:
    digests: dict[str, str] = {}
    for rel in locked_files:
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Cannot seal V9 freeze: missing locked file {fp}")
        digests[rel] = sha256_file(fp)

    utc_now = datetime.now(timezone.utc).isoformat()
    lines = [
        "# FREEZE LOG — Brain Rewire V9 (`LYCAST v9.0`)",
        "",
        f"- **Frozen UTC:** `{utc_now}`",
        f"- **Git Commit (`HEAD`):** `{git_commit}`",
        "- **Branch:** `v9-universal`",
        "- **Tag:** `v9.0-prereg-freeze`",
        "- **Phase II Firewall Status:** SEALED (requires `--confirm-public-prereg-doi <DOI>` matching Zenodo/OSF regex + 100% SHA-256 match to this file)",
    ]
    if pytest_summary:
        lines.append(f"- **Test Suite Verification:** `{pytest_summary}`")
    if determinism_checksum:
        lines.append(f"- **0.0 ULP Determinism Checksum:** `{determinism_checksum}`")

    lines += [
        "",
        f"## Cryptographic SHA-256 Digests ({len(digests)} Locked Core Modules & Parameter Lock)",
        "",
        "| File | SHA-256 Digest |",
        "| :--- | :--- |",
    ]
    for rel, dig in digests.items():
        lines.append(f"| `{rel}` | `{dig}` |")

    lines += [
        "",
        "## Phase I Gate Summary (Disclosed Pre-Freeze)",
        "",
        "```json",
        json.dumps(summary_metrics, indent=2),
        "```",
        "",
        "## Locked V9 Parameters & Config Summary",
        "",
        "```json",
        json.dumps(
            {
                k: v
                for k, v in locked_params.items()
                if k not in ("normative_reference",)
            },
            indent=2,
        ),
        "```",
    ]
    (repo_root / freeze_log_rel).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "version": "LYCAST v9.0",
        "frozen_utc": utc_now,
        "git_commit": git_commit,
        "locked_file_sha256": digests,
        "locked_params": locked_params,
        "phase1_gate_summary": summary_metrics,
        "pytest_summary": pytest_summary,
        "determinism_checksum": determinism_checksum,
    }


def assert_phase2_authorized(
    repo_root: Path,
    confirm_public_prereg_doi: str | None,
    freeze_log_rel: str = "FREEZE_LOG_V9.md",
    locked_params_rel: str = "results/v9_freeze/v9_locked_params.json",
    require_all_core_files: bool = True,
) -> dict[str, Any]:
    if not is_valid_prereg_doi(confirm_public_prereg_doi):
        raise ExternalFirewallError(
            "Phase II BLOCKED: must supply a valid public Zenodo (`^10\\.5281/zenodo\\.\\d+$`) or "
            "OSF (`^10\\.17605/OSF\\.IO/[A-Za-z0-9]+$`) pre-registration DOI via "
            "`--confirm-public-prereg-doi <DOI>`."
        )
    assert confirm_public_prereg_doi is not None
    freeze_md = repo_root / freeze_log_rel
    if not freeze_md.exists():
        raise ExternalFirewallError(
            f"Phase II BLOCKED: V9 freeze log missing (`{freeze_md}`). "
            "Seal `FREEZE_LOG_V9.md` before Phase II execution."
        )

    parsed = parse_freeze_log_v9(freeze_md)
    digests: dict[str, str] = parsed["locked_file_sha256"]
    if not digests:
        raise ExternalFirewallError(
            f"Phase II BLOCKED: no SHA-256 digest entries found in `{freeze_md}`."
        )

    if require_all_core_files:
        missing_entries = [rel for rel in V9_CORE_LOCKED_FILES if rel not in digests]
        if missing_entries:
            raise ExternalFirewallError(
                f"Phase II BLOCKED: `{freeze_md}` is missing required core locked entries: {missing_entries}"
            )

    for rel, exp in digests.items():
        fp = repo_root / rel
        if not fp.exists():
            raise ExternalFirewallError(f"Phase II BLOCKED: locked file missing on disk: `{rel}`")
        got = sha256_file(fp)
        if got != exp:
            raise ExternalFirewallError(
                f"Phase II BLOCKED: SHA-256 mismatch on locked file `{rel}` "
                f"(expected {exp[:12]}..., got {got[:12]}...)."
            )

    lp_path = repo_root / locked_params_rel
    if not lp_path.exists():
        raise ExternalFirewallError(f"Phase II BLOCKED: locked parameter file missing: `{lp_path}`")
    locked_params = json.loads(lp_path.read_text(encoding="utf-8"))

    return {
        "doi": confirm_public_prereg_doi.strip(),
        "frozen_utc": parsed["frozen_utc"],
        "git_commit": parsed["git_commit"],
        "locked_file_sha256": digests,
        "locked_params": locked_params,
    }
