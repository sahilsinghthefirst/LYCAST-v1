from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = REPO_ROOT / "zenodo_upload_v9"
ZIP_NAME = "LYCAST_v9.0_prereg_code_bundle.zip"

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", "data", "data_v9_external"}
EXCLUDED_EXTS = {".pyc", ".pyo", ".nii", ".gz", ".npz", ".npy", ".pt", ".pth", ".edf", ".bdf", ".set", ".eeg", ".vhdr"}
FORBIDDEN_SUBSTRINGS = ("C:\\Users\\", "C:/Users/", "/Users/gensa", "gensa\\")


def _iter_bundle_files() -> list[Path]:
    files: list[Path] = []
    for rel in ("pyproject.toml", "README.md", "FREEZE_LOG_V9.md", "PREREGISTRATION_V9_PUBLIC.md"):
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Required bundle file missing: {p}")
        files.append(p)

    for rel in ("results/v9_freeze/v9_locked_params.json", "results/v9_freeze/bound_profile_diagnostic.json"):
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Required freeze artifact missing: {p}")
        files.append(p)

    for root_name in ("src", "tests"):
        root_dir = REPO_ROOT / root_name
        for p in sorted(root_dir.rglob("*")):
            if p.is_dir():
                continue
            if any(part in EXCLUDED_DIR_NAMES for part in p.parts):
                continue
            if p.suffix.lower() in EXCLUDED_EXTS:
                continue
            files.append(p)

    return sorted(set(files), key=lambda fp: fp.relative_to(REPO_ROOT).as_posix())


def _audit_no_personal_paths(files: list[Path]) -> None:
    for fp in files:
        if fp.suffix.lower() in (".py", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"):
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in text:
                    raise RuntimeError(
                        f"Personal absolute path token `{bad}` detected in `{fp.relative_to(REPO_ROOT)}`! "
                        "Remove personal paths before building Zenodo upload bundle."
                    )


def main() -> None:
    files = _iter_bundle_files()
    _audit_no_personal_paths(files)

    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(REPO_ROOT / "PREREGISTRATION_V9_PUBLIC.md", UPLOAD_DIR / "PREREGISTRATION_V9_PUBLIC.md")
    shutil.copy2(REPO_ROOT / "FREEZE_LOG_V9.md", UPLOAD_DIR / "FREEZE_LOG_V9.md")

    zip_path = UPLOAD_DIR / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fp in files:
            arcname = f"LYCAST_v9.0_prereg/{fp.relative_to(REPO_ROOT).as_posix()}"
            zf.write(fp, arcname=arcname)

    produced = sorted(p.name for p in UPLOAD_DIR.iterdir())
    expected = sorted(["PREREGISTRATION_V9_PUBLIC.md", "FREEZE_LOG_V9.md", ZIP_NAME])
    assert produced == expected, f"Expected exact 3 files {expected}, got {produced}"

    print(f"[Zenodo Bundle] Ready at {UPLOAD_DIR}")
    for name in expected:
        p = UPLOAD_DIR / name
        print(f"  - {name:40s} {p.stat().st_size:>10,d} bytes ({p.stat().st_size / 1024.0:.1f} KiB)")
    print(f"  - Zip entries: {len(files)} clean files (zero raw data, zero caches, zero personal paths)")


if __name__ == "__main__":
    main()
