"""Check published DormBench tables offline in an isolated working directory."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CHECKS = {
    "Benchmark/check_benchmark.py": (),
    "Thresholds/check_selection.py": (),
    "Thresholds/check.py": (),
    "Transfer/check.py": (),
    "Code/check_families.py": (),
    "Spatial/check.py": ("workbook",),
    "Harmonized/check_harmonized.py": ("workbook",),
    "Matched/check_matched.py": ("workbook",),
    "Edinburgh/check.py": ("workbook",),
    "Upper_tail/check_upper.py": ("workbook",),
    "Cohorts/check_cohorts.py": ("workbook",),
    "Survival/check_survival.py": ("workbook",),
    "Bulk/check_bulk.py": ("workbook",),
    "Cutoffs/check_decisions.py": (),
    "Code/check_appendix.py": ("workbook",),
    "Example/example.py": ("--check",),
    "Code/check_sensitivity.py": (),
    "Code/check_results.py": ("workbook", "out"),
    "Code/check_extensions.py": ("workbook", "out"),
    "Code/check_recovery.py": ("workbook",),
}


def stage(source, work):
    """Copy the data needed by the scripts without importing code from the archive."""
    manifest = source / "SHA256SUMS"
    if not manifest.is_file():
        raise SystemExit("Select the extracted analysis folder containing SHA256SUMS.")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (source / name).resolve()
        if source not in path.parents or not path.is_file():
            raise SystemExit(f"Invalid or missing analysis input: {name}")
        relative = path.relative_to(source)
        if relative.parts[0] in {"Checks", "Example"} or ("Phases" in relative.parts and path.name!="frozen_atlases.json"):
            continue
        if path.suffix.lower() not in {".csv", ".tsv", ".gz", ".json", ".xlsx", ".png"}:
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Input checksum mismatch: {name}")
        target = work / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
    for path in HERE.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".R", ".tsv"}:
            continue
        target = work / path.relative_to(HERE)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Extracted DormBench_Analysis folder")
    parser.add_argument("workbook", type=Path, help="Supplementary tables in XLSX format")
    parser.add_argument("out", type=Path, help="New directory for reports and logs")
    args = parser.parse_args()
    source, book, out = (p.resolve() for p in (args.analysis, args.workbook, args.out))
    if not book.is_file() or not source.is_dir():
        parser.error("Check the paths to the analysis folder and workbook.")
    if out.exists() or any(p in out.parents for p in (source, HERE)):
        parser.error("Choose a new output directory outside the pipeline and input folders.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="0")
    with tempfile.TemporaryDirectory(prefix="dormbench-") as tmp:
        work = Path(tmp)
        stage(source, work)
        out.mkdir(parents=True)
        values = {"workbook": str(book), "out": str(out)}
        for script, keys in CHECKS.items():
            print(f"Checking {script}", flush=True)
            command = [sys.executable, "-B", "-X", "utf8", script]
            command.extend(values.get(key, key) for key in keys)
            log = out / ("spatial.log" if script == "Spatial/check.py" else script.split("/")[0]+"_verify.log" if script in ("Thresholds/check.py","Transfer/check.py") else Path(script).stem + ".log")
            with log.open("wb") as stream:
                result = subprocess.run(command, cwd=work, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Check failed. See {log}")
    report = {
        "workbook_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "analysis_manifest_sha256": hashlib.sha256((source / "SHA256SUMS").read_bytes()).hexdigest(),
        "checks_passed": list(CHECKS),
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Passed all {len(CHECKS)} checks. Reports saved in {out}")


if __name__ == "__main__":
    main()
