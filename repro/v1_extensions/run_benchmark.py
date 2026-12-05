"""Orchestrate selected experiments and publish an auditable result bundle."""
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import platform
import traceback

def run(output, jpeg_dir=None, annotation_dir=None, equal=True, observer=True, cid=None, cache=None):
    from equal_images import main as compare
    from framed_observer import main as observe
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    status = {
        "frozen_commit": "52e2d5da0fb6547f449b5a2f15a07389bd10f572",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "cryptography", "Pillow", "reedsolo")},
    }
    def run_observer():
        if not jpeg_dir:
            raise FileNotFoundError("Indiquer le dossier JPEGImages dans les paramètres du notebook.")
        return observe(jpeg_dir, annotation_dir, output/"framed_observer")

    for name, enabled, operation in (
        ("equal_images", equal, lambda: compare(output/"equal_images", cid, cache)),
        ("framed_observer", observer, run_observer),
    ):
        if not enabled:
            status[name] = {"status": "SKIPPED"}
            continue
        try:
            status[name] = {"status": "COMPUTED", **operation()}
        except Exception as exc:
            status[name] = {"status": "BLOCKED", "error": str(exc)}
            (output/(name+"_diagnostic.txt")).write_text(traceback.format_exc())
            print(name, status[name], flush=True)
    write_status(output, status)
    return status

def write_status(output, status):
    (output/"EXECUTION.json").write_text(json.dumps(status, indent=2, ensure_ascii=False)+"\n")

def pack(output, zip_path):
    tree = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = []
    for p in tree:
        with p.open("rb") as f:
            lines.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {p.relative_to(output)}")
    (output/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n")
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
        for p in [*tree, output/"SHA256SUMS.txt"]:
            z.write(p, p.relative_to(output))
    with ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP corrompu.")
    return zip_path


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    cli.add_argument("--jpeg-dir", type=Path, help="Original VOC 2012 JPEGImages")
    cli.add_argument("--annotations-dir", type=Path, help="Optional VOC annotations cross-check")
    cli.add_argument("--cid", type=Path, help="Optional frozen GUO_CID_L8.zip")
    cli.add_argument("--pzm-cache", type=Path, help="Optional frozen PZM descriptor cache")
    cli.add_argument("--only", choices=("equal", "observer", "both"), default="both")
    args = cli.parse_args()
    summary = run(args.out, args.jpeg_dir, args.annotations_dir, equal=args.only != "observer",
                  observer=args.only != "equal", cid=args.cid, cache=args.pzm_cache)
    archive = args.out.with_suffix(".zip")
    if archive.exists():
        raise FileExistsError(archive)
    print(pack(args.out, archive))
    if any(summary[k]["status"] == "BLOCKED" for k in ("equal_images", "framed_observer")):
        raise SystemExit(1)
