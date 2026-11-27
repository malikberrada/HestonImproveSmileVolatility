"""Rebuild the portable archive from the extracted directory using the Python standard library."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "HestonImproveSmileVolatility-source.zip")
    args = parser.parse_args()
    manifest_path = ROOT / "SHA256SUMS"
    names = sorted(
        line.split("  ", 1)[1] for line in manifest_path.read_text(encoding="utf-8").splitlines()
    )
    payload = {name: (ROOT / name).read_bytes() for name in names}
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in payload.items()
    )
    payload["SHA256SUMS"] = manifest.encode("utf-8")
    if manifest != manifest_path.read_text(encoding="utf-8"):
        raise ValueError("le contenu extrait diffère du manifeste SHA256SUMS")
    with ZipFile(args.out, "x", compression=ZIP_DEFLATED, compresslevel=9) as output:
        for name, data in sorted(payload.items()):
            info = ZipInfo(name, (2026, 11, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(
        f"{args.out} | {args.out.stat().st_size} octets | sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
