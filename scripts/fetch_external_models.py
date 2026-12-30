#!/usr/bin/env python3
"""
Fetch all 7 permissive-licensed (Apache-2.0 / BSD-3-Clause / MIT) large-scale open-source
industrial showcase models into `data/external_models/` with SHA-256 verification.

These raw third-party models are intentionally NOT committed to the Rustulation git tree;
they are fetched on demand locally or inside the daily scheduled CI/CD showcase workflow
(`.github/workflows/nightly-showcase.yml`).
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "data" / "external_models"

MODELS = [
    {
        "rel_path": "nasa_crm/CRM_box_2nd.bdf",
        "url": "https://raw.githubusercontent.com/smdogroup/tacs/master/examples/crm/CRM_box_2nd.bdf",
        "sha256": "1311b9e2a2e3be8fa1f5db128fd469a766bcad80e46c4005a1aa650d5fdfe3c0",
        "license": "Apache-2.0 (smdogroup/tacs; NASA CRM geometry public domain)",
    },
    {
        "rel_path": "nasa_bwb/bwb_geom.blk",
        "url": "https://raw.githubusercontent.com/SteveDoyle2/pyNastran/main/models/bwb/bwb_geom.blk",
        "sha256": "a5198574bb00694c928e772793e5453d0ea11b65c41be1bce01889d441799640",
        "license": "BSD-3-Clause (SteveDoyle2/pyNastran; NASA N2A BWB)",
    },
    {
        "rel_path": "nasa_isat/ISat_Dploy_Sm.dat",
        "url": "https://raw.githubusercontent.com/SteveDoyle2/pyNastran/main/models/iSat/ISat_Dploy_Sm.dat",
        "sha256": "3026bc7695801020254899f0a7070a26e9d077b3162376cec7be3dd0f62f226a",
        "license": "BSD-3-Clause (SteveDoyle2/pyNastran; NASA iSat)",
    },
    {
        "rel_path": "support_structure/W1000BOstat.dat",
        "url": "https://raw.githubusercontent.com/SteveDoyle2/pyNastran/main/models/support_structure/W1000BOstat.dat",
        "sha256": "cc142fd19d6783deecbe8706a5b80225aacbfe8f6c21c0b7cc4544616335240a",
        "license": "BSD-3-Clause (SteveDoyle2/pyNastran)",
    },
    {
        "rel_path": "wingbox/wingbox_stitched_together-000.bdf",
        "url": "https://raw.githubusercontent.com/SteveDoyle2/pyNastran/main/models/wingbox/wingbox_stitched_together-000.bdf",
        "sha256": "b85394009892c70a49241d5d1832474181ab8b5b17f53c1ffcb2f8ef68cf8d5f",
        "license": "BSD-3-Clause (SteveDoyle2/pyNastran)",
    },
    {
        "rel_path": "nastran_contact/contact.bdf",
        "url": "https://raw.githubusercontent.com/SteveDoyle2/pyNastran/main/models/contact/contact.bdf",
        "sha256": "7aabcee1a48a7aeb3ed2bef95c21e6960fe6fb69bbee9b262cd208292d13f1c7",
        "license": "BSD-3-Clause (SteveDoyle2/pyNastran)",
    },
    {
        "rel_path": "simjeb/bracket_115.obj",
        "url": "https://raw.githubusercontent.com/simjeb/simjeb.github.io/main/data/meshes/115.obj",
        "sha256": "21341ac856d45397498f1ee11780a4960923055a8dea580d5b8953d9a11161d4",
        "license": "MIT (simjeb/simjeb.github.io — MIT/GE SimJEB Jet Engine Bracket)",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    headers = {"User-Agent": "rustulation-fetch-models"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    for m in MODELS:
        dest = OUT_ROOT / m["rel_path"]
        if dest.exists() and sha256_file(dest) == m["sha256"]:
            print(f"[OK cached]  {m['rel_path']} ({m['license']})")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[FETCHING]   {m['rel_path']} <- {m['url']}")
        req = urllib.request.Request(m["url"], headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != m["sha256"]:
            print(
                f"ERROR: SHA-256 mismatch for {m['rel_path']}: expected {m['sha256']}, got {digest}",
                file=sys.stderr,
            )
            return 1
        dest.write_bytes(data)
        print(f"[VERIFIED]   {m['rel_path']} ({len(data)/1024:.1f} KiB, {m['license']})")

    print(f"All {len(MODELS)} permissive-licensed industrial showcase models ready in {OUT_ROOT}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
