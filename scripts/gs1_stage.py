"""Verify only unedited ALTER gs1 inputs and practice plan, without running the task."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

from fetch_alter_assets import fetch, release, root, tree

stage = root / "gs1"
source = stage / "release"
runtime = stage / "runtime"
adapter = Path("adapters/gs1/lora_s1000")
plan = "plans/t2gs1_practice.json"


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4194304), b""):
            h.update(chunk)
        return h.hexdigest()


def main():
    entries = [x for x in tree("lzrbit/ALTER", release, "datasets")
               if x["path"] == plan or x["path"].startswith((str(adapter)+"/", "probes/gs1/"))]
    if len(entries) != 15:
        raise ValueError("Expected nine adapter files, five probes and one practice plan")
    url = f"https://huggingface.co/datasets/lzrbit/ALTER/resolve/{release}/"
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(fetch, [("gs1/release", url+x["path"], x) for x in entries]))
    if not (runtime/adapter).exists():
        shutil.copytree(source/adapter, runtime/adapter)
        subprocess.run([sys.executable, "external/ALTER/scripts/setup/fix_after_download.py",
                        "--artifacts", str(runtime.resolve()), "--base-policy", str((root/"base").resolve()),
                        "--data-root", str(root.resolve()), "--libero-config", str((root/"sim/libero/config").resolve())],
                       check=True)
    weights = adapter/"adapter_model.safetensors"
    if sha(runtime/weights) != sha(source/weights):
        raise ValueError("Localized weights differ")
    if json.loads((runtime/adapter/"adapter_config.json").read_text())["base_model_name_or_path"] != str((root/"base").resolve()):
        raise ValueError("Bad localized base")
    report = {"revision": release, "files": rows, "localized": {
        str(p.relative_to(runtime)): sha(p) for p in sorted((runtime/adapter).iterdir()) if p.is_file()}}
    manifest = stage/"inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != report:
        raise ValueError("Inputs differ from prior receipt")
    if not manifest.exists():
        with manifest.open("x") as f:
            json.dump(report, f, indent=2)
    print("Verified", len(rows), "release files and localized S")


if __name__ == "__main__":
    main()
