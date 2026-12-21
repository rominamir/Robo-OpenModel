"""Create localized ALTER adapter copies without touching the release."""
import hashlib, json, pathlib, shutil, subprocess, sys
root = pathlib.Path("data/alter").resolve()
runtime = root/"runtime"
src = root/"release"/"adapters"
if len(list(src.rglob("adapter_model.safetensors"))) != 3 or list(src.rglob("*.part")):
    raise ValueError("Incomplete download")
shutil.copytree(src, runtime/"adapters")
args = [sys.executable,"external/ALTER/scripts/setup/fix_after_download.py",
    "--artifacts",str(runtime),"--base-policy",str(root/"base"),
    "--data-root",str(root),"--libero-config",str(root/"sim/libero/config")]
subprocess.run(args,check=True)
subprocess.run(args+["--check"],check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files = {}
for path in src.rglob("*"):
    if path.is_file():
        name=path.relative_to(root/"release")
        orig,derived = sha(path),sha(runtime/name)
        if path.suffix==".safetensors" and orig!=derived:
            raise ValueError("Adapter weights changed")
        files[str(name)] = {"original":orig,"localized":derived}
(root/"adapter-derivation.json").write_text(json.dumps({"command":args,"sha256":files},indent=2))
