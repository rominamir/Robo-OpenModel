"""Verify tokenizer files against public model metadata and stage an offline cache."""
import hashlib, json, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/alter/tokenizer-cache"
source = 'google/paligemma-3b-pt-224'
mirror = 'leo009/paligemma-3b-pt-224'
def metadata(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=30) as f:
        info = json.load(f)
    return info['sha'], {v['rfilename']:v for v in info['siblings'] if 'token' in v['rfilename'] or v['rfilename']=='config.json'}
rev, original = metadata(source)
mr, public = metadata(mirror)
assert rev == '35e4f46485b4d07967e7e9935bc3786aad50687c'
repo = root / ('models--'+source.replace('/','--'))
snapshot = repo / 'snapshots' / rev
snapshot.mkdir(parents=True, exist_ok=True)
files = {}
for name, entry in original.items():
    assert Path(name).name == name and entry == public[name]
    with urllib.request.urlopen(f"https://huggingface.co/{mirror}/resolve/{mr}/{name}", timeout=90) as f:
        content=f.read()
    sha = hashlib.sha256(content).hexdigest()
    if 'lfs' in entry:
        assert sha == entry['lfs']['sha256']
    else:
        assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest() == entry['blobId']
    (snapshot / name).write_bytes(content)
    files[name]=sha
(repo / 'refs').mkdir(exist_ok=True)
(repo / 'refs/main').write_text(rev)
(root / 'manifest.json').write_text(json.dumps(dict(source=source,revision=rev,public_source=mirror,public_revision=mr,files=files),indent=2))
print(len(files), 'verified')
