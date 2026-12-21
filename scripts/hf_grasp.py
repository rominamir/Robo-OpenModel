"""Pin a separate SO101 MuJoCo SmolVLA alternative. Never change paper status."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/hf-grasp/alternative"
SOURCES = {
    "model": ("bendca61/smolvla-mujoco-so101-cube_on_tray", "d9da3285e866aa6464ea1c6e71363d03d4c85682"),
    "dataset": ("bendca61/vla-mujoco-so101-cube_on_tray-leader-v1", "e0317f174c5be66e406658874f837c3633018c74"),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(path, url, expected, size, stage):
    def verify(p):
        if p.stat().st_size != size:
            raise ValueError(p)
        value = sha(p)
        if len(expected) == 40:
            value = hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest()
        if value != expected:
            raise ValueError(p)
    if stage and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp)/'download'
            subprocess.run(['curl','-fsSL','--retry','2','--max-time','300',url,'-o',tmp],check=True)
            verify(tmp)
            path.hardlink_to(tmp)
    verify(path)
    return str(path.relative_to(DEST)), sha(path)


def check(cfg, train, info):
    if (cfg['type'] != 'smolvla' or cfg['input_features']['observation.state']['shape'] != [6]
        or cfg['output_features']['action']['shape'] != [6] or cfg['chunk_size'] != 50
        or cfg['num_steps'] != 10 or train['dataset']['repo_id'] != SOURCES['dataset'][0]
        or info['robot_type'] != 'so101_mujoco' or info['total_episodes'] != 54 or train['steps'] != 20000):
        raise ValueError('Unexpected policy or training recipe')
    return dict(paper_checkpoint=False, scope='independent cube on tray alternative', episodes_run=0,
                training_steps=train['steps'], demonstrations=info['total_episodes'])


def main(stage):
    files = json.loads(Path(__file__).with_name('hf_grasp_files.json').read_text())
    with ThreadPoolExecutor(5) as pool:
        jobs = []
        for key, (repo, revision) in SOURCES.items():
            prefix = 'datasets/' if key=='dataset' else ''
            for filename, (digest, size) in files[key].items():
                url = f'https://huggingface.co/{prefix}{repo}/resolve/{revision}/{filename}'
                jobs.append(pool.submit(fetch, DEST/key/filename,url,digest,size,stage))
        hashes = dict(job.result() for job in jobs)
    def read(name):
        return json.loads((DEST/name).read_text())
    report = check(read('model/config.json'),read('model/train_config.json'),read('dataset/meta/info.json'))
    print(json.dumps(dict(**report, files=hashes, sources=SOURCES, script=sha(Path(__file__))),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['stage','check'])
    main(parser.parse_args().action=='stage')
