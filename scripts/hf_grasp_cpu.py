"""Offline CPU load of a separate SO101 SmolVLA. No simulator or GPU."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from safetensors import safe_open
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from hf_grasp import DEST, sha


def main():
    path = DEST/'model'
    hashes = json.loads(Path(__file__).with_name('hf_grasp_files.json').read_text())['model']
    if sha(path/'model.safetensors') != hashes['model.safetensors'][0]:
        raise ValueError('wrong checkpoint')
    cfg = json.loads((path/'config.json').read_text())
    cfg.update(device='cpu', compile_model=False, use_amp=False)
    with TemporaryDirectory() as tmp:
        (Path(tmp)/'config.json').write_text(json.dumps(cfg))
        config = PreTrainedConfig.from_pretrained(tmp,local_files_only=True)
    policy = SmolVLAPolicy.from_pretrained(str(path),config=config,local_files_only=True)
    with safe_open(path/'model.safetensors',framework='pt',device='cpu') as f:
        state = policy.state_dict()
        if set(state) != set(f.keys()) or any(
                not state[k].equal(f.get_tensor(k).to(state[k].dtype)) for k in f.keys()):
            raise ValueError('model state mismatch')
    print(json.dumps(dict(cpu_load=True,tensors=len(state),parameters=sum(t.numel() for t in policy.parameters()),
                          episodes_run=0,paper_checkpoint=False)))


if __name__ == '__main__':
    main()
