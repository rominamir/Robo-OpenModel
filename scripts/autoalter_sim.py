"""Warm pi0.5 with complete in-place PEFT factor reload before each practice arm."""
from pathlib import Path
import os,sys,json,time
from unittest.mock import patch
import alter_rollout as driver
import recursive_audit as audit
import recursive_panel as panel

IDS={'dev':panel.IDS[::2][:2],'probe':panel.IDS[1::2][:2]}
ROOT=panel.ROOT
os.environ.update(CUDA_VISIBLE_DEVICES='1',MUJOCO_EGL_DEVICE_ID='1',OPENBLAS_NUM_THREADS='1',
    LIBERO_CONFIG_PATH=str(driver.SIM/'libero/config'),WSP_DATA_ROOT=str(driver.SIM),
    WSP_BASE_POLICY=str(driver.BASE),WSP_ARTIFACTS=str(driver.RELEASE),HF_HUB_OFFLINE='1',
    HF_HUB_CACHE=str(driver.DATA/'tokenizer-cache'),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
update=os.environ.update


def select(*args,**kwargs):
    if 'CUDA_VISIBLE_DEVICES' in kwargs:
        kwargs.update(CUDA_VISIBLE_DEVICES='1',MUJOCO_EGL_DEVICE_ID='1')
    update(*args,**kwargs)


def main(d,stage):
    from wsp_eval import evalrun as ev
    from safetensors.torch import load_file
    import torch
    original=ev.make_policy
    cache=[]
    def policy(base,adapter,**kw):
        cfg=json.loads((Path(adapter)/'adapter_config.json').read_text())
        if not cache:
            cache.extend([original(base,adapter,**kw),cfg])
        p=cache[0]
        if cfg!=cache[1]:
            raise ValueError('PEFT config drift')
        named={k.replace('.default.weight','.weight'):v for k,v in p.policy.named_parameters() if '.lora_' in k}
        state=load_file(str(Path(adapter)/'adapter_model.safetensors'))
        if set(named)!=set(state) or len(state)!=260:
            raise ValueError(('parameter mismatch',list(named)[:1],list(state)[:1]))
        with torch.no_grad():
            for k,w in named.items():
                w.copy_(state[k])
                if not torch.equal(w.cpu(),state[k]):
                    raise ValueError(k)
        return p
    spec=json.loads((d/'plan.json').read_text())
    if spec['ids']!=IDS:
        raise ValueError('panel')
    with patch.object(ev,'make_policy',policy),patch.object(os.environ,'update',select):
        for name in spec['adapters']:
            args=['worker','--output',str(d/name),'--arm',name,'--adapter',str(d/(name+'.adapter'))]
            for case in IDS[stage]:
                args.extend(['--episode-id',case])
            with patch.object(sys,'argv',args):
                driver.main()
        with patch.object(panel,'IDS',IDS[stage]),patch.object(sys,'argv',
              ['audit',str(d/'audit.json'),*(str(d/n) for n in spec['adapters'])]):
            audit.main()


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
