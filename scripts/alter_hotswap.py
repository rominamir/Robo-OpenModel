"""ALTER WSP_HOTSWAP_CHECK implementation using 64 unmodified new-task probe frames."""
import gc
import numpy as np

NOISE, SEED0=0,10000
def load_obs(path):
    with np.load(path,allow_pickle=False) as z:
        idx=np.linspace(0,len(z['instruction'])-1,64,dtype=int)
        if len(set(idx))!=64:raise ValueError('Need 64 distinct practice frames')
        data={k:z[k][idx] for k in ['instruction','observation.state','observation.images.image','observation.images.image2']}
    result=[]
    for i in range(64):
        obs={'task':str(data['instruction'][i]),'observation.state':data['observation.state'][i]}
        for k in ('observation.images.image','observation.images.image2'):
            image=data[k][i]
            if image.dtype!=np.uint8 or image.shape!=(3,256,256):raise ValueError(k)
            obs[k]=image.transpose(1,2,0).copy()
        result.append(obs)
    return result

def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()

def diff(a,b):
    a,b=map(np.asarray,(a,b))
    if a.shape!=b.shape or a.ndim!=3 or a.shape[0]!=64 or a.shape[2]!=7 or a.shape[1]<1 or a.dtype!=np.float32 or b.dtype!=np.float32 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid fixed action chunks')
    return dict(bitwise=a.tobytes()==b.tobytes(),max_abs=float(np.max(np.abs(a.astype(float)-b))))

def verdict(comparisons):
    equal={'H_X vs C_X','H_R vs C_R','H_0 vs C_0','H_null vs C_0'}
    distinct={'C_X vs C_R','C_X vs C_0'}
    if set(comparisons)!=equal|distinct:raise ValueError('Missing hot-swap comparisons')
    failed=[k for k in equal if not comparisons[k]['bitwise']]+[k for k in distinct if comparisons[k]['max_abs']<=0]
    return dict(verdict='FAIL' if failed else 'PASS',failed=sorted(failed))
