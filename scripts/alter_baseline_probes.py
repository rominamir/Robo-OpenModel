"""Generate the real ss0 starting-adapter probe reference consumed by ALTER new_session."""
import argparse, datetime, json, os, sys
from pathlib import Path
from alter_moments import ROOT, REPO, DATA, PROBES, ADAPTERS, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',default='1')
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    s=ADAPTERS/'lora_s1000'
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, WSP_DATA_ROOT=str(DATA),
                      WSP_BASE_POLICY=str(DATA/'base'), WSP_ARTIFACTS=str(DATA/'runtime'),
                      WSP_PROBES=str(PROBES), WSP_S_ADAPTER=str(s),
                      HF_HUB_CACHE=str(DATA/'tokenizer-cache'), HF_HUB_OFFLINE='1',
                      OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    sys.path[:0]=[str(REPO),str(REPO/'harness'),str(REPO/'harness/scripts')]
    from wsp_eval import probes as pr
    from wsp_harness import probe_service
    import new_session
    pr.require_gpu(20)
    fingerprint=sha(s/'adapter_model.safetensors')
    session=pr.FMSession(log=lambda m:print(m,flush=True))
    record={'name':'S','fake':False,'tasks':None,'adapter_sha256':fingerprint,
            'created':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'guard':session.delta_l(s,'guard','practice'),
            'g':pr.newtask_gain_fraction(s,session=session,s_adapter=s)}
    if record['guard']['adapter_sha256']!=fingerprint or record['g']['adapter_sha256']!=fingerprint:
        raise ValueError('Adapter changed during computation')
    path=out/'S.jsonl'
    path.write_text(json.dumps(record,allow_nan=False)+'\n')
    rows,location=new_session.read_probe_records(path,fingerprint,probe_service.guard_task_tiers())
    reference=probe_service.baseline_probe_reference(rows,fingerprint,{'lines':location})
    (out/'baseline_probe_s.json').write_text(json.dumps(reference,allow_nan=False,indent=2))
    (out/'receipt.json').write_text(json.dumps(dict(adapter_sha256=fingerprint,
        driver_sha256=sha(Path(__file__)),record_sha256=sha(path),base_sha256=sha(DATA/'base/model.safetensors'),
        practice_samples=record['guard']['samples'],guard_tasks=len(reference['per_task']),robot_episodes=0,
        consumed_by_native_reader=True),indent=2))
if __name__=='__main__':
    main()
