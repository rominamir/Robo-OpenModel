"""Isolated simulation worker. No model-generated code is executed by Python."""
import os
import sys
import json
import time
import traceback
from pathlib import Path


def probe(model):
    summaries, handles = {}, []
    for name, mod in model.named_modules():
        if name in ("model.action_in_proj","model.action_out_proj","model.state_proj",
                    "model.vlm_with_expert.lm_expert.layers.15.mlp.down_proj",
                    "model.vlm_with_expert.vlm.model.connector.modality_projection.proj"):
            def hook(module, inputs, output, key=name):
                if key in summaries:
                    return
                x = inputs[0].detach().float().reshape(-1,inputs[0].shape[-1])
                rms = x.square().mean(0).sqrt()
                val,idx = rms.topk(min(5,len(rms)))
                row = dict(top_rms={int(i):round(float(v),4) for i,v in zip(idx,val)},
                           output_rms=round(output.float().square().mean().sqrt().item(),4))
                if key=="model.action_in_proj":
                    row["input_rms"] = [round(float(v),3) for v in rms]
                    row["column_norms"] = [round(float(v),3) for v in module.weight.float().norm(dim=0)]
                summaries[key] = row
            handles.append(mod.register_forward_hook(hook))
    return handles,summaries


def catalog(model):
    import re
    table = {}
    for k,w in model.named_parameters():
        key = re.sub(r"\.layers\.\d+\.",".layers.N.",k)
        item = [list(w.shape),round(float(w.detach().float().std()),5)]
        if key not in table:
            table[key] = item
        elif table[key][0]!=item[0]:
            table[k] = item
    return table


def worker(root, gpu):
    import yellow_sim as sim
    import grasp_tensor
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    p, pre, post = sim.load_policy()
    p.to("cuda")
    def inputs(x):
        return {k:v.to("cuda") if isinstance(v,sim.torch.Tensor) else v for k,v in pre(x).items()}
    pristine = {k:v.detach().cpu().clone() for k,v in p.named_parameters()}
    touched = set()
    params = dict(p.named_parameters())
    (root/f"ready-{os.getpid()}").touch()
    while not (root/"stop").exists():
        tasks = sorted(root.glob("*.job"))
        if not tasks:
            time.sleep(.2)
            continue
        path = tasks[0]
        try:
            path.rename(path.with_suffix(".active"))
        except FileNotFoundError:
            continue
        job = json.loads(path.with_suffix(".active").read_text())
        handles = []
        result = {"job":job}
        try:
            with sim.torch.no_grad():
                for k in touched:
                    params[k].copy_(pristine[k])
                    if not sim.torch.equal(params[k].cpu(),pristine[k]):
                        raise RuntimeError("restore")
            touched.clear()
            result["patches"] = []
            for code in job["chain"]:
                try:
                    patch = grasp_tensor.apply(p,code)
                except ValueError as error:
                    result["rejected"] = str(error)[:300]
                    break
                result["patches"].append(patch)
                touched.update(patch["tensors"])
            if "rejected" not in result:
                if job.get("probe"):
                    result["catalog"] = catalog(p)
                    handles,result["probe"] = probe(p)
                result["episode"] = sim.run(p,inputs,post,job["seed"],job["shadow"])
        except Exception:
            result["error"] = traceback.format_exc()
        finally:
            for h in handles:
                h.remove()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.rename(path.with_suffix(".json"))


if __name__=="__main__":
    worker(Path(sys.argv[1]),sys.argv[2])
