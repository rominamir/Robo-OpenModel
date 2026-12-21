"""Post hoc editor-only test. Never deploy the interpolated tensors."""
from pathlib import Path
import json
import re
import torch
from gs1_transfer import D, PT, FREEZE, read, sha, save
from lift_editor import load_model, apply, wrap
from so101_edit import D as SMOL


def inspect_numeric(text, low, high):
    # Retain numeric actions only, including malformed lengths or bounds.
    if not re.fullmatch(r"[\s\[\],0-9.eE+-]+", text):
        return dict(status="non-numeric format")
    try:
        x = json.loads(text)
    except ValueError:
        return dict(status="invalid JSON")
    if not isinstance(x,list) or not all(type(n) in (int,float) for n in x):
        return dict(status="not a flat numeric array")
    if len(x) != 6:
        return dict(status="wrong length", length=len(x))
    return dict(status="valid" if all(low <= n <= high for n in x) else "out of range", gains=x)


@torch.inference_mode()
def main():
    if sha(PT/"freeze.json") != FREEZE:
        raise ValueError("freeze")
    model, tok = load_model()
    weights = []
    for arm in ("q1","teacher"):
        for suffix in (".json",".safetensors"):
            if sha(PT/(arm+suffix)) != read(PT/"freeze.json")["pins"][arm+suffix]:
                raise ValueError(arm)
        w,original = apply(model,PT/(arm+".safetensors"))
        weights.append(w.clone())
        w.copy_(original)
    out = {}
    for task,path,lo,hi in (("gs1",D,0,1.5),("so101",SMOL,.9,1.1)):
        msg = read(path/"prompt.json")["prompt"]
        inputs = tok(wrap(tok,msg),return_tensors="pt").to("cuda")
        out[task] = []
        for alpha in (0,.25,.5,.75,1):
            w.copy_(torch.lerp(weights[0].float(),weights[1].float(),alpha))
            y = model.generate(**inputs,max_new_tokens=160,do_sample=False)[0,inputs.input_ids.shape[1]:]
            row = inspect_numeric(tok.decode(y,skip_special_tokens=True),lo,hi)
            if alpha==1 or (alpha==0 and task=="gs1"):
                scored = read(path/("teacher.json" if alpha==1 else "q1.json"))
                if (len(y)!=scored["tokens"] or
                    (row.get("gains") if row["status"]=="valid" else None)!=scored["program"]):
                    raise ValueError("endpoint replay")
            out[task].append(dict(alpha=alpha,tokens=len(y),**row))
    save(D/"interpolation.json",dict(results=out,script=sha(Path(__file__))))
    print(out)


if __name__ == "__main__":
    main()
