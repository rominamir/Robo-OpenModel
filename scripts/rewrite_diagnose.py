"""Replay the old Qwen interventions on original round-one development prompts."""
import torch
from pathlib import Path
from safetensors.torch import load_file
from rewrite_cases import D,OLD,read,save,sha,MODELS
from gs1_transfer import PT,FREEZE
from lift_editor import load_model,wrap
from recursive_inference import tensor


@torch.inference_mode()
def main():
    if sha(PT/"freeze.json")!=FREEZE:
        raise ValueError("old freeze")
    m,t=load_model()
    w=m.get_parameter(tensor(31))
    orig=w.clone()
    result={}
    for arm in ("base","q1","teacher","self","restore"):
        if arm in ("base","restore"):
            w.copy_(orig)
        else:
            fn=arm+".safetensors"
            if sha(PT/fn)!=read(PT/"freeze.json")["pins"][fn]:
                raise ValueError(arm)
            state=load_file(str(PT/fn))
            if set(state)!={tensor(31)}:
                raise ValueError(arm)
            w.copy_(state[tensor(31)])
        result[arm]={}
        for robot in MODELS:
            prompt=read(OLD/robot/"base1.prompt.json")
            if prompt!=read(OLD/robot/"teacher1.prompt.json"):
                raise ValueError("different prompt")
            x=t(wrap(t,prompt),return_tensors="pt").to("cuda")
            out=m.generate(**x,do_sample=False,max_new_tokens=24,return_dict_in_generate=True,
                           output_scores=True)
            y=out.sequences[0,x.input_ids.shape[1]:]
            prob=out.scores[0][0].float().softmax(-1)
            digits=[t.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
            prefix=t.decode(y,skip_special_tokens=True)
            result[arm][robot]=dict(first_digit_mass=prob[digits].sum().item(),
                  digits=sum(v.isdigit() for v in prefix),length=len(prefix),
                  prefix_match=read(OLD/robot/(arm+"1.json"))["program"].startswith(prefix)
                  if arm in ("teacher","self","base") else None,
                  first_token=int(y[0]),prompt_hash=sha(OLD/robot/"base1.prompt.json"))
    for robot in MODELS:
        orig_row=dict(result["base"][robot],prefix_match=None)
        if result["restore"][robot]!=orig_row:
            raise ValueError("restore failed")
    save(D/"diagnosis.json",dict(old_freeze=FREEZE,script=sha(Path(__file__)),arms=result))
    print(result)


if __name__=="__main__":
    main()
