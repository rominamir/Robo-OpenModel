"""Two iterations of robot-weight programming with matched feedback per editor."""
import json
from concurrent.futures import ThreadPoolExecutor
from yellow_jobs import D, ARMS, QUEUE, submit, collect, read, save, sha
from grasp_tensor import LANGUAGE
from gs1_transfer import PT, FREEZE

INTRO = """Write a persistent weight patch for a simulated SO101 SmolVLA. Goal: pick up a yellow rectangular block, lift 5 cm for 30 consecutive ticks during 540 ticks at 30 Hz. Improve success, preserve prior successes in both lighting conditions and reduce mean absolute second difference of clipped joint commands (jitter). No gradient updates. This checkpoint previously moved a cube to a tray. It sees overhead and wrist views and joint positions. It samples a 50-by-32 Gaussian action trajectory, then uses 10 flow steps with a 16-layer expert. Only first six action channels are physical: shoulder pan, shoulder lift, elbow, wrist flex, wrist roll, gripper. Commands are scaled positions in actuator limits. Block xy varies. Do not replace the controller.
"""
OUTPUT = """Output ONLY an ASCII Python assignment program using W, without markdown. Start with a single # comment stating the observable failure, the expected effect and what to preserve. No imports or tools. Write exact tensor names. Program always starts at original weights. On revision, include any previous changes you want to retain. Use the measurements to choose a testable edit."""


def parse(raw,outer=False):
    raw = raw.strip()
    if raw.startswith(("```python\n","```\n")) and raw.endswith("```"):
        raw = raw.split("\n",1)[1][:-3].strip()
    if not raw or len(raw)>8192 or not raw.isascii() or "<think" in raw:
        return None
    return raw


def feedback(row):
    if "rejected" in row:
        return row
    fields = ["shadow","success","jitter","peak_m","hold_steps","gripper_contact_ticks","min_gripper_distance_m"]
    values = [[round(e[k],5) if isinstance(e[k],float) else e[k] for k in fields] for e in row["episodes"]]
    return dict(fields=fields,paired_placements=values,first_forward=row["probe"])


def context():
    original = collect(submit("dev","source",[]))
    catalog = read(QUEUE/"dev-source-201-0.json")["catalog"]
    return INTRO+LANGUAGE+"\nTensor map [shape, weight std of first matching layer]. Replace N by a literal layer index.\n"+json.dumps(catalog)+"\nBaseline diagnostics\n"+json.dumps(feedback(original))+"\n"


def propose(m,t,arm,prompt,path):
    if arm=="astra":
        import recursive_inference as service
        service.parse = parse
        return service.astra(prompt,path,False)
    import torch
    from lift_editor import apply, wrap
    pins = read(PT/"freeze.json")["pins"]
    if arm!="base":
        for ext in (".json",".safetensors"):
            if sha(PT/(arm+ext))!=pins[arm+ext]:
                raise ValueError(arm)
        param,original = apply(m,PT/(arm+".safetensors"))
    inputs = t(wrap(t,prompt),return_tensors="pt").to("cuda")
    try:
        with torch.inference_mode():
            out = m.generate(**inputs,max_new_tokens=480,do_sample=False)[0,inputs.input_ids.shape[1]:]
            program = parse(t.decode(out,skip_special_tokens=True))
    finally:
        if arm!="base":
            with torch.no_grad():
                param.copy_(original)
                if not torch.equal(param,original):
                    raise ValueError("restore")
    save(path,dict(program=program,patch=pins.get(arm+".safetensors"),tokens=len(out)))
    return program


def call(m,t,arm,rnd,context):
    name = arm+str(rnd)
    path = D/(name+".json")
    prompt = context+OUTPUT
    record = D/(name+".prompt.json")
    if not record.exists():
        save(record,prompt)
    if read(record)!=prompt:
        raise ValueError("prompt drift")
    code = read(path)["program"] if path.exists() else propose(m,t,arm,prompt,path)
    jobs = submit("dev",name,[code]) if code else []
    return code,jobs


def session():
    from lift_editor import load_model
    if sha(PT/"freeze.json")!=FREEZE:
        raise ValueError("frozen editor drift")
    text = context()
    if not (D/"editor.json").exists():
        save(D/"editor.json",dict(script=sha(__import__("pathlib").Path(__file__)),freeze=FREEZE))
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(call,None,None,"astra",1,text)
        m,t = load_model()
        pending = {"astra":first.result()}
        for arm in ARMS[1:]:
            pending[arm] = call(m,t,arm,1,text)
        for arm in ARMS:
            code,jobs = pending[arm]
            result = collect(jobs) if jobs else dict(rejected="Output format")
            msg = text+"Your first attempt:\n"+str(code)+"\nMeasured outcome or rejection:\n"+json.dumps(feedback(result))+"\nRevise or replace the patch.\n"
            call(m,t,arm,2,msg)


if __name__=="__main__":
    session()
