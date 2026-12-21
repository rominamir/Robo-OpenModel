"""One-shot constrained ALTER development pilot, no held-out data or generated code."""
from pathlib import Path
import json, os, sys, subprocess, tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wsp.model_patches import checkpoint_manifest, apply_model_patch
from wsp.common import digest
cfg=json.loads((ROOT/'configs/direct-qwen-study.json').read_text())['editor']
base=Path(cfg['checkpoint_path'])
out=Path(os.environ.get('ALTER_PILOT_OUTPUT',ROOT/'artifacts/alter-editor-dev-001'))
tensor='model.language_model.layers.23.mlp.down_proj.weight'
keys=['attention','feedforward','time']
prompt="""One practice-only robot weight edit. A pi0.5 LIBERO policy learned a position swap for picking the black bowl between the plate and ramekin and placing it on the plate. The same instruction now requires different motion. Robot LoRA S learned this swap but disrupts existing tasks. Preserve the new skill while recovering old skills. Choose continuous multipliers on the B matrices of S, separately for self-attention, feedforward MLP, and flow-time MLP. Zero restores the original module, 1 retains S. All values must lie in [0,1]. No tools or external information. Return only a JSON object with three numeric fields attention, feedforward, time."""
positive=['Diagnose a robot policy weight edit from failed trajectories and preserve earlier skills.',
          'Select low-rank matrix scales for a neural controller under conflicting manipulation goals.',
          'Which attention and MLP parameters should change to repair grasping without forgetting?']
negative=['Describe a robot arm carrying groceries to a table and arranging the objects.',
          'Describe the shapes and colors in a scene with a controller and a monitor.',
          'Which household items should be kept in a kitchen cabinet near the sink?']
def save(name,x):
    with (out/name).open('x') as f: json.dump(x,f,allow_nan=False,indent=2)
def parse(s):
    def unique(items):
        if len(dict(items))!=len(items): raise ValueError('duplicate multiplier')
        return dict(items)
    x=json.loads(s,object_pairs_hook=unique)
    if not isinstance(x,dict) or set(x)!=set(keys) or any(type(v) not in (int,float) or not 0<=v<=1 for v in x.values()):raise ValueError('invalid program')
    return x
def qwen(path,name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(11)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    def run(text):
        return tok(text,return_tensors='pt').to('cuda')
    if name=='base':
        acts=[]
        h=m.get_submodule(tensor[:-7]).register_forward_pre_hook(lambda mod,args:acts.append(args[0][0,1:].float().abs().mean(0).cpu()))
        with torch.inference_mode():
            for s in positive+negative: m(**run(s),use_cache=False)
        h.remove()
        z=torch.stack(acts)
        top=(z[:3].mean(0)-z[3:].mean(0)).topk(8).indices
        rows,cols=m.get_parameter(tensor).shape
        idx=(torch.arange(rows)[:,None]*cols+top).flatten().tolist()
        save('patch.json',dict(parent_sha256=anchor,hypothesis='Amplify eight MLP channels more active on policy-editing prompts than matched ordinary descriptions. Exploratory development only.',edits=[dict(tensor=tensor,operation='scale',indices=idx,values=[1.25]*len(idx))]))
    encoded=run(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False))
    with torch.inference_mode():
        result=m.generate(**encoded,max_new_tokens=128,do_sample=False)[0,encoded.input_ids.shape[1]:]
    answer=tok.decode(result,skip_special_tokens=True)
    try: program=parse(answer)
    except (TypeError,ValueError):program=None
    save(name+'.json',dict(program=program,generated_tokens=len(result),checkpoint=checkpoint_manifest(path)['sha256']))
def astra():
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'answer'
        r=subprocess.run(['codex','exec','--ignore-user-config','--ephemeral','--sandbox','read-only','--skip-git-repo-check','--model','gpt-6.3-astra','--output-last-message',str(f),'--json','-C',tmp,'-c','model_reasoning_effort="low"','-c','features.shell_tool=false','-'],input=prompt,text=True,capture_output=True,timeout=120)
        events=[json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]
        items=[e['item']['type'] for e in events if 'item' in e]
        if r.returncode or items!=['agent_message']:raise RuntimeError((r.returncode,items))
        try: program=parse(f.read_text())
        except (TypeError,ValueError):program=None
        save('astra.json',dict(program=program,model='gpt-6.3-astra',usage=events[-1].get('usage'),items=items))
if __name__=='__main__':
    stage=sys.argv[1]
    anchor=json.loads((ROOT/cfg['checkpoint_manifest']['path']).read_text())['sha256']
    limits=dict(max_changed=65536,max_abs_delta=.25,max_l2_delta=5.)
    if stage=='init':
        out.mkdir(exist_ok=False)
        save('design.json',dict(prompt=prompt,positive=positive,negative=negative,limits=limits,anchor=anchor,scope='development only, one shot, no promotion',practice='first available new, a and anchor in plan order',method='layer 23 contrastive top 8 channels x1.25, fixed before measuring any outcomes',script_sha256=digest(__file__)))
        sys.exit(0)
    design=json.loads((out/'design.json').read_text())
    if design['script_sha256']!=digest(__file__) or design['anchor']!=anchor:raise ValueError('pilot changed')
    if stage=='astra':astra()
    elif stage=='base':
        assert checkpoint_manifest(base)['sha256']==anchor
        qwen(base,stage)
    elif stage=='patch':
        apply_model_patch(base,out/'candidate',json.loads((out/'patch.json').read_text()),original=base,original_sha256=anchor,allowed_tensors=[tensor],step_limits=limits,cumulative_limits=limits)
    elif stage=='direct':
        assert checkpoint_manifest(out/'candidate')['sha256']==json.loads((out/'candidate.manifest.json').read_text())['candidate_sha256']
        qwen(out/'candidate',stage)
    else:raise ValueError(stage)
