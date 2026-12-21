"""Load both direct replacements on a verified local Qwen3.5-9B, with no teacher calls."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from lift_editor import load_model,ANCHOR
from recursive_inference import tensor
from gs1_blocks import ROOT,sha,read
from rewrite_fit import generate

FREEZE="3c1e5c2dad761fed65f36113af5a1969a13ae68090eef87889d81b78bad6724d"


@torch.inference_mode()
def load_frozen(root=ROOT/"artifacts"):
    first,second=root/"rewrite-001",root/"rewrite-002"
    if sha(second/"freeze.json")!=FREEZE:
        raise ValueError("unknown release")
    b=read(second/"freeze.json")
    if b["base"]!=ANCHOR or sha(first/"freeze.json")!=b["parent"]:
        raise ValueError("parent mismatch")
    a=read(first/"freeze.json")
    if (sha(first/"editor.safetensors")!=a["pins"]["editor.safetensors"] or
            sha(second/"head.safetensors")!=b["sha256"]):
        raise ValueError("tensor pin mismatch")
    m,t=load_model()
    name=tensor(a["layer"])
    p=m.get_parameter(name)
    block=load_file(str(first/"editor.safetensors"),device="cuda:0")[name]
    head=m.get_output_embeddings().weight
    correction=load_file(str(second/"head.safetensors"),device="cuda:0")
    ids,rows=correction["ids"],correction["rows"]
    if head.data_ptr()==m.get_input_embeddings().weight.data_ptr():
        raise ValueError("tied embeddings")
    p.copy_(block)
    head.index_copy_(0,ids,rows)
    if not torch.equal(p,block) or not torch.equal(head.index_select(0,ids),rows):
        raise ValueError("deployment drift")
    return m,t


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",type=Path,help="Plain-text or JSON-string request")
    args=parser.parse_args()
    text=read(args.prompt) if args.prompt.suffix==".json" else args.prompt.read_text()
    with torch.inference_mode():
        print(generate(*load_frozen(),text))
