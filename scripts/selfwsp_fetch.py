"""Recreate public inputs under data/selfwsp only. Every payload is SHA256 pinned."""
from pathlib import Path
import hashlib
import tempfile
import subprocess

ROOT=Path(__file__).resolve().parents[1]/'data/selfwsp'
MODEL='https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/'
FILES={
    'train.jsonl':('https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl','17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
    'math_train.jsonl':('https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/practice/math_train.jsonl','abe7982b4d8c98394fe185fb152568a2c784a4157a75fe42b9c01857e71f0c6e'),
    'math500.jsonl':('https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl','35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132'),
    'model/chat_template.jinja':(MODEL+'chat_template.jinja','273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80'),
    'model/tokenizer.json':(MODEL+'tokenizer.json','5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'),
    'model/model.safetensors.index.json':(MODEL+'model.safetensors.index.json','d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e'),
    'model/merges.txt':(MODEL+'merges.txt','a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d'),
    'model/vocab.json':(MODEL+'vocab.json','ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003'),
    'model/model.safetensors-00001-of-00001.safetensors':(MODEL+'model.safetensors-00001-of-00001.safetensors','04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'),
    'model/config.json':(MODEL+'config.json','b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204'),
    'model/tokenizer_config.json':(MODEL+'tokenizer_config.json','49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c'),

}
def verify(path,expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected: raise ValueError(path)
if __name__=='__main__':
    for name,(url,expected) in FILES.items():
        p=ROOT/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with tempfile.TemporaryDirectory(dir=p.parent) as d:
                tmp=Path(d)/'download'
                subprocess.run(['curl','--max-time','600','--retry','2','-fsSL',url,'-o',tmp],check=True)
                verify(tmp,expected)
                p.hardlink_to(tmp)
        verify(p,expected)
        print(name,expected)
