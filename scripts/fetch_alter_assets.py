"""Download and verify ALTER inputs. Run from project root with python3."""
import hashlib, json, pathlib, requests, concurrent.futures, time
root = pathlib.Path('data/alter')
base = '7152f13e34c6c115d808aea0e5d08aca74eac14b'
release = '34349f603323864809f3b44d037432250d21ef9c'
def tree(repo,rev,kind):
    url = f'https://huggingface.co/api/{kind}/{repo}/tree/{rev}?recursive=true'
    while url:
        r=requests.get(url,timeout=45)
        r.raise_for_status()
        for x in r.json():
            if x['type']=='file': yield x
        url=r.links.get('next',{}).get('url')
def fetch(item):
    folder,url,x=item
    p=root/folder/x['path']
    assert p.resolve().is_relative_to((root/folder).resolve())
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    for n in range(5):
        try:
            if not p.exists() and (not tmp.exists() or tmp.stat().st_size!=x['size']):
                with requests.get(url,stream=True,timeout=90) as r:
                    r.raise_for_status()
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(1048576): f.write(chunk)
            src=p if p.exists() else tmp
            if src.stat().st_size!=x['size']: raise ValueError('invalid size')
            sha=hashlib.sha256()
            git=hashlib.sha1(('blob %s\0'%x['size']).encode())
            with src.open('rb') as f:
                for b in iter(lambda:f.read(4194304),b''):
                    sha.update(b)
                    if 'lfs' not in x: git.update(b)
            if (sha.hexdigest()!=x['lfs']['oid'] if 'lfs' in x else git.hexdigest()!=x['oid']):
                if src==tmp: tmp.unlink()
                raise ValueError('Hash mismatch')
            if src==tmp: tmp.replace(p)
            return {'path':str(p),'sha256':sha.hexdigest(),'size':x['size'],'url':url}
        except Exception as err:
            print(p,type(err).__name__,getattr(getattr(err,'response',None),'status_code',None),flush=True)
            if n==4: raise RuntimeError(str(p)) from None
            time.sleep(2**n)
def run():
    jobs=[]
    for folder,repo,rev,kind in [('base','lerobot/pi05_libero_finetuned_v044',base,'models'),('release','lzrbit/ALTER',release,'datasets')]:
        for x in tree(repo,rev,kind):
            p=x['path']
            if folder=='release' and not (p.startswith(('adapters/ss0/lora_s1000/','adapters/ss0/edits/alter_r_s0.3_s1000/','adapters/ss0/edits/agent/session_s0.5/','plans/ss0_practice','layouts/')) or (p.startswith(('probes/','records/practice/')) and p.count('/')==(1 if p.startswith(('probes/','model.safetensors')) else 2))): continue
            url='https://huggingface.co/'+('datasets/' if kind=='datasets' else '')+repo+'/resolve/'+rev+'/'+p
            jobs.append((folder,url,x))
    jobs.sort(key=lambda t: 0 if t[2]['path'].startswith(('probes/','model.safetensors')) else 2 if t[2]['path'].startswith('layouts/farm/') else 1)
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        outputs=list(ex.map(fetch,jobs))
    outputs.sort(key=lambda row: row['path'])
    (root/'asset-manifest.json').write_text(json.dumps(outputs,indent=2)+'\n')
    print('Verified',len(outputs),'files')
if __name__=='__main__':run()
