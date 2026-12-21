"""Download only official pinned Qwen3-14B files; no model or GPU calls."""
import argparse, hashlib, json, os, pathlib, time
import requests
PIN="d2bb60f543670a542437324bd0da68c6071b7b4e"

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--spec',required=True); p.add_argument('--model-dir',required=True); p.add_argument('--resolve',action='store_true'); a=p.parse_args()
    os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    spec=pathlib.Path(a.spec)
    if a.resolve:
        if spec.exists(): raise FileExistsError(spec)
        r=requests.get('https://huggingface.co/api/models/Qwen/Qwen3-14B/revision/d2bb60f543670a542437324bd0da68c6071b7b4e?blobs=true',timeout=60); r.raise_for_status(); meta=r.json()
        if meta['sha']!=PIN: raise RuntimeError('official revision mismatch')
        files=[]
        for s in meta['siblings']:
            n=s['rfilename']
            if n.endswith('.safetensors') or n in ['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','model.safetensors.index.json']:
                files.append(dict(name=n,bytes=s.get('size'),sha256=s.get('lfs',{}).get('sha256')))
        obj=dict(repo='Qwen/Qwen3-14B',revision=meta['sha'],files=files,source=r.url,resolved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        spec.parent.mkdir(parents=True,exist_ok=True); spec.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8'); print(json.dumps(obj)); return
    frozen=json.loads(spec.read_text(encoding='utf-8-sig')); dest=pathlib.Path(a.model_dir);
    if frozen['revision']!=PIN: raise RuntimeError('only S2.0 pinned revision is permitted')
    dest.mkdir(exist_ok=True,parents=True); result={}
    for item in frozen['files']:
        n=item['name']; target=dest/n
        if not target.exists():
            partial=dest/(n+'.'+PIN+'.partial')
            # Partial bytes are not accepted as completed artifacts; request supports deterministic restart.
            with requests.get(f"https://huggingface.co/{frozen['repo']}/resolve/{frozen['revision']}/{n}",stream=True,timeout=(60,180)) as r:
                r.raise_for_status()
                with partial.open('wb') as f:
                    for block in r.iter_content(8*1024*1024): f.write(block)
            if item['bytes'] is not None and partial.stat().st_size!=item['bytes']: raise RuntimeError('size mismatch '+n)
            if item['sha256'] and sha(partial)!=item['sha256']: raise RuntimeError('hash mismatch '+n)
            partial.rename(target)
        digest=sha(target)
        if item['sha256'] and digest!=item['sha256']: raise RuntimeError('existing hash mismatch '+n)
        if item['bytes'] is not None and target.stat().st_size!=item['bytes']: raise RuntimeError('existing size mismatch '+n)
        result[n]=dict(bytes=target.stat().st_size,mtime_ns=target.stat().st_mtime_ns,sha256=digest)
        print(n,digest,flush=True)
    record=dict(repo=frozen['repo'],revision=frozen['revision'],files=result,verification='all files SHA256 computed; weight hashes compared to official LFS; non-lfs locally hashed',spec_sha256=sha(spec))
    manifest=dest/'resource-manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=record: raise RuntimeError('existing resource manifest differs; do not overwrite')
    else: manifest.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__': main()
