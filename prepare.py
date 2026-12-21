"""Build isolated resource trees from versioned source. Never starts a model."""
import argparse, csv, hashlib, json, os, shutil, sys, zipfile
from pathlib import Path
S=Path(__file__).resolve().parent/'spec'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 data=(json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode()
 if p.exists():
  if p.read_bytes()!=data:raise FileExistsError(p)
 else:p.write_bytes(data)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def check():
 for row in csv.DictReader((S/'source.csv').open(encoding='utf8')):
  p=S/row['file']
  if sha(p)!=row['distributed_sha256']:raise ValueError(p)
  if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
 print('Verified source snapshot and syntax')
def init(root,which):
 check()
 shutil.copytree(S/which,root/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 if which=='shared':
  p=root/'supplement/S2.0/task_1_R02-SUP-04/resources/14B-spec-d2bb60f.json'
  p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S/'SUP04/model14.json',p)
def prompts(root):
 # Stage the exact tool instructions only. No historical answers or manifests.
 for rel, name in [('20261205T140300Z/task_2_SUP-02/attempt-0003','I1.txt'),
                   ('20261206T010647Z/task_3_SUP-03/attempt-0004','I0.txt')]:
  target=root/'supplement/S1.0'/rel/name
  data=(S/'prompts'/name).read_bytes()
  if target.exists():
   if target.read_bytes()!=data:raise FileExistsError(target)
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(data)
def model(root,size):
 spec=read(S/(size+'.json'));dest=root/'models'/('Qwen3-'+size)
 if size=='14B':dest=dest/'revisions'/spec['revision']
 weights=[]
 for name,row in spec['files'].items():
  p=dest/name
  if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError(p)
  row['mtime_ns']=p.stat().st_mtime_ns
  if name.endswith('.safetensors'):weights.append(dict(rfilename=name,lfs=dict(sha256=row['sha256'])))
 save(dest/'resource-manifest.json',spec)
 if size=='8B':save(dest/'acquisition.json',dict(revision=spec['revision'],files=weights))
def tasks(root):
 sys.path.insert(0,str(root/'code'))
 from budget_tree.data import materialize_synthetic
 cfg=read(root/'code/configs/design-D1.1.json')
 for u in ['U1','U3','U4']:materialize_synthetic(u,cfg['units'][u])
def history(root,archive):
 # Only copy allowlisted original input streams. Never unpack an arbitrary path.
 runs=['20261202T032742-e7c846b8f5','20261202T032742-1a1b511f4b','20261202T032742-1c1cf9eeb2','20261202T123230-41feea0349']
 mappings=[('batches/R00/frozen-data/','data/')]
 mappings.extend(('batches/R00/original/U%d/'%i,'formal/U%d/runs/%s/'%(i,r)) for i,r in enumerate(runs,1))
 mappings.append(('batches/R01/任务_2/数据/formal-attempt/','supplement/S1.0/20261205T140300Z/task_2_SUP-02/attempt-0003/'))
 for phase in ['formal','validation']:
  mappings.append(('batches/R01/任务_3/数据/formal/raw/'+phase+'/','supplement/S1.0/20261206T010647Z/task_3_SUP-03/attempt-0004/'+phase+'/'))
 with zipfile.ZipFile(archive) as z:
  for name in z.namelist():
   for src,dst in mappings:
    if not name.startswith(src):continue
    rel=name[len(src):]
    if not rel.endswith(('.json','.jsonl','I1.txt')) or 'zim.sha256' in rel:continue
    if '任务_2' in src and not (rel.startswith('formal/') or rel in ['manifest.json','config.json','I1.txt']):continue
    p=(root/dst/rel).resolve()
    if not p.is_relative_to(root):raise ValueError(name)
    if p.exists():
     if p.read_bytes()!=z.read(name):raise FileExistsError(p)
    else:
     p.parent.mkdir(parents=True,exist_ok=True)
     with z.open(name) as f,p.open('xb') as g:shutil.copyfileobj(f,g)
 p=root/'supplement/S1.0/20261206T010647Z/task_3_SUP-03/attempt-0004/I0.txt'
 if not p.exists():p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S/'prompts/I0.txt',p)
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('action',choices=['check','D1','shared','8B','14B','tasks','prompts','history','fanout'])
 parser.add_argument('root',nargs='?',type=Path)
 parser.add_argument('--archive',type=Path)
 a=parser.parse_args()
 if a.action=='check':return check()
 if not a.root:parser.error('specify resource root')
 root=a.root.resolve()
 if a.action in ['D1','shared']:init(root,a.action)
 elif a.action in ['8B','14B']:model(root,a.action)
 elif a.action=='tasks':tasks(root)
 elif a.action=='prompts':prompts(root)
 elif a.action=='history':
  if not a.archive:parser.error('history requires --archive')
  history(root,a.archive)
 elif a.action=='fanout':
  d=root/'data/fanoutqa'
  if sha(d/'fanout-final-dev.json')!='b62a9797732c716e6b17ba4086f277d154d747ce2fa01614cb76a3372e7fb88c':raise ValueError('question hash mismatch')
  if sha(d/'wikipedia_en_all_nopic_2023-09.zim')!=read(S/'zim.json')['sha256']:raise ValueError('archive hash mismatch')
if __name__=='__main__':main()
