"""R02-SUP-05 S2.0: fixed U3 dev64 / formal640, independent W/R/V factors."""
import argparse, csv, hashlib, json, os, pathlib, re, shutil, subprocess, sys, time, traceback
import sup02 as b
import numpy as np
from sup04_diagnostics import diagnostics as base_diagnostics
from sup04 import resource
ROOT=b.ROOT; CODE=b.CODE; HERE=pathlib.Path(__file__).resolve().parent
NS=ROOT/'supplement/S2.0/task_2_R02-SUP-05'
MODELS=['14B']; BUDGETS=[32768]
METHODS=[f'W{w}R{r}V{v}' for w in [0,1] for r in [0,1] for v in [0,1]]
HIST=ROOT/'supplement/S1.0/20261205T140300Z/task_2_SUP-02/attempt-0003'
save=b.save

def ids(split):
    return [f'U3-{split}-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,2 if split=='dev' else 11)]

def load_sample(sid):
    p=ROOT/'data/synthetic/D1.1/U3'/(sid+'.json'); s=json.loads(p.read_text())
    assert s['sample_id']==sid and s['unit_id']=='U3' and s['initial_inventory']=={}
    assert s['content_sha256']==b.digest({'goal':s['goal'],'recipes':s['recipes']})
    return s,p

def matrix(split):
    out=[]
    for sid in ids(split):
        seed=int.from_bytes(hashlib.sha256(('S2.0|R02-SUP-05|'+sid).encode()).digest(),'big')
        for order,i in enumerate(np.random.Generator(np.random.PCG64(seed)).permutation(8)):
            arm=METHODS[int(i)]
            out.append(dict(sample_id=sid,model='14B',method_id=arm,arm_id=arm,budget=32768,interface_condition='I1',perturbation='none',repeat=1,within_block=order,cell_id=sid+'__'+arm))
    return out

def git(*args): return subprocess.check_output(['git','-C',str(HERE),*args]).decode().strip()
def sources():
    paths=list(HERE.glob('sup05*.py'))+[HERE/n for n in ['sup01.py','sup02.py','sup04.py','sup04_diagnostics.py','sup04_model.py']]+list((CODE/'budget_tree').glob('*.py'))
    return {str(p):b.file_hash(p) for p in sorted(paths)}
def version(): return dict(platform=b.base_version(),commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),status=git('status','--porcelain'),sources=sources())

def factor_config(cfg):
    cfg=json.loads(json.dumps(cfg))
    for arm in METHODS:
        w,r,v=map(int,[arm[1],arm[3],arm[5]])
        cfg['methods'][arm]=dict(max_depth=cfg['methods']['A']['max_depth'],authorization='difficulty_weighted' if w else 'uniform',recycle=bool(r),reserve_fraction=0.2 if v else 0)
    cfg['model'].update(id='Qwen/Qwen3-14B',revision='d2bb60f543670a542437324bd0da68c6071b7b4e',tokenizer_revision='d2bb60f543670a542437324bd0da68c6071b7b4e')
    return cfg

def policy_audit(cfg):
    sample,_=load_sample(ids('dev')[0]); normalized=[]; prompts={}
    for arm in METHODS:
        w,r,v=map(int,[arm[1],arm[3],arm[5]])
        expected=dict(max_depth=6,authorization='difficulty_weighted' if w else 'uniform',recycle=bool(r),reserve_fraction=.2 if v else 0)
        assert cfg['methods'][arm]==expected
        runner=b.InterfaceRunner(None,cfg,sample,arm,32768,'none',None,'static-policy',b.Craft(sample),interface_condition='I1')
        messages=runner.prompt({'item':sample['goal'],'count':1},0,True)
        prompts[arm]=messages
        normalized.append([dict(messages[0],content=messages[0]['content'].split('Budget policy: ')[0]+'Budget policy: <declared W/R/V factors>.'),messages[1]])
    assert len({b.digest(x) for x in normalized})==1, 'non-factor prompt difference'
    # Estimation remains the common paid management invoke before allocate, including W0.
    from budget_tree.runner import AgentRunner
    import inspect
    node=inspect.getsource(AgentRunner.node)
    assert "self.invoke(messages,account,node,'management')" in node
    assert node.index("self.invoke(messages,account,node,'management')")<node.index('self.children(deps,')
    return dict(prompts=prompts,prompt_hashes={k:b.digest(v) for k,v in prompts.items()},status='static_factor_only_prompt_and_policy_audited_not_inference')

def prepare(a):
    out=pathlib.Path(a.run).resolve()
    if out.parent!=NS or out.exists(): raise ValueError('new unique run under '+str(NS))
    baseline=CODE/'configs/design-D1.1.json'
    assert b.file_hash(baseline)=='beabc08dedd9be1d8260c5cee6c16cb8c7063d91de62877a5c7ec3526cabc07f'
    cfg=factor_config(json.loads(baseline.read_text())); res=resource('14B',cfg); audit=policy_audit(cfg)
    assert (HIST/'I1.txt').read_bytes()==b.tools('I1').encode()
    samples={}
    for split in ['dev','test']:
        for sid in ids(split):
            s,p=load_sample(sid)
            samples[sid]=dict(sample_id=sid,split=split,role='validation' if split=='dev' else 'formal',path=str(p),sha256=b.file_hash(p),content_sha256=s['content_sha256'],stratum=s['stratum'])
    assert len(samples)==88
    out.mkdir(parents=True)
    for d in ['validation','formal','analysis','jobs','source-snapshot']: (out/'attempt-0001'/d).mkdir(parents=True)
    (out/'evidence').mkdir()
    for p in sources():
        src=pathlib.Path(p)
        if src.parent==HERE: shutil.copy2(src,out/'attempt-0001/source-snapshot'/src.name)
    save(out/'config.json',cfg); save(out/'model14-spec.json',dict(revision=cfg['model']['revision'],resources=res))
    (out/'I1.txt').write_bytes((HIST/'I1.txt').read_bytes()); save(out/'policy-audit.json',audit)
    save(out/'validation-matrix.json',matrix('dev')); save(out/'formal-matrix.json',matrix('test')); save(out/'matrix.json',matrix('test'))
    for split,name in [('dev','validation'),('test','formal')]:
        with (out/(name+'-samples.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(next(iter(samples.values())))); w.writeheader(); w.writerows(samples[s] for s in ids(split))
    save(out/'manifest.json',dict(experiment='R02-SUP-05',N=2,design='S2.0',created_at=b.now(),run=str(out),cwd=str(HERE),python=sys.executable,version=version(),config=cfg,samples=samples,resources=res,formal_M=80,validation_M=8,formal_cells=640,validation_cells=64,formal_token_cap=20971520,dev_token_cap=2097152,recovery='skip only complete same-source/config/input scored cells; interrupted or unknown usage: new linked attempt, rerun whole affected comparison, no KV resume',frozen={p.name:b.file_hash(p) for p in out.iterdir() if p.is_file()}))
    print(out)

def verify(out):
    f=json.loads((out/'manifest.json').read_text())
    if sources()!=f['version']['sources'] or b.base_version()!=f['version']['platform']: raise RuntimeError('source/platform drift')
    for n,h in f['frozen'].items():
        if b.file_hash(out/n)!=h: raise RuntimeError('frozen drift '+n)
    for s in f['samples'].values():
        if b.file_hash(s['path'])!=s['sha256']: raise RuntimeError('sample drift')
    return f

def diagnostics(runner,env,rec,ep,c):
    result=base_diagnostics(runner,env,rec,ep,c)
    # Independent event replay includes exact allocation, freeze/return, pre-send authorization.
    from sup05_replay import ledger_replay
    g={k:[x for x in b.rows(rec.path/(k+'.jsonl')) if x['episode_id']==ep] for k in ['calls','budget_events','delegation_events']}
    audit=ledger_replay(g,c['budget'],runner.policy)
    if audit['issues']: raise RuntimeError('ledger replay: '+repr(audit['issues']))
    result['independent_ledger_replay']=dict(issues=[],terminal=audit['terminal'])
    result['diagnostic_version']='SUP05-exact-factor-ledger-and-SUP04-tool-replay'
    return result

def run(a):
    out=pathlib.Path(a.run).resolve(); f=verify(out); cfg=f['config']; res=resource(a.model,cfg)
    cfg=json.loads(json.dumps(cfg))
    if a.model=='14B' and res['revision']!=json.loads((out/'model14-spec.json').read_text())['revision']: raise RuntimeError('14B pin mismatch')
    if a.model=='14B': cfg['model'].update(id='Qwen/Qwen3-14B',revision=res['revision'],tokenizer_revision=res['revision'])
    mat=json.loads((out/('validation-matrix.json' if a.phase=='validation' else 'formal-matrix.json')).read_text())
    links={}
    todo=[c for c in mat if c['model']==a.model and c['budget']==a.budget and c['cell_id'] not in links]
    if a.phase=='formal':
        valid=set()
        for scored in (out/a.attempt/'validation').glob('*/scores.jsonl'):
            vm=json.loads((scored.parent/'manifest.json').read_text())
            if vm['version']!=f['version']: raise RuntimeError('validation source version differs')
            if vm['status']!='finished' or b.rows(scored.parent/'failures.jsonl'): raise RuntimeError('validation has technical failures')
            valid.update(x['cell_id'] for x in b.rows(scored) if x['score_validity']=='valid' and x['ledger_exact'] and x['tool_replay_exact'] and x['independent_ledger_replay']['issues']==[])
        expected={c['cell_id'] for c in json.loads((out/'validation-matrix.json').read_text())}
        if valid!=expected: raise RuntimeError('all fixed64 dev validation scores required; success is not a gate')
    stage=out/a.attempt/a.phase; stage.mkdir(parents=True,exist_ok=True)
    if a.attempt!='attempt-0001' and not a.parent_attempt: raise RuntimeError('new attempt requires explicit parent-attempt')
    if a.parent_attempt and not (out/a.parent_attempt).is_dir(): raise RuntimeError('parent attempt missing')
    completed={}
    for d in stage.iterdir():
        if not d.is_dir() or not d.name.startswith(a.model+'-'+str(a.budget)+'-'): continue
        vm=json.loads((d/'manifest.json').read_text()); assert vm['version']==f['version'] and vm['config']==cfg and vm['status']=='finished', 'existing stage version/config/status mismatch'
        ss={s['cell_id']:s for s in b.rows(d/'scores.jsonl') if s['score_validity']=='valid' and s['ledger_exact'] and s['tool_replay_exact'] and s['independent_ledger_replay']['issues']==[]}
        ee=b.rows(d/'episodes.jsonl'); starts={s['cell_id'] for s in b.rows(d/'cell_starts.jsonl')}
        if b.rows(d/'failures.jsonl') or starts!={e['cell_id'] for e in ee} or any(e['cell_id'] not in ss for e in ee): raise RuntimeError('incomplete/failed attempt: automatic recovery prohibited')
        for e in ee:
            if e['cell_id'] in completed: raise RuntimeError('duplicate cell')
            completed[e['cell_id']]=e
    todo=[c for c in todo if c['cell_id'] not in completed]
    if not todo: print('No pending cells'); return
    import torch
    need=1 if a.model=='8B' else 2
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count()!=need: raise RuntimeError('managed allocation mismatch')
    for device in range(need):
        if torch.cuda.mem_get_info(device)[0]<19456*1024**2: raise RuntimeError('allocated GPU free memory below 19456MiB')
    dest=stage/(a.model+'-'+str(a.budget)+'-'+str(time.time_ns()))
    rec=b.SequencedRecords(dest,dict(global_experiment_id='R02-SUP-05',N=2,run_id=dest.name,phase=a.phase,attempt=a.attempt,model_revision=cfg['model']['revision']))
    meta=dict(version=f['version'],config=cfg,resources=res,cells=todo,status='loading',visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),started_at=b.now(),parent_attempt=a.parent_attempt)
    save(dest/'manifest.json',meta)
    tload=time.monotonic()
    from sup04_model import ShardedModel
    model=ShardedModel(ROOT/'models/Qwen3-14B/revisions/d2bb60f543670a542437324bd0da68c6071b7b4e',cfg['model'])
    meta['load_seconds']=time.monotonic()-tload; meta['device_map']=getattr(model.model,'hf_device_map',{'all':0}); save(dest/'manifest.json',meta)
    for c in todo:
        ep=dest.name+'--'+c['cell_id']; runner=None; t=time.monotonic()
        rec.add('cell_starts',episode_id=ep,**c)
        try:
            for device in range(need):
                torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            sample,_=load_sample(c['sample_id']); env=b.Craft(sample)
            runner=b.InterfaceRunner(model,cfg,sample,c['method_id'],c['budget'],'none',rec,ep,env,interface_condition='I1'); rec.runner=runner
            result=runner.run()
            rec.add('episodes',episode_id=ep,**c,actual_prediction_identity=str(dest)+'#'+ep,historical_reference=False,sample_sha256=sample['content_sha256'],validity='valid',duration_seconds=time.monotonic()-t,gpu_card_seconds=need*(time.monotonic()-t),gpu_peak_bytes=[torch.cuda.max_memory_allocated(d) for d in range(need)],**result)
            score=diagnostics(runner,env,rec,ep,c); rec.add('scores',episode_id=ep,**c,**score)
        except Exception as exc:
            rec.add('failures',episode_id=ep,**c,error=repr(exc),traceback=traceback.format_exc(),known_tokens=runner.ledger.used if runner else 0,usage_status='unknown if failed generation; investigate calls',recovery='no automatic retry')
            raise
    meta.update(status='finished',ended_at=b.now(),gpu_peak_bytes=[torch.cuda.max_memory_allocated(d) for d in range(need)],hold_seconds=time.monotonic()-tload,gpu_card_seconds=need*(time.monotonic()-tload),torch=torch.__version__); save(dest/'manifest.json',meta)


def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(dest='command',required=True)
    for cmd in ['prepare','run','analyze','check']:
        s=sp.add_parser(cmd); s.add_argument('--run',required=True)
        if cmd in ['run','analyze']:
            s.add_argument('--phase',choices=['validation','formal'],required=True); s.add_argument('--attempt',default='attempt-0001')
        if cmd=='run':
            s.add_argument('--model',choices=MODELS,default='14B'); s.add_argument('--budget',type=int,choices=BUDGETS,default=32768); s.add_argument('--parent-attempt')
    a=p.parse_args()
    if a.command=='prepare': prepare(a)
    elif a.command=='check':
        f=verify(pathlib.Path(a.run)); policy_audit(f['config']); print(json.dumps(dict(status='static_checked_no_inference',validation_cells=64,formal_cells=640,resource=resource('14B',f['config']))))
    elif a.command=='run':
        if not a.attempt.startswith('attempt-') or '/' in a.attempt or '..' in a.attempt: raise ValueError('invalid attempt')
        run(a)
        from sup05_analysis import analyze
        analyze(pathlib.Path(a.run),a.attempt,a.phase)
    else:
        from sup05_analysis import analyze
        analyze(pathlib.Path(a.run),a.attempt,a.phase)
if __name__=='__main__': main()
