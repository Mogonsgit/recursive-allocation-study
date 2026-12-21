"""R02-SUP-04: frozen dev128 / formal2560 views; no implicit inference."""
import argparse, csv, hashlib, json, os, pathlib, subprocess, sys, time, traceback
import sup02 as b  # explicit --resource-root consumed by established platform bootstrap
import numpy as np
from sup04_diagnostics import diagnostics
from budget_tree.model import LocalModel
ROOT=b.ROOT; CODE=b.CODE; HERE=pathlib.Path(__file__).resolve().parent
HIST=ROOT/'supplement/S1.0/20261205T140300Z/task_2_SUP-02/attempt-0003'
NS=ROOT/'supplement/S2.0/task_1_R02-SUP-04'
MODELS=['8B','14B']; BUDGETS=[16384,32768]; METHODS=['S','P','E','A']

def save(p,x): b.save(p,x)
def ids(split):
    # Read frozen dev IDs from existing D1.1 config, not synthesized alternative samples.
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    return [f'U1-dev-D{d}-W{w}-H{h}-0001' for d in [2,4] for w in [2,3] for h in [1,4]] if split=='dev' else [f'U1-test-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,21)]
def matrix(split):
    out=[]
    for sid in ids(split):
        arms=sorted((m,a,k) for m in MODELS for a in METHODS for k in BUDGETS)
        seed=int.from_bytes(hashlib.sha256(('S2.0|R02-SUP-04|'+sid).encode()).digest(),'big')
        for order,i in enumerate(np.random.Generator(np.random.PCG64(seed)).permutation(len(arms))):
            m,a,k=arms[int(i)]
            out.append(dict(sample_id=sid,model=m,method_id=a,arm_id=a,budget=k,interface_condition='I1',perturbation='none',repeat=1,within_block=order,cell_id=f'{sid}__{m}-{a}-{k}'))
    return out

def sources():
    return {str(p):b.file_hash(p) for p in sorted(list(HERE.glob('sup04*.py'))+[HERE/'sup02.py']+list((CODE/'budget_tree').glob('*.py')))}
def git(*args): return subprocess.check_output(['git','-C',str(HERE),*args]).decode().strip()
def version(): return dict(platform=b.base_version(),commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),status=git('status','--porcelain'),sources=sources())

def historical_audit(cfg):
    """Fail closed for the entire historical block; scores never select reuse."""
    report=dict(decision='replace_all_320',reasons=[],links={},evidence={})
    try:
        mf=json.loads((HIST/'manifest.json').read_text()); run=HIST/'formal/attempt-0003-formal-w0'
        for p in [HIST/'manifest.json',HIST/'config.json',HIST/'I1.txt',run/'manifest.json']+[run/(s+'.jsonl') for s in b.STREAMS if (run/(s+'.jsonl')).exists()]: report['evidence'][str(p)]=b.file_hash(p)
        assert json.loads((HIST/'config.json').read_text())==cfg, 'config mismatch'
        assert (HIST/'I1.txt').read_bytes()==b.tools('I1').encode(), 'I1 bytes mismatch'
        assert mf['entry_sha256']==b.file_hash(HERE/'sup02.py'), 'SUP-02 runtime source differs'
        for n,h in mf['source_files'].items(): assert b.file_hash(CODE/'budget_tree'/n)==h, 'runtime drift: '+n
        eps={e['cell_id']:e for e in b.rows(run/'episodes.jsonl')}; scores={s['cell_id']:s for s in b.rows(run/'scores.jsonl')}
        streams={k:{} for k in ['calls','tool_events','budget_events']}
        for kind in streams:
            for row in b.rows(run/(kind+'.jsonl')): streams[kind].setdefault(row['episode_id'],[]).append(row)
        for sid in b.sample_ids():
            sample,_=b.load_sample(sid)
            for arm in METHODS:
                key=sid+'__'+arm+'-I1'; e=eps[key]; s=scores[key]; ep=e['episode_id']
                assert e['validity']=='valid' and s['score_validity']=='valid' and e['sample_sha256']==sample['content_sha256']
                assert e['budget']==32768 and e['repeat']==1 and e['perturbation']=='none'
                calls=streams['calls'].get(ep,[]); tools=streams['tool_events'].get(ep,[]); events=streams['budget_events'].get(ep,[])
                assert calls and all(c['status']=='completed' and c['model_revision']==cfg['model']['revision'] and c['messages'][0]['content'].startswith(b.tools('I1')) and c['input_template_sha256']==b.digest(c['messages']) for c in calls)
                charges={x['request_id']:x['amount'] for x in events if x['event']=='charge'}
                assert len(charges)==len(calls) and all(charges[c['request_id']]==c['input_tokens']+c['output_tokens'] for c in calls)
                assert sum(charges.values())==e['actual_tokens']==s['actual_tokens'] and e['actual_tokens']<=32768
                env=b.Craft(sample)
                for t in tools: assert env.step(t['action'])==t['result'], 'tool replay mismatch'
                assert int(env.complete())==s['main_score'] and s['ledger_exact'] and s['tool_replay_exact']
                assert sum(not v for v in env.branch_state().values())/len(env.branch_state())==s['necessary_branch_unfinished_rate'], 'historical branch semantics mismatch'
                cell=f'{sid}__8B-{arm}-32768'
                report['links'][cell]=dict(actual_prediction_identity=str(run)+'#'+ep,historical_reference=True,original_validation=e['validation'],episode_id=ep,run=str(run),score_record_id=s['record_id'])
        assert len(report['links'])==320
        report['decision']='reuse_320'
    except Exception as exc:
        report['reasons'].append(repr(exc)); report['links']={}
    return report

def prepare(a):
    out=pathlib.Path(a.run).resolve()
    if out.parent!=NS or out.exists(): raise ValueError('new UTC run directory required under '+str(NS))
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text()); assert b.file_hash(CODE/'configs/design-D1.1.json')=='beabc08dedd9be1d8260c5cee6c16cb8c7063d91de62877a5c7ec3526cabc07f'
    samples={}
    for split in ['dev','test']:
        for sid in ids(split):
            s,p=b.load_sample(sid); samples[sid]=dict(sample_id=sid,split=split,role='validation' if split=='dev' else 'formal',path=str(p),sha256=b.file_hash(p),content_sha256=s['content_sha256'],stratum=s['stratum'])
    assert len(ids('dev'))==8 and len(samples)==168
    b.resource_check(cfg)
    reuse=historical_audit(cfg); out.mkdir(parents=True)
    for d in ['attempt-0001/validation','attempt-0001/formal','attempt-0001/analysis','attempt-0001/jobs','attempt-0001/source-snapshot','evidence']: (out/d).mkdir(parents=True)
    import shutil
    for src in HERE.glob('sup04*.py'): shutil.copy2(src,out/'attempt-0001/source-snapshot'/src.name)
    model_spec=json.loads((NS/'resources/14B-spec-d2bb60f.json').read_text())
    if model_spec['revision']!='d2bb60f543670a542437324bd0da68c6071b7b4e': raise RuntimeError('14B specification pin mismatch')
    save(out/'model14-spec.json',model_spec); save(out/'config.json',cfg); (out/'I1.txt').write_bytes((HIST/'I1.txt').read_bytes())
    assert (out/'I1.txt').read_bytes()==b.tools('I1').encode()
    save(out/'validation-matrix.json',matrix('dev')); save(out/'formal-matrix.json',matrix('test')); save(out/'history-audit.json',reuse)
    with (out/'validation-samples.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','split','role','path','sha256','content_sha256','stratum']); w.writeheader(); w.writerows([samples[s] for s in ids('dev')])
    with (out/'formal-samples.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','split','role','path','sha256','content_sha256','stratum']); w.writeheader(); w.writerows([samples[s] for s in ids('test')])
    save(out/'matrix.json',matrix('test'))
    save(out/'manifest.json',dict(experiment='R02-SUP-04',N=1,created_at=b.now(),run=str(out),cwd=str(HERE),python=sys.executable,version=version(),samples=samples,config=cfg,formal_M=160,validation_M=8,formal_views=2560,count_discrepancy='design says 32 cells, explicit 2x4x2=16; 2560 views retained',configurations=16,new_formal=2240 if reuse['links'] else 2560,formal_token_cap=52428800 if reuse['links'] else 62914560,dev_token_cap=3145728,history_decision=reuse['decision'],recovery='same source/config/input hashes: skip only fully scored cells; interrupted/unknown-usage blocks require investigation and new linked attempt, no KV resume',frozen={p.name:b.file_hash(p) for p in out.iterdir() if p.is_file()}))
    print(out)

def verify(out):
    f=json.loads((out/'manifest.json').read_text())
    if sources()!=f['version']['sources'] or b.base_version()!=f['version']['platform']: raise RuntimeError('source/platform drift')
    for name,h in f['frozen'].items():
        if b.file_hash(out/name)!=h: raise RuntimeError('frozen drift '+name)
    for s in f['samples'].values():
        if b.file_hash(s['path'])!=s['sha256']: raise RuntimeError('sample drift')
    return f

def resource(model,cfg):
    if model=='8B': return b.resource_check(cfg)
    p=ROOT/'models/Qwen3-14B/revisions/d2bb60f543670a542437324bd0da68c6071b7b4e'; r=json.loads((p/'resource-manifest.json').read_text())
    for n,x in r['files'].items():
        st=(p/n).stat()
        if st.st_size!=x['bytes'] or st.st_mtime_ns!=x['mtime_ns']: raise RuntimeError('14B resource drift '+n)
    if json.loads((p/'config.json').read_text())['num_hidden_layers']!=40: raise RuntimeError('14B layer map mismatch')
    if r['revision']!='d2bb60f543670a542437324bd0da68c6071b7b4e': raise RuntimeError('14B fixed revision mismatch')
    return dict(path=str(p),revision=r['revision'],tokenizer_revision=r['revision'],resource_manifest_sha256=b.file_hash(p/'resource-manifest.json'))

def run(a):
    out=pathlib.Path(a.run).resolve(); f=verify(out); cfg=f['config']; res=resource(a.model,cfg)
    cfg=json.loads(json.dumps(cfg))
    if a.model=='14B' and res['revision']!=json.loads((out/'model14-spec.json').read_text())['revision']: raise RuntimeError('14B pin mismatch')
    if a.model=='14B': cfg['model'].update(id='Qwen/Qwen3-14B',revision=res['revision'],tokenizer_revision=res['revision'])
    mat=json.loads((out/('validation-matrix.json' if a.phase=='validation' else 'formal-matrix.json')).read_text())
    links=json.loads((out/'history-audit.json').read_text())['links'] if a.phase=='formal' else {}
    todo=[c for c in mat if c['model']==a.model and c['budget']==a.budget and c['cell_id'] not in links]
    if a.phase=='formal':
        valid=set()
        for scored in (out/a.attempt/'validation').glob('*/scores.jsonl'):
            vm=json.loads((scored.parent/'manifest.json').read_text())
            if vm['version']!=f['version']: raise RuntimeError('validation source version differs')
            if vm['status']!='finished' or b.rows(scored.parent/'failures.jsonl'): raise RuntimeError('validation has technical failures')
            valid.update(x['cell_id'] for x in b.rows(scored) if x['score_validity']=='valid' and x['ledger_exact'] and x['tool_replay_exact'])
        expected={c['cell_id'] for c in json.loads((out/'validation-matrix.json').read_text())}
        if valid!=expected: raise RuntimeError('all fixed128 dev validation scores required; success is not a gate')
    stage=out/a.attempt/a.phase; stage.mkdir(parents=True,exist_ok=True)
    if a.attempt!='attempt-0001' and not a.parent_attempt: raise RuntimeError('new attempt requires explicit parent-attempt')
    if a.parent_attempt and not (out/a.parent_attempt).is_dir(): raise RuntimeError('parent attempt missing')
    completed={}
    for d in stage.iterdir():
        if not d.is_dir() or not d.name.startswith(a.model+'-'+str(a.budget)+'-'): continue
        ss={s['cell_id']:s for s in b.rows(d/'scores.jsonl') if s['score_validity']=='valid'}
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
    rec=b.SequencedRecords(dest,dict(global_experiment_id='R02-SUP-04',N=1,run_id=dest.name,phase=a.phase,attempt=a.attempt,model_revision=cfg['model']['revision']))
    meta=dict(version=f['version'],config=cfg,resources=res,cells=todo,status='loading',visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),started_at=b.now(),parent_attempt=a.parent_attempt)
    save(dest/'manifest.json',meta)
    tload=time.monotonic()
    if a.model=='8B': model=LocalModel(ROOT/'models/Qwen3-8B',cfg['model'])
    else:
        from sup04_model import ShardedModel
        model=ShardedModel(ROOT/'models/Qwen3-14B/revisions/d2bb60f543670a542437324bd0da68c6071b7b4e',cfg['model'])
    meta['load_seconds']=time.monotonic()-tload; meta['device_map']=getattr(model.model,'hf_device_map',{'all':0}); save(dest/'manifest.json',meta)
    for c in todo:
        ep=dest.name+'--'+c['cell_id']; runner=None; t=time.monotonic()
        rec.add('cell_starts',episode_id=ep,**c)
        try:
            for device in range(need):
                torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            sample,_=b.load_sample(c['sample_id']); env=b.Craft(sample)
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
        if cmd=='analyze': s.add_argument('--attempt',default='attempt-0001')
        if cmd=='run':
            s.add_argument('--phase',choices=['validation','formal'],required=True); s.add_argument('--model',choices=MODELS,required=True); s.add_argument('--budget',type=int,choices=BUDGETS,required=True); s.add_argument('--attempt',default='attempt-0001'); s.add_argument('--parent-attempt')
    a=p.parse_args()
    if a.command=='prepare': prepare(a)
    elif a.command=='run':
        if not a.attempt.startswith('attempt-') or '/' in a.attempt or '..' in a.attempt: raise ValueError('invalid attempt')
        run(a)
    elif a.command=='check':
        f=verify(pathlib.Path(a.run)); print(json.dumps(dict(status='static_frozen_inputs_checked_no_inference',validation_cells=128,formal_cells=2560,history=f['history_decision'],resources={m:resource(m,f['config']) for m in MODELS})))
    else:
        from sup04_analysis import analyze
        analyze(pathlib.Path(a.run),a.attempt)
if __name__=='__main__': main()
