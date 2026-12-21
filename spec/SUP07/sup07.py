"""R02-SUP-07: frozen U2 answer rejudging; no generation, retrieval or old-score writes."""
import argparse, ast, collections, csv, hashlib, inspect, json, os, pathlib, re, shutil, subprocess, sys, time, uuid
ROOT=pathlib.Path(os.environ['BT_ROOT']).resolve()
CODE=ROOT/'code'
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
from budget_tree.common import digest, file_hash, save, now
from budget_tree import fanout
from budget_tree.data import load_fanout
REV='d2bb60f543670a542437324bd0da68c6071b7b4e'
MODEL=ROOT/'models/Qwen3-14B/revisions'/REV
HIST=ROOT/'formal/U2/runs/20261202T032742-1a1b511f4b'
METHODS=['S','P','E','A']
def rows(p):
    with open(p,encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]
def emit(p,row):
    with open(p,'a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
def csvout(p,rs):
    rs=list(rs)
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
def git(*a): return subprocess.check_output(['git','-C',str(HERE),*a]).decode().strip()
def source_hashes():
    return {str(p):file_hash(p) for p in [HERE/'sup07.py',HERE/'sup07_analysis.py',HERE/'sup04_model.py',*sorted((CODE/'budget_tree').glob('*.py')),*sorted((CODE/'reference/zhudotexe__fanoutqa/fanoutqa').rglob('norm.py'))]}
def check_sources(frozen):
    for p,h in frozen.items(): assert file_hash(p)==h, 'dependency changed: '+p
def freeze(out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    assert file_hash(CODE/'configs/design-D1.1.json')=='beabc08dedd9be1d8260c5cee6c16cb8c7063d91de62877a5c7ec3526cabc07f'
    hist=json.loads((HIST/'manifest.json').read_text())
    samples,meta=load_fanout(dict(development_filename='fanout-final-dev.json',data_pair_id=hist['data']['data_pair_id']))
    assert meta['sha256']==hist['data']['sha256']=='b62a9797732c716e6b17ba4086f277d154d747ce2fa01614cb76a3372e7fb88c'
    assert meta['pilot_ids']==hist['data']['pilot_ids'] and len(meta['pilot_ids'])==13
    assert meta['ids']==hist['data']['ids']
    test={s['sample_id']:s for s in samples if s['split']=='test'}
    assert len(test)==250 and collections.Counter(s['stratum'] for s in test.values())=={0:83,1:83,2:84}
    allsamples={s['sample_id']:s for s in samples}
    scores=rows(HIST/'scores.jsonl'); episodes=rows(HIST/'episodes.jsonl')
    scoremap={s['episode_id']:s for s in scores}; assert len(scoremap)==len(scores)
    selected=[e for e in episodes if e['sample_id'] in test and e['experiment_config']['method_id'] in METHODS and e['experiment_config']['budget']==32768 and e['experiment_config']['perturbation']=='none' and e['repeat']==1]
    assert len(selected)==1000 and len({(e['sample_id'],e['method_id']) for e in selected})==1000
    salt=uuid.uuid4().hex
    mapping=[]; materials={'validation':[],'formal':[]}
    for e in selected:
        s=test[e['sample_id']]; old=scoremap[e['episode_id']]
        assert e['model_revision']==hist['model']['revision'] and e['original_target']==s['question'] and e['sample_sha256']==s['content_sha256']
        key=digest((salt,e['episode_id']))
        materials['formal'].append(dict(anonymous_key=key,question=s['question'],reference=s['answer'],candidate=e['prediction']))
        mapping.append(dict(anonymous_key=key,phase='formal',sample_id=s['sample_id'],stratum=s['stratum'],method=e['method_id'],episode_id=e['episode_id'],candidate_sha256=digest(e['prediction']),candidate_chars=len(e['prediction']),old_score=old,old_episode=e))
    for sid in meta['pilot_ids']:
        s=allsamples[sid]; assert s['split']=='dev'
        ref=json.dumps(s['answer'],ensure_ascii=False) if isinstance(s['answer'],(list,dict)) else str(s['answer'])
        # Canonicalize only the representation exactly as judge_messages serializes [Expert].
        # fanout.normalize is for string metrics: lemmatizing names changes the control material.
        for role,candidate in [('reference_normalized',ref),('empty','')]:
            key=digest((salt,sid,role))
            materials['validation'].append(dict(anonymous_key=key,question=s['question'],reference=s['answer'],candidate=candidate))
            mapping.append(dict(anonymous_key=key,phase='validation',sample_id=sid,stratum=s['stratum'],candidate_role=role,candidate_sha256=digest(candidate)))
    # Preserve question blocks; use the design's PCG64 permutation over sorted S/P/E/A.
    import numpy as np
    positions={}
    for sid in sorted(test):
        seed=int.from_bytes(hashlib.sha256(('S2.0|R02-SUP-07|'+sid).encode()).digest(),'big')
        for order,i in enumerate(np.random.Generator(np.random.PCG64(seed)).permutation(4)):
            positions[sid,sorted(METHODS)[int(i)]]=order
    bykey={m['anonymous_key']:m for m in mapping}
    for m in mapping:
        if m['phase']=='formal': m['within_block']=positions[m['sample_id'],m['method']]
    materials['formal'].sort(key=lambda m:(bykey[m['anonymous_key']]['sample_id'],bykey[m['anonymous_key']]['within_block']))
    # The evaluator receives only these three texts; keys are tracking IDs, never prompt content.
    for phase in materials:
        ordered=materials[phase] if phase=='formal' else sorted(materials[phase],key=lambda x:x['anonymous_key'])
        for m in ordered: emit(out/(phase+'-materials.jsonl'),m)
    for r in mapping: emit(out/'private-mapping.jsonl',r)
    for phase in materials:
        ids=meta['pilot_ids'] if phase=='validation' else sorted(test)
        csvout(out/(phase+'-samples.csv'),[dict(sample_id=sid,role='dev' if phase=='validation' else 'test',stratum=allsamples[sid]['stratum'],source_file=meta['path'],source_sha256=meta['sha256'],content_sha256=allsamples[sid]['content_sha256'],selection='original load_fanout pilot_ids unchanged' if phase=='validation' else 'original manifest test partition unchanged') for sid in ids])
    for r in rows(HIST/'judge_outputs.jsonl'):
        if r['episode_id'] in {e['episode_id'] for e in selected}: emit(out/'historical-judge-outputs.jsonl',r)
    resource=json.loads((MODEL/'resource-manifest.json').read_text()); assert resource['revision']==REV
    for name,info in resource['files'].items():
        p=MODEL/name; assert p.stat().st_size==info['bytes'] and p.stat().st_mtime_ns==info['mtime_ns'], 'resource metadata changed '+name
    # Hashes of big weights are inherited, not falsely described as rehashed here.
    save(out/'model-resource.json',dict(path=str(MODEL),metadata_check=now(),weight_hashes_recomputed=False,manifest=resource))
    frozen=dict(experiment_id='R02-SUP-07',N=4,created=now(),commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),git_status=git('status','--porcelain'),sources=source_hashes(),historical_sources={str(HIST/f):file_hash(HIST/f) for f in ['manifest.json','episodes.jsonl','scores.jsonl','judge_outputs.jsonl']},model=dict(id='Qwen/Qwen3-14B',revision=REV,tokenizer_revision=REV,dtype='bfloat16',enable_thinking=False,do_sample=False,max_context_tokens=8192,max_new_tokens_judge=256),expected=dict(validation_questions=13,validation=26,formal_questions=250,formal=1000),retry='at most once, technical only, original parser',initial_token_cap=8404992,seed=20261130,bootstrap=10000,formal_started=False)
    frozen['validation_reference_serialization']='unchanged original judge_messages expert serialization; no lexical/string-metric normalization'
    save(out/'config.json',frozen)
    save(out/'matrix.json',dict(experiment_id='R02-SUP-07',formal_M=250,history_model_revision=hist['model']['revision'],history_budget=32768,perturbation='none',repeat=1,new_judge_revision=REV,cells=[{k:v for k,v in m.items() if k not in ['old_score','old_episode']} for m in mapping]))
    save(out/'frozen-hashes.json',{p.name:file_hash(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(dict(frozen=str(out),counts=frozen['expected'])))

class Records:
    def __init__(self,out): self.out=out
    def add(self,kind,**row):
        if kind=='calls': row['call_id']=row['request_id']
        row.update(timestamp=now()); emit(self.out/(kind+'.jsonl'),row); return row

class TechnicalRetryAdapter:
    def __init__(self,model,records): self.model=model; self.records=records; self.cfg=model.cfg
    def prepare(self,messages): return self.model.prepare(messages)
    def call(self,*args,**kwargs):
        # fanout.judge itself owns the only two attempts and the unchanged A-F parser.
        try: return self.model.call(*args,**kwargs)
        except Exception as e:
            self.records.add('technical_errors',episode_id=args[5],error=repr(e),usage_unknown=True)
            self.model.torch.cuda.empty_cache()
            return '',args[0]

def evaluate(frozen,phase,out,resume=False):
    from sup04_model import ShardedModel
    cfg=json.loads((frozen/'config.json').read_text()); check_sources(cfg['sources'])
    for name,h in json.loads((frozen/'frozen-hashes.json').read_text()).items(): assert file_hash(frozen/name)==h
    if not resume: out.mkdir(parents=True,exist_ok=False)
    assert out.is_dir()
    # A killed/incomplete item must be linked via a new attempt, never receive a reset retry allowance.
    done={r['anonymous_key']:r for r in rows(out/'scores.jsonl')} if (out/'scores.jsonl').exists() else {}
    starts=rows(out/'started.jsonl') if (out/'started.jsonl').exists() else []
    assert all(r['anonymous_key'] in done for r in starts), 'interrupted request: use a new linked attempt; no KV checkpoint'
    assert all(r['score_validity']=='valid' for r in done.values()), 'technical missing requires new linked attempt'
    identity=dict(config_sha256=file_hash(frozen/'config.json'),materials_sha256=file_hash(frozen/(phase+'-materials.jsonl')),phase=phase)
    if (out/'identity.json').exists(): assert json.loads((out/'identity.json').read_text())==identity
    else: save(out/'identity.json',identity)
    records=Records(out); start=time.monotonic()
    model=ShardedModel(MODEL,cfg['model'])
    assert all(p.device.type=='cuda' and p.dtype==model.torch.bfloat16 for p in model.model.parameters())
    save(out/'runtime.json',dict(started=now(),load_seconds=time.monotonic()-start,device_map=model.model.hf_device_map,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),python=sys.version,executable=sys.executable,dependencies={n:__import__(n).__version__ for n in ['torch','transformers','numpy','accelerate']},sources=source_hashes()))
    adapter=TechnicalRetryAdapter(model,records)
    for m in rows(frozen/(phase+'-materials.jsonl')):
        key=m['anonymous_key']
        if key in done: continue
        messages=fanout.judge_messages(m['question'],m['reference'],m['candidate'])
        records.add('evaluation_inputs',anonymous_key=key,messages=messages,prompt_sha256=digest(messages),input_tokens=int(adapter.prepare(messages).shape[-1]),candidate_self_identification_not_removed=True)
        records.add('started',anonymous_key=key)
        score=fanout.judge(adapter,dict(question=m['question'],answer=m['reference']),m['candidate'],records,key)
        records.add('scores',anonymous_key=key,**score)
    scores=rows(out/'scores.jsonl'); calls=rows(out/'calls.jsonl') if (out/'calls.jsonl').exists() else []
    save(out/'summary.json',dict(phase=phase,expected=cfg['expected'][phase],valid=sum(s['score_validity']=='valid' for s in scores),technical_missing=sum(s['score_validity']!='valid' for s in scores),calls=len(calls),input_tokens=sum(c.get('input_tokens',0) or 0 for c in calls),output_tokens=sum(c.get('output_tokens',0) or 0 for c in calls),unknown_usage_calls=sum(c.get('output_tokens') is None for c in calls),load_and_evaluation_seconds=time.monotonic()-start,scientific_accuracy_proven=False))
    print((out/'summary.json').read_text())

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('freeze'); a.add_argument('--out',type=pathlib.Path,required=True)
    a=sub.add_parser('evaluate'); a.add_argument('--frozen',type=pathlib.Path,required=True); a.add_argument('--phase',choices=['validation','formal'],required=True); a.add_argument('--out',type=pathlib.Path,required=True); a.add_argument('--resume',action='store_true')
    a=sub.add_parser('analyze'); a.add_argument('--frozen',type=pathlib.Path,required=True); a.add_argument('--results',type=pathlib.Path,required=True); a.add_argument('--out',type=pathlib.Path,required=True)
    args=p.parse_args()
    if args.cmd=='freeze': freeze(args.out)
    elif args.cmd=='evaluate': evaluate(args.frozen,args.phase,args.out,args.resume)
    else:
        from sup07_analysis import analyze
        analyze(args.frozen,args.results,args.out)
if __name__=='__main__': main()
