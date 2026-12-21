"""Frozen SUP-02 S1.0 matrix. No data generation; no changes to tool/ledger semantics."""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np
# Bootstrap explicit resource binding before importing the existing platform.
_boot=argparse.ArgumentParser(add_help=False)
_boot.add_argument('--resource-root', required=True)
_bound, _rest=_boot.parse_known_args()
sys.argv=[sys.argv[0]]+_rest
RESOURCE_ROOT=pathlib.Path(_bound.resource_root).resolve()
sys.path.insert(0,str(RESOURCE_ROOT/'code'))
from budget_tree.common import CODE, ROOT, Records, digest, file_hash, now, save, version as base_version
if ROOT.resolve()!=RESOURCE_ROOT: raise RuntimeError('resource-root binding mismatch')
ENTRY=pathlib.Path(__file__).resolve()
def version():
    def git(*args):
        return subprocess.check_output(['git','-C',str(ENTRY.parent),*args]).decode().strip()
    return dict(platform=base_version(), entry_sha256=file_hash(ENTRY),
        supplemental_commit=git('rev-parse','HEAD'), supplemental_branch=git('branch','--show-current'),
        supplemental_status=git('status','--porcelain'))
from budget_tree.data import Craft
from budget_tree.runner import AgentRunner, TOOLS, policy

ORIGINAL = '7bfe92e72fa9489dbf6bf1da30843fc8bb87e919'
EXAMPLE = 'Quantity example: get with count=5 obtains five primitive units. A craft action produces only one unit even if count=5 is present. To obtain five crafted units, issue five separate craft actions across responses; each response still allows at most four actions. Check the inventory returned after every action. Extra count fields never create extra crafted units.'
ANCHOR = 'craft makes exactly ONE product per action and consumes its recipe. No loops or batch crafting.'
ARMS = sorted(m+'-'+i for m in ['S','P','E','A'] for i in ['I0','I1'])
STREAMS = ['calls','tool_events','budget_events','delegation_events','node_results','protocol_events','episodes','scores','failures']
DEV = ['U1-dev-D2-W2-H1-0001','U1-dev-D4-W3-H4-0001']


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []


def sample_ids():
    return [f'U1-test-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,11)]


def tools(condition):
    if condition not in ['I0','I1']: raise ValueError(condition)
    if TOOLS.count(ANCHOR)!=1: raise RuntimeError('Original prompt anchor changed')
    return TOOLS if condition=='I0' else TOOLS.replace(ANCHOR,ANCHOR+'\n'+EXAMPLE)


class InterfaceRunner(AgentRunner):
    def __init__(self,*a,interface_condition,**kw):
        super().__init__(*a,**kw)
        self.interface_condition=interface_condition

    def prompt(self,*a,**kw):
        messages=super().prompt(*a,**kw)
        if not messages[0]['content'].startswith(TOOLS): raise RuntimeError('prompt drift')
        messages[0]['content']=tools(self.interface_condition)+messages[0]['content'][len(TOOLS):]
        return messages


class SequencedRecords(Records):
    """One writer per worker; sequence is monotonic across streams in each episode."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.seq=collections.Counter()
        self.requests={}
        self.runner=None

    def add(self,kind,**record):
        ep=record.get('episode_id')
        if self.runner is not None and kind in ['tool_events','budget_events']:
            ledger=self.runner.ledger
            record['account_snapshot']=dict(wallet=dict(ledger.wallet),protected=dict(ledger.protected),
                frozen=ledger.frozen,global_remaining=ledger.global_remaining(),used=ledger.used,
                necessary_state=self.runner.env.branch_state())
        if ep:
            self.seq[ep]+=1
            record['event_seq']=self.seq[ep]
            node=record.get('node_id',record.get('node'))
            if kind=='calls' and record.get('status')=='completed':
                self.requests[ep,node]=record['request_id']
            if kind in ['tool_events','protocol_events','node_results']:
                record.setdefault('request_id',self.requests.get((ep,node)))
        return super().add(kind,**record)


def load_sample(sid):
    p=ROOT/'data/synthetic/D1.1/U1'/(sid+'.json')
    s=json.loads(p.read_text(encoding='utf-8'))
    if s['sample_id']!=sid or s['unit_id']!='U1' or s['initial_inventory']!={} or s['content_sha256']!=digest({'goal':s['goal'],'recipes':s['recipes']}):
        raise RuntimeError('Frozen sample identity mismatch: '+sid)
    return s,p


def ordered_matrix(ids):
    result=[]
    for block,sid in enumerate(ids):
        seed=int.from_bytes(hashlib.sha256(('S1.0|SUP-02|'+sid).encode()).digest(),'big')
        for k,idx in enumerate(np.random.Generator(np.random.PCG64(seed)).permutation(8)):
            arm=ARMS[int(idx)];m,i=arm.split('-')
            result.append(dict(sample_id=sid,arm_id=arm,method_id=m,interface_condition=i,budget=32768,
                               perturbation='none',repeat=1,block=block,within_block=k,
                               cell_id=sid+'__'+arm,validation=sid.endswith('-0001') and '-test-' in sid))
    return result


def resource_check(cfg):
    model=ROOT/'models/Qwen3-8B'
    acq=json.loads((model/'acquisition.json').read_text())
    res=json.loads((model/'resource-manifest.json').read_text())
    if acq['revision']!=cfg['model']['revision'] or cfg['model']['revision']!='b968826d9c46dd6066d109eabc6255188de91218': raise RuntimeError('revision mismatch')
    expected={r['rfilename']:r['lfs']['sha256'] for r in acq['files']}
    for n,meta in res['files'].items():
        p=model/n
        if p.stat().st_size!=meta['bytes'] or p.stat().st_mtime_ns!=meta['mtime_ns']: raise RuntimeError('resource metadata changed: '+n)
        if n in expected and expected[n]!=meta['sha256']: raise RuntimeError('recorded weight hash differs: '+n)
    return dict(path=str(model),acquisition_sha256=file_hash(model/'acquisition.json'),resource_manifest_sha256=file_hash(model/'resource-manifest.json'),verification='recorded hashes + current size/mtime; weights not rehashed')


def prepare(a):
    out=pathlib.Path(a.attempt).resolve()
    allowed=ROOT/'supplement/S1.0'
    if not (out.name.startswith('attempt-') and out.name[8:].isdigit()) or out.parent.name!='task_2_SUP-02': raise ValueError('use UTC/task_2_SUP-02/attempt-0001')
    if allowed not in out.parents: raise ValueError('attempt must be under '+str(allowed))
    if out.exists(): raise FileExistsError(out)
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    allids=sample_ids()+DEV
    samples={}
    for sid in allids:
        s,p=load_sample(sid)
        samples[sid]=dict(path=str(p),sha256=file_hash(p),content_sha256=s['content_sha256'],stratum=s['stratum'])
    original=ROOT/'formal/U1/runs/20261202T032742-e7c846b8f5/manifest.json'
    historical=json.loads(original.read_text())
    old_episodes=original.parent/'episodes.jsonl'
    old_hashes=collections.defaultdict(set)
    for e in rows(old_episodes):
        if e['sample_id'] in samples: old_hashes[e['sample_id']].add(e['sample_sha256'])
    for sid in sample_ids():
        if old_hashes[sid]!={samples[sid]['content_sha256']}: raise RuntimeError('historical frozen content mismatch: '+sid)
    resources=resource_check(cfg)
    out.mkdir(parents=True)
    for d in ['dev-smoke','validation','formal','analysis','jobs','source']: (out/d).mkdir()
    (out/'source'/ENTRY.name).write_bytes(ENTRY.read_bytes())
    save(out/'config.json',cfg)
    save(out/'matrix.json',ordered_matrix(sample_ids()))
    save(out/'dev-matrix.json',ordered_matrix(DEV))
    for i in ['I0','I1']: (out/(i+'.txt')).write_text(tools(i),encoding='utf-8')
    val=[x for x in sample_ids() if x.endswith('-0001')]
    manifest=dict(task_id='SUP-02',N=2,design='S1.0',created_at=now(),attempt=str(out),resource_root=str(ROOT),cwd=str(CODE),
                  original_commit=ORIGINAL,actual_version=version(),parent_attempt=a.parent_attempt,validation_purpose=a.validation_purpose,model=cfg['model'],resources=resources,
                  historical_manifest=dict(path=str(original),sha256=file_hash(original),version=historical['actual_version']),
                  historical_episodes=dict(path=str(old_episodes),sha256=file_hash(old_episodes)),
                  original_bundle_index='not provided; direct remote source index used',samples=samples,
                  formal_M=80,formal_cells=640,validation_ids=val,validation_cells=64,validation_in_formal=a.validation_purpose=='rolling',
                  dev_ids=DEV,dev_cells=16,formal_token_cap=20971520,dev_token_cap=524288,judge_token_cap=0,
                  config_sha256=file_hash(CODE/'configs/design-D1.1.json'),
                  frozen_files={n:file_hash(out/n) for n in ['config.json','matrix.json','dev-matrix.json','I0.txt','I1.txt']},
                  source_files={p.name:file_hash(p) for p in sorted((CODE/'budget_tree').glob('*.py'))},
                  recovery='skip completed cells only, using identical version and worker count; no automatic retry of interrupted/technical cells; unknown usage blocks recovery',
                  validation_order='formal rolls by stratum: j1 eight arms checked before j2..10; standalone validation selects only fixed64; --stratum allows rolling orchestration', entry_path=str(ENTRY), entry_sha256=file_hash(ENTRY))
    save(out/'manifest.json',manifest)
    print(json.dumps(dict(attempt=str(out),status='prepared_not_inferred',validation_cells=64)))


def verify(out):
    f=json.loads((out/'manifest.json').read_text())
    if version()!=f['actual_version']: raise RuntimeError('checkout differs from frozen version')
    for n,h in f['source_files'].items():
        if file_hash(CODE/'budget_tree'/n)!=h: raise RuntimeError('platform source drift: '+n)
    if file_hash(ENTRY)!=f['entry_sha256']: raise RuntimeError('supplement source drift')
    for n,h in f['frozen_files'].items():
        if file_hash(out/n)!=h: raise RuntimeError('frozen file drift: '+n)
    for sid,meta in f['samples'].items():
        _,p=load_sample(sid)
        if file_hash(p)!=meta['sha256']: raise RuntimeError('sample drift: '+sid)
    resource_check(json.loads((out/'config.json').read_text()))
    return f


def diagnostics(runner,env,rec,episode,config):
    """SUP-01 definitions, now exact cross-stream order and explicit replay evidence."""
    seq=lambda kind: [x for x in rows(rec.path/(kind+'.jsonl')) if x['episode_id']==episode]
    calls=seq('calls'); events=seq('budget_events'); tools_=seq('tool_events'); nodes=seq('node_results')
    for c in calls:
        text=c['messages'][0]['content']
        if not text.startswith(tools(config['interface_condition'])): raise RuntimeError('actual input prompt drift')
        if config['interface_condition']=='I0' and EXAMPLE in text: raise RuntimeError('I1 leakage')
        if c['output_tokens']>c['output_limit'] or c['input_template_sha256']!=digest(c['messages']): raise RuntimeError('call usage/template mismatch')
    charges={e['request_id']:e for e in events if e['event']=='charge'}
    if len(charges)!=len(calls): raise RuntimeError('request/charge cardinality mismatch')
    for c in calls:
        if charges[c['request_id']]['amount']!=c['input_tokens']+c['output_tokens']: raise RuntimeError('request usage mismatch')
    replay=Craft(runner.sample)
    for t in tools_:
        if replay.step(t['action'])!=t['result']: raise RuntimeError('tool replay mismatch')
    if replay.stock!=env.stock: raise RuntimeError('terminal inventory mismatch')
    charged=sum(e['amount'] for e in events if e['event']=='charge')
    usage=sum(c['input_tokens']+c['output_tokens'] for c in calls if c['status']=='completed')
    if charged!=usage or charged!=runner.ledger.used or sum(runner.ledger.wallet.values())+runner.ledger.frozen+charged!=32768:
        raise RuntimeError('ledger/usage conservation mismatch')
    goals={n['node_id']:n['goal']['item'] for n in runner.nodes}
    def contains(product,item):
        return product==item or any(contains(x,item) for x in env.recipes.get(product,{}) if x in env.recipes)
    denies=[e for e in events if e['event']=='deny']
    local=any(d['reason']=='subtree_budget' and any(not v and contains(b,goals.get(d['node'],'')) for b,v in d['necessary_state'].items()) for d in denies)
    global_=any(d['reason']=='global_budget' and not all(d['necessary_state'].values()) for d in denies)
    integration=any(all(d['necessary_state'].values()) for d in denies)
    opportunities=[]
    for d in denies:
        prior=[t for t in tools_ if t['event_seq']<d['event_seq']]
        done=prior[-1]['result']['inventory'].get(runner.sample['goal'],0)>0 if prior else False
        opportunities.append(all(d['necessary_state'].values()) and not done and d['node']=='root')
    premature=[]
    for n in nodes:
        if n['reason']!='model_stopped': continue
        prior=[t for t in tools_ if t['event_seq']<n['event_seq']]
        inv=prior[-1]['result']['inventory'] if prior else {}
        premature.append(inv.get(n['goal']['item'],0)<n['goal']['count'])
    craft=[t for t in tools_ if t['action'].get('tool')=='craft']
    count_gt1=[t for t in craft if isinstance(t['action'].get('count'),(int,float)) and t['action']['count']>1]
    from budget_tree.analysis import cost_role as legacy_cost_role
    def cost_role(c,parents):
        from budget_tree.common import parse_json
        if c.get('role')=='management': return 'management'
        try:
            obj=parse_json(c.get('response') or '')
        except ValueError: return 'unknown'
        if not any(k in obj for k in ['children','weights','note','actions','tool','final']): return 'unknown'
        return legacy_cost_role(c,parents)
    parents={n['parent_id'] for n in runner.nodes if n['parent_id'] is not None}
    roles={role:sum(c['input_tokens']+c['output_tokens'] for c in calls if cost_role(c,parents)==role) for role in ['management','execution','mixed','unknown']}
    role_io={r:{io:sum(c[io+'_tokens'] for c in calls if cost_role(c,parents)==r) for io in ['input','output']} for r in ['management','execution','mixed','unknown']}
    milestone=None
    for t in tools_:
        snap=t.get('account_snapshot')
        if snap and all(snap['necessary_state'].values()):
            milestone=dict(event_seq=t['event_seq'],record_id=t['record_id'],parent_available=snap['wallet'].get('root'),parent_protected=snap['protected'].get('root',0),other_active_subtree_balances={k:v for k,v in snap['wallet'].items() if k!='root' and v},**snap);break
    nonroot=[n for n in runner.nodes if n['node_id']!='root']
    coverage={b['item']:any(contains(n['goal']['item'],b['item']) or contains(b['item'],n['goal']['item']) for n in nonroot) for b in runner.sample['necessary_branches']}
    return dict(milestone_balances=milestone,role_tokens_io=role_io,
                planned_branch_coverage=coverage,actual_tree=runner.nodes,root_direct_complete=env.complete() and not nonroot,
                root_stop_reason=next((n['reason'] for n in nodes if n['node_id']=='root'),None),
                craft_count_gt1_actions=len(count_gt1),craft_count_gt1_action_rate=len(count_gt1)/len(craft) if craft else None,
                all_invalid_actions=sum(not t['result']['ok'] for t in tools_),
                main_score=int(env.complete()),environment_reward=int(env.complete()),score_validity='valid',
                necessary_branch_unfinished_rate=sum(not v for v in env.branch_state().values())/len(env.branch_state()),
                starvation_local_necessary_branch=local,starvation_global_necessary_branch=global_,starvation_integration=integration,
                root_integration_opportunity_denied=any(opportunities),strict_integration_call_denied=None if any(opportunities) else False,
                strict_intent_rule='unsent model intent unknown; opportunity is not strict intent',final_without_goal=any(premature),
                craft_count_gt1=bool(count_gt1),craft_actions=len(craft),successful_craft_actions=sum(t['result']['ok'] for t in craft),
                invalid_craft_rate=sum(not t['result']['ok'] for t in craft)/len(craft) if craft else None,
                no_craft_actions=not craft,actual_tokens=charged,role_tokens=roles,ledger_exact=True,tool_replay_exact=True,
                quantity_evidence=[dict(record_id=t['record_id'],event_seq=t['event_seq'],action=t['action'],result=t['result']) for t in count_gt1],
                denial_evidence=[dict(record_id=d['record_id'],event_seq=d['event_seq'],reason=d['reason'],node=d['node'],state=d['necessary_state'],account_snapshot=d.get('account_snapshot'),associated_unfinished_branches=[b for b,v in d['necessary_state'].items() if not v and contains(b,goals.get(d['node'],''))] if d['node'] in goals else None) for d in denies],
                original_diagnostics=dict(starvation_local_necessary_branch=local,starvation_global_necessary_branch=global_,starvation_integration=integration),
                diagnostic_version='SUP-02-exact-event-snapshots-v2')


def execute(a):
    out=pathlib.Path(a.attempt).resolve(); f=verify(out)
    if f.get('validation_purpose')=='debug' and a.phase=='formal': raise RuntimeError('debug validation cannot become formal; create separately frozen formal attempt')
    cfg=json.loads((out/'config.json').read_text())
    stage='dev-smoke' if a.phase=='dev' else a.phase
    matrix=json.loads((out/('dev-matrix.json' if a.phase=='dev' else 'matrix.json')).read_text())
    if a.phase=='validation': matrix=[c for c in matrix if c['validation']]
    if a.stratum is not None: matrix=[c for c in matrix if c['block']//10==a.stratum]
    if a.worker_count!=1 or a.worker_index!=0: raise ValueError('this release uses one single-card worker to enforce rolling validation gates; no parallel dispatch')
    if a.phase=='validation' and a.stratum is None and f.get('validation_purpose')!='debug': raise ValueError('rolling validation requires --stratum 0..7; complete each stratum formal before next validation')
    run_id=f'{out.name}-{a.phase}-w{a.worker_index}'
    dest=out/stage/run_id
    # A phase shares completed cells with earlier validation/formal prefixes.
    completed={}
    for d in [d for st in (['dev-smoke'] if a.phase=='dev' else ['validation','formal']) for d in (out/st).glob('*/')]:
        for e in rows(d/'episodes.jsonl'):
            if e['cell_id'] in completed: raise RuntimeError('duplicate cell evidence')
            completed[e['cell_id']]=e
        scored={s['cell_id'] for s in rows(d/'scores.jsonl') if s['score_validity']=='valid'}
        if any(e['cell_id'] not in scored for e in rows(d/'episodes.jsonl')): raise RuntimeError('unscored prediction retained; score offline before continuation')
        for c in rows(d/'calls.jsonl'):
            if c.get('status')=='technical_failure': raise RuntimeError('unknown usage: recovery requires investigation, cannot reset budget')
        if rows(d/'failures.jsonl'): raise RuntimeError('technical failure retained; automatic retry disabled')
        started={x['cell_id'] for x in rows(d/'cell_starts.jsonl')}
        ended={x['cell_id'] for x in rows(d/'episodes.jsonl')}
        if started-ended: raise RuntimeError('interrupted cell: no automatic recovery or budget reset')
        meta=json.loads((d/'manifest.json').read_text())
        if meta['worker_count']!=a.worker_count: raise RuntimeError('worker partition is frozen')
    if a.phase!='dev' and a.stratum is not None and f.get('validation_purpose')!='debug':
        previous=[c['cell_id'] for c in ordered_matrix(sample_ids()) if c['block']//10<a.stratum]
        if any(k not in completed for k in previous): raise RuntimeError('previous strata must finish before this stratum validation/formal')
    if a.phase!='dev':
        devscores=[s for d in (out/'dev-smoke').glob('*/') for s in rows(d/'scores.jsonl')]
        if len(devscores)!=16 or any(s['score_validity']!='valid' for s in devscores): raise RuntimeError('16 valid dev smoke cells required; success rate is not a gate')
    todo=[c for c in matrix if c['block']%a.worker_count==a.worker_index and c['cell_id'] not in completed]
    if not todo: print('No pending cells; no model loaded'); return
    if dest.exists(): dest=dest.with_name(dest.name+'-continuation-'+str(time.time_ns()))
    identity=dict(task_id='SUP-02',N=2,unit_id='U1',run_id=dest.name,actual_version=f['actual_version'])
    rec=SequencedRecords(dest,identity)
    save(dest/'manifest.json',dict(**identity,phase=a.phase,worker_index=a.worker_index,worker_count=a.worker_count,attempt=str(out),started_at=now(),status='loading',cells=todo,environment=dict(python=sys.version,executable=sys.executable,visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'))))
    from budget_tree.model import LocalModel
    model=LocalModel(ROOT/'models/Qwen3-8B',cfg['model'])
    for c in todo:
        ep=dest.name+'--'+c['cell_id']; runner=None;t=time.monotonic()
        rec.add('cell_starts',episode_id=ep,**c)
        try:
            sample,_=load_sample(c['sample_id']); env=Craft(sample)
            runner=InterfaceRunner(model,cfg,sample,c['method_id'],32768,'none',rec,ep,env,interface_condition=c['interface_condition'])
            rec.runner=runner
            result=runner.run()
            rec.add('episodes',episode_id=ep,**c,experiment_config={k:c[k] for k in ['method_id','interface_condition','budget','perturbation','repeat']},sample_sha256=sample['content_sha256'],validity='valid',duration_seconds=time.monotonic()-t,**result)
            score=diagnostics(runner,env,rec,ep,c)
            rec.add('scores',episode_id=ep,**c,**score)
            if c['validation']:
                save(out/'validation'/(c['cell_id']+'.json'),dict(cell_id=c['cell_id'],episode_id=ep,run_dir=str(dest),score=score,canonical_episode=str(dest),formal_inclusion=f['validation_in_formal']))
        except Exception as exc:
            rec.add('failures',episode_id=ep,**c,error=repr(exc),traceback=traceback.format_exc(),known_tokens=runner.ledger.used if runner else 0,recovery='blocked; no budget reset, no independent repeat')
            raise
        print(json.dumps(dict(episode_id=ep,score=score['main_score'],tokens=result['actual_tokens'])),flush=True)
    meta=json.loads((dest/'manifest.json').read_text());meta.update(status='finished',ended_at=now(),torch=model.torch.__version__,transformers=__import__('transformers').__version__,numpy=np.__version__,gpu=model.torch.cuda.get_device_name(0))
    save(dest/'manifest.json',meta)
    if a.phase!='dev':
        links=[json.loads(p.read_text()) for p in (out/'validation').glob('U1-test-*.json')]
        expected={c['cell_id'] for c in json.loads((out/'matrix.json').read_text()) if c['validation']}
        observed={l['cell_id'] for l in links}
        save(out/'validation'/('report-'+dest.name+'.json'),dict(expected=64,linked=len(links),
             status='complete' if observed==expected else 'incomplete',missing=sorted(expected-observed),
             unique_episode_count=len({l['episode_id'] for l in links}),
             ledger_and_tools_checked=all(l['score']['ledger_exact'] and l['score']['tool_replay_exact'] for l in links),
             real_successes=sum(l['score']['main_score'] for l in links),
             scores_are_not_gate=True,generated_at=now()))


def mcnemar(x):
    b=int(sum(x==1));c=int(sum(x==-1));n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.


def analyze(a):
    out=pathlib.Path(a.attempt); dest=out/'analysis'/('analysis-'+str(time.time_ns()));dest.mkdir()
    scores={}; episodes={}
    failure_records=[]
    for d in [d for st in ['validation','formal'] for d in (out/st).glob('*/')]:
        failure_records.extend(rows(d/'failures.jsonl'))
        for e in rows(d/'episodes.jsonl'):
            if e['cell_id'] in episodes: raise RuntimeError('duplicate episode')
            episodes[e['cell_id']]=e
        for s in rows(d/'scores.jsonl'):
            if s['cell_id'] in scores: raise RuntimeError('duplicate score')
            scores[s['cell_id']]=s
    table=[];ids=sample_ids(); y=np.full((80,8),np.nan)
    for j,arm in enumerate(ARMS):
        ss=[]
        for i,sid in enumerate(ids):
            key=sid+'__'+arm
            if key in episodes and key in scores and scores[key]['score_validity']=='valid' and episodes[key]['validity']=='valid':
                s=scores[key];ss.append(s);y[i,j]=s['main_score']
        success=sum(s['main_score'] for s in ss);missing=80-len(ss)
        metrics={}
        numeric=['necessary_branch_unfinished_rate','starvation_local_necessary_branch','starvation_global_necessary_branch','starvation_integration','root_integration_opportunity_denied','strict_integration_call_denied','final_without_goal','craft_count_gt1','craft_count_gt1_action_rate','craft_count_gt1_actions','craft_actions','all_invalid_actions','invalid_craft_rate','successful_craft_actions','actual_tokens','no_craft_actions']
        for metric in numeric:
            groups=[[s[metric] for s in ss if s['sample_id'] in ids[g:g+10] and s.get(metric) is not None] for g in range(0,80,10)]
            metrics[metric]=dict(valid_n=sum(map(len,groups)),unknown_or_NA_n=len(ss)-sum(map(len,groups)),stratum_valid_n=list(map(len,groups)),macro_mean=float(np.mean([np.mean(v) for v in groups])) if all(groups) else None)
        margins=[s['milestone_balances'] for s in ss if s.get('milestone_balances') is not None]
        margin_stats={k:dict(valid_n=len(margins),mean=float(np.mean([v[k] for v in margins])) if margins else None,quantiles=np.quantile([v[k] for v in margins],[0,.25,.5,.75,1]).tolist() if margins else None) for k in ['parent_available','global_remaining','parent_protected','frozen']}
        save(dest/(arm+'-exploratory-evidence.json'),dict(scores=ss,milestone_margin_stats=margin_stats,
            strata=[dict(sample_ids=ids[g:g+10],expected=10,valid=sum(s['sample_id'] in ids[g:g+10] for s in ss),successes=sum(s['main_score'] for s in ss if s['sample_id'] in ids[g:g+10])) for g in range(0,80,10)],
            role_tokens_io={r:{io:sum(s['role_tokens_io'][r][io] for s in ss) for io in ['input','output']} for r in ['management','execution','mixed','unknown']},
            all_absent_metrics='NA/unknown, never filled zero',unit='question; eight strata equal weight'))
        table.append(dict(arm_id=arm,expected=80,valid=len(ss),technical_missing=missing,successes=success,legal_zero=len(ss)-success,success_rate=success/80 if not missing else None,success_bounds=[success/80,(success+missing)/80],metrics_exploratory=metrics,role_tokens={r:sum(s['role_tokens'][r] for s in ss) for r in ['management','execution','mixed','unknown']},mean_actual_tokens=sum(s['actual_tokens'] for s in ss)/80 if not missing else None))
    save(dest/'cells.json',dict(expected=640,valid=sum(t['valid'] for t in table),configurations=table,technical_failures=failure_records,missing_cell_ids=[s+'__'+arm for s in ids for arm in ARMS if s+'__'+arm not in episodes or s+'__'+arm not in scores]))
    if np.isnan(y).any():
        save(dest/'primary.json',dict(status='incomplete',reason='fixed M=80 retained; paired inference unavailable; no complete-case replacement'))
        return
    col=lambda m,i:y[:,ARMS.index(m+'-'+i)]
    contrasts=[(m+' I1-I0',col(m,'I1')-col(m,'I0'),True) for m in ['S','P','E','A']]
    contrasts += [('(A-'+m+') I1-I0',(col('A','I1')-col(m,'I1'))-(col('A','I0')-col(m,'I0')),False) for m in ['P','E']]
    rng=np.random.Generator(np.random.PCG64(20261130))
    boot=np.concatenate([rng.integers(g,g+10,size=(10000,10)) for g in range(0,80,10)],axis=1)
    rng=np.random.Generator(np.random.PCG64(20261130));signs=rng.choice([-1,1],size=(100000,80))
    result=[]
    for name,v,binary in contrasts:
        stat=float(v.mean());ci=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist()
        p=mcnemar(v) if binary else (int(np.sum(np.abs((signs*v).mean(axis=1))>=abs(stat)-1e-12))+1)/100001
        result.append(dict(contrast=name,difference=stat,ci95=ci,p_raw=p,test='two-sided exact McNemar' if binary else 'paired whole-sample I0/I1 label exchange; not arbitrary weak null'))
    order=sorted(range(6),key=lambda k:result[k]['p_raw']);last=0
    for rank,k in enumerate(order):
        last=max(last,min(1,(6-rank)*result[k]['p_raw']));result[k]['p_holm']=last
    means={m:{i:float(col(m,i).mean()) for i in ['I0','I1']} for m in ['S','P','E','A']}
    points=[dict(arm=t['arm_id'],cost=t['mean_actual_tokens'],success=t['success_rate']) for t in table]
    frontier=[p for p in points if not any(q['cost']<=p['cost'] and q['success']>=p['success'] and (q['cost']<p['cost'] or q['success']>p['success']) for q in points)]
    save(dest/'primary.json',dict(status='complete',M=80,strata=8,bootstrap=10000,randomization=100000,seed=20261130,contrasts=result,four_cell_means=means,observed_nondominated_exploratory=frontier,limitations='post-hoc exploratory reused test subset; prompt effect includes additional input cost; no judge'))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for cmd in ['prepare','run','analyze']:
        s=sub.add_parser(cmd);s.add_argument('--attempt',required=True)
        if cmd=='prepare':
            s.add_argument('--validation-purpose',choices=['rolling','debug'],default='rolling')
            s.add_argument('--parent-attempt')
        if cmd=='run':
            s.add_argument('--phase',required=True,choices=['dev','validation','formal'])
            s.add_argument('--stratum',type=int,choices=range(8),help='optional stratum index for rolling validation/formal')
            s.add_argument('--worker-count',type=int,choices=[1,2,3],default=1)
            s.add_argument('--worker-index',type=int,choices=[0,1,2],default=0)
    a=p.parse_args()
    {'prepare':prepare,'run':execute,'analyze':analyze}[a.command](a)


if __name__=='__main__': main()
