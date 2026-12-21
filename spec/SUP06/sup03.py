"""SUP-03 S1.0: controlled root scaffold, seven arms, fixed U4 test matrix. GPU runs require manager allocation."""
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
from budget_tree.model import BudgetLimit, ContextLimit

ORIGINAL = '7bfe92e72fa9489dbf6bf1da30843fc8bb87e919'
ARMS = sorted(['P0','E0','A0','PR','ER','AR','AN'])
STREAMS = ['calls','tool_events','budget_events','delegation_events','node_results','protocol_events','episodes','scores','failures']
DEV = ['U4-dev-D2-W2-H1-0001','U4-dev-D4-W3-H4-0001']


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []


def sample_ids():
    return [f'U4-test-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,11)]


def tools(condition):
    if condition!='I0': raise ValueError('SUP-03 is I0 only')
    return TOOLS


class RootRunner(AgentRunner):
    root_scaffold='required_visible_children'
    perturbation_scope='root'
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.scaffold_done=False
        self.root_operation=None
        self.estimate_evidence=None
    def normalized(self,w):
        total=sum(w.values())
        return {k:v/total for k,v in w.items()}
    def shares(self,account,children,weights):
        if self.ledger.shared: return None
        before=self.ledger.wallet[account]
        reserve=self.ledger.protected.get(account,math.ceil(before*self.policy.get('reserve_fraction',.2)))
        available=before-reserve
        ws=[weights[c['id']] if self.policy['authorization']=='difficulty_weighted' else 1. for c in children]
        raw=[available*w/sum(ws) for w in ws];ns=[math.floor(x) for x in raw]
        order=sorted(range(len(children)),key=lambda i:(-(raw[i]-ns[i]),children[i]['id']))
        for i in order[:available-sum(ns)]: ns[i]+=1
        return {c['id']:n for c,n in zip(children,ns)}
    def invoke(self,messages,account,node,role='execution',max_new=512):
        obj,history=super().invoke(messages,account,node,role,max_new)
        if node=='root' and role=='management':
            weights=obj.get('weights',{})
            valid=isinstance(weights,dict)
            self.estimate_evidence={c['id']:dict(raw=weights.get(c['id']) if valid else None,
                fallback=not(valid and isinstance(weights.get(c['id']),(int,float)) and math.isfinite(weights[c['id']])))
                for c in self.env.fixed_children(self.sample['goal'],1)}
            self.records.add('scaffold_events',episode_id=self.episode,node_id=node,event='estimate_response',raw_object=obj,weights=self.estimate_evidence)
        return obj,history
    def children(self,children,parent,account,depth,fixed,messages):
        if not isinstance(children,list):raise ValueError('children must be a list of objects')
        if not children: return messages
        if len(children)>3: raise ValueError('at most 3 children')
        if any(not isinstance(c,dict) or 'id' not in c or 'goal' not in c for c in children):
            raise ValueError('each child must contain id and goal')
        ids=[str(c['id']) for c in children]
        if len(set(ids))!=len(ids): raise ValueError('duplicate sibling ID')
        for c in children:
            c['id']=str(c['id']); c['weight']=float(c.get('weight',1))
            if not math.isfinite(c['weight']): raise ValueError('nonfinite weight')
            c['weight']=max(1,c['weight'])
            if self.craft:
                g=c['goal']
                if not isinstance(g,dict) or g.get('item') not in self.env.recipes or type(g.get('count')) is not int or g['count']<1:
                    raise ValueError('craft child goal must specify craftable item and positive count')
            elif not isinstance(c['goal'],str): raise ValueError('retrieval child goal must be a string')
            if not set(c.get('depends_on',[]))<=set(ids)-{c['id']}: raise ValueError('invalid sibling dependencies')
            c['node_id']=self.next_id()
            c['account_id']=c['node_id']
        # Build dependency-respecting order before assigning/consuming child accounts.
        pending=list(children); ordered=[]; done=set()
        original_weights={c['id']:c['weight'] for c in children}
        reversed_batches=[]
        while pending:
            ready=sorted([c for c in pending if set(c.get('depends_on',[]))<=done],key=lambda c:c['id'])
            if not ready: raise ValueError('cyclic sibling dependencies')
            if depth==0 and not self.scaffold_done and self.perturbation=='reverse_exchangeable_siblings':
                if len(ready)>1:
                    reversed_batches.append([c['id'] for c in ready])
                    self.perturbation_applications+=1
                ready.reverse()
            for c in ready:
                ordered.append(c);done.add(c['id']);pending.remove(c)
        if depth==0 and not self.scaffold_done and self.perturbation=='weight_noise_odd_0.5_even_2':
            self.perturbation_applications+=1
            for i,c in enumerate(sorted(children,key=lambda c:c['id'])):
                c['weight']*=0.5 if i%2==0 else 2
        baseline=self.shares(account,children,original_weights)
        perturbed=self.shares(account,children,{c['id']:c['weight'] for c in children})
        accounts=self.ledger.allocate(account,children)
        if depth==0 and not self.scaffold_done:
            self.root_operation=dict(default_order=sorted(ids),execution_order=[c['id'] for c in ordered],
                estimated_weights=original_weights,allocation_weights={c['id']:c['weight'] for c in children},
                baseline_shares=baseline,actual_shares=perturbed,allocation_unchanged=baseline==perturbed,
                normalized_weights_changed=self.normalized(original_weights)!=self.normalized({c['id']:c['weight'] for c in children}),
                child_nodes={c['id']:c['node_id'] for c in children},accounts=accounts)
            self.scaffold_done=True
            self.records.add('scaffold_events',episode_id=self.episode,node_id=parent,event='accounts_established',**self.root_operation)
        self.records.add('delegation_events',episode_id=self.episode,node_id=parent,depth=depth,perturbation=self.perturbation if depth==0 and self.root_operation and self.root_operation['child_nodes']=={c['id']:c['node_id'] for c in children} else 'none',execution_order=[c['id'] for c in ordered],estimated_weights=original_weights,allocation_weights={c['id']:c['weight'] for c in children},reversed_ready_batches=reversed_batches,accounts=accounts)
        self.ledger.nodes[parent]['has_delegated']=True
        feedback=[]
        child_status={}
        for c in ordered:
            description=json.dumps(c['goal'],ensure_ascii=False)
            _,truncated=self.model.clip(description,512)
            unmet=[d for d in c.get('depends_on',[]) if not child_status.get(d,False)]
            if unmet:
                answer='prerequisite sibling did not complete: '+','.join(unmet)
            elif truncated:
                answer='subtask description exceeds 512 tokens; rejected'
            else:
                answer=self.node(c['goal'],accounts[c['id']],c['node_id'],parent,depth+1,fixed)
            self.ledger.close(accounts[c['id']],account)
            self.check_margin(account)
            clipped,cut=self.model.clip(str(answer),512)
            child_status[c['id']]=self.achieved(c['goal']) if self.craft else bool(answer and answer not in ['budget_exhausted','context_exhausted'])
            feedback.append({'id':c['id'],'goal':c['goal'],'return':clipped,'return_truncated':cut,'achieved':child_status[c['id']]})
        messages.append({'role':'user','content':json.dumps({'children_results':feedback,'environment':self.env.view() if self.craft else None},ensure_ascii=False)})
        return messages
    def node(self,goal,account,node,parent,depth,fixed):
        self.nodes.append({'node_id':node,'parent_id':parent,'depth':depth,'goal':goal})
        self.ledger.nodes[node]={'parent_id':parent,'subtree_id':node,'account_id':account}
        messages=self.prompt(goal,depth,fixed)
        final=''
        reason='active'
        try:
            # Fixed decomposition is a shared visible recipe DAG, not a model-dependent plan.
            deps=self.env.fixed_children(goal['item'],goal['count']) if depth==0 else []
            if deps:
                for c in deps: c['depends_on']=[]
                messages.append({'role':'user','content':json.dumps({'fixed_children':deps,'instruction':'Estimate remaining atomic work for each visible child. Return {"weights":{"child_id":number,...}}. Do not execute tools in this estimation response.'})})
                try:
                    obj,messages=self.invoke(messages,account,node,'management')
                    weights=obj.get('weights',{})
                    if not isinstance(weights,dict):
                        weights={}
                        messages.append({'role':'user','content':'Invalid estimate shape; common fallback weight=1 for every child.'})
                    for c in deps:
                        w=weights.get(c['id'],1)
                        c['weight']=max(1,float(w)) if isinstance(w,(int,float)) and math.isfinite(w) else 1
                except ValueError as e:
                    messages.append({'role':'user','content':'Invalid estimate; common fallback weight=1 for every child. '+str(e)})
                messages=self.children(deps,node,account,depth,False,messages)
            while not self.achieved(goal):
                try:
                    obj,messages=self.invoke(messages,account,node,'mixed')
                except ValueError as e:
                    messages.append({'role':'user','content':'Invalid JSON response: '+str(e)+'. Respond with one valid JSON object.'})
                    continue
                if 'note' in obj:
                    note,cut=self.model.clip(str(obj['note']),2048)
                    self.saved_notes[digest(goal)]=note
                    messages[1]['content']=messages[1]['content'].split('\nRetained explicit note:')[0]+'\nRetained explicit note: '+note
                    if cut: messages.append({'role':'user','content':'Explicit note truncated to 2048 tokens.'})
                has_actions=isinstance(obj.get('actions'),list) and bool(obj['actions'])
                if has_actions and obj.get('children'):
                    messages.append({'role':'user','content':'No action executed. Nonempty actions and nonempty children are alternative requests; submit one of them. A final field may follow actions after those actions execute.'})
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='conflicting_actions_children_rejected',raw_object=obj)
                    continue
                if 'final' in obj and not has_actions:
                    final=str(obj['final']);reason='model_stopped'
                    break
                if obj.get('children') and not has_actions:
                    if depth>=self.policy['max_depth']:
                        messages.append({'role':'user','content':'Further delegation unavailable at this node; execute directly with the same tools.'})
                    else:
                        try:
                            if fixed:
                                allowed={c['id']:c['goal'] for c in self.env.fixed_children(goal['item'],goal['count'])}
                                if any(c.get('id') not in allowed or c.get('goal')!=allowed[c['id']] for c in obj['children']):
                                    raise ValueError('fixed-plan reauthorization must use exactly the visible dependency goals and IDs')
                            messages=self.children(obj['children'],node,account,depth,fixed,messages)
                        except (ValueError,KeyError,TypeError) as e: messages.append({'role':'user','content':'Invalid delegation: '+str(e)})
                    continue
                # A retrieval tool object shown in the prompt is also an unambiguous
                # single action. Preserve the actual request; do not invent arguments.
                if not self.craft and 'actions' not in obj and obj.get('tool') in ['search_articles','read_article']:
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='single_retrieval_tool_object',raw_object=obj,normalized_actions=[obj])
                    actions=[obj]
                else:actions=obj.get('actions',[])
                if not isinstance(actions,list) or not actions:
                    messages.append({'role':'user','content':'No action executed. Return actions, children, or final.'})
                    continue
                results=[]
                for action in actions[:4]:
                    if not isinstance(action,dict):
                        results.append({'ok':False,'error':'action must be object'});continue
                    tool_started=time.monotonic()
                    result=self.env.step(action)
                    tool_seconds=time.monotonic()-tool_started
                    results.append({'action':action,'result':result})
                    self.records.add('tool_events',episode_id=self.episode,node_id=node,action=action,result=result,duration_seconds=tool_seconds)
                    self.check_margin(account)
                    if self.craft and self.env.complete(): break
                messages.append({'role':'user','content':json.dumps({'tool_feedback':results,'ignored_extra_actions':max(0,len(actions)-4)},ensure_ascii=False)})
                if 'final' in obj:
                    final=str(obj['final']);reason='model_stopped'
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='actions_before_final',executed_actions=len(results),ignored_extra_actions=max(0,len(actions)-4),raw_object=obj)
                    break
            if self.achieved(goal):
                reason='goal_achieved'
                final=final or json.dumps({'achieved':goal,'inventory':dict(self.env.stock)})
        except BudgetLimit:
            reason='budget_exhausted'
        except ContextLimit:
            reason='context_exhausted'
        self.outcomes.append({'node_id':node,'reason':reason,'achieved':self.achieved(goal) if self.craft else None})
        self.records.add('node_results',episode_id=self.episode,node_id=node,parent_id=parent,depth=depth,goal=goal,reason=reason,final=final)
        return final or reason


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
    p=ROOT/'data/synthetic/D1.1/U4'/(sid+'.json')
    s=json.loads(p.read_text(encoding='utf-8'))
    if s['sample_id']!=sid or s['unit_id']!='U4' or s['initial_inventory']!={} or s['content_sha256']!=digest({'goal':s['goal'],'recipes':s['recipes']}):
        raise RuntimeError('Frozen sample identity mismatch: '+sid)
    return s,p


def ordered_matrix(ids):
    result=[]
    for block,sid in enumerate(ids):
        seed=int.from_bytes(hashlib.sha256(('S1.0|SUP-03|'+sid).encode()).digest(),'big')
        for k,idx in enumerate(np.random.Generator(np.random.PCG64(seed)).permutation(7)):
            arm=ARMS[int(idx)];m=arm[0];i='I0'
            perturbation=('reverse_exchangeable_siblings' if arm.endswith('R') else 'weight_noise_odd_0.5_even_2' if arm=='AN' else 'none')
            result.append(dict(sample_id=sid,arm_id=arm,method_id=m,interface_condition=i,budget=16384,
                               perturbation=perturbation,root_scaffold='required_visible_children',perturbation_scope='root',repeat=1,block=block,within_block=k,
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
    if not (out.name.startswith('attempt-') and out.name[8:].isdigit()) or out.parent.name!='task_3_SUP-03': raise ValueError('use UTC/task_3_SUP-03/attempt-0001')
    if allowed not in out.parents: raise ValueError('attempt must be under '+str(allowed))
    if out.exists(): raise FileExistsError(out)
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    allids=sample_ids()+DEV
    samples={}
    for sid in allids:
        s,p=load_sample(sid)
        samples[sid]=dict(path=str(p),sha256=file_hash(p),content_sha256=s['content_sha256'],stratum=s['stratum'])
    original=ROOT/'formal/U4/runs/20261202T123230-41feea0349/manifest.json'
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
    for i in ['I0']: (out/(i+'.txt')).write_text(tools(i),encoding='utf-8')
    val=[x for x in sample_ids() if x.endswith('-0001')]
    manifest=dict(task_id='SUP-03',N=3,design='S1.0',created_at=now(),attempt=str(out),resource_root=str(ROOT),cwd=str(ENTRY.parent),platform_code=str(CODE),
                  original_commit=ORIGINAL,actual_version=version(),parent_attempt=a.parent_attempt,validation_purpose=a.validation_purpose,model=cfg['model'],resources=resources,
                  historical_manifest=dict(path=str(original),sha256=file_hash(original),version=historical['actual_version']),
                  historical_episodes=dict(path=str(old_episodes),sha256=file_hash(old_episodes)),
                  original_bundle_index='not provided; direct remote source index used',samples=samples,
                  formal_M=80,formal_cells=560,validation_ids=val,validation_cells=56,validation_in_formal=a.validation_purpose=='rolling',
                  dev_ids=DEV,dev_cells=14,formal_token_cap=9175040,dev_token_cap=229376,judge_token_cap=0,
                  config_sha256=file_hash(CODE/'configs/design-D1.1.json'),
                  frozen_files={n:file_hash(out/n) for n in ['config.json','matrix.json','dev-matrix.json','I0.txt']},
                  source_files={p.name:file_hash(p) for p in sorted((CODE/'budget_tree').glob('*.py'))},
                  recovery='skip completed cells only, using identical version and worker count; no automatic retry of interrupted/technical cells; unknown usage blocks recovery',
                  validation_order='formal rolls by stratum: j1 seven arms checked before j2..10; standalone validation selects only fixed56; --stratum allows rolling orchestration', entry_path=str(ENTRY), entry_sha256=file_hash(ENTRY))
    save(out/'manifest.json',manifest)
    print(json.dumps(dict(attempt=str(out),status='prepared_not_inferred',validation_cells=56)))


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
    if charged!=usage or charged!=runner.ledger.used or sum(runner.ledger.wallet.values())+runner.ledger.frozen+charged!=16384:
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
        try:
            obj=parse_json(c.get('response') or '')
        except ValueError: return 'unknown'
        if not any(k in obj for k in ['children','weights','note','actions','tool','final']): return 'unknown'
        decoded=dict(c,role='mixed')
        return legacy_cost_role(decoded,parents)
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
                diagnostic_version='SUP-03-exact-event-snapshots-v2')


def run_dirs(stage):
    # Python 3.10 Path.glob('*/') can also yield JSON links; inspect directory type.
    return sorted(p for p in stage.iterdir() if p.is_dir())


def score_fields(cell,score):
    for key in cell.keys() & score.keys():
        if cell[key]!=score[key]:raise RuntimeError('score metadata mismatch: '+key)
    return {**cell,**score}


def execute(a):
    out=pathlib.Path(a.attempt).resolve(); f=verify(out)
    if f.get('validation_purpose')=='debug' and a.phase=='formal': raise RuntimeError('debug validation cannot become formal; create separately frozen formal attempt')
    cfg=json.loads((out/'config.json').read_text())
    stage='dev-smoke' if a.phase=='dev' else a.phase
    matrix=json.loads((out/('dev-matrix.json' if a.phase=='dev' else 'matrix.json')).read_text())
    if a.phase=='validation': matrix=[c for c in matrix if c['validation']]
    if a.stratum is not None: matrix=[c for c in matrix if c['block']//10==a.stratum]
    if a.worker_index>=a.worker_count: raise ValueError('invalid worker partition')
    if a.phase=='validation' and a.stratum is None and f.get('validation_purpose')!='debug': raise ValueError('rolling validation requires --stratum 0..7; complete each stratum formal before next validation')
    run_id=f'{out.name}-{a.phase}-w{a.worker_index}'
    dest=out/stage/run_id
    # A phase shares completed cells with earlier validation/formal prefixes.
    completed={}
    for d in [d for st in (['dev-smoke'] if a.phase=='dev' else ['validation','formal']) for d in run_dirs(out/st)]:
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
        previous=[c['cell_id'] for c in ordered_matrix(sample_ids()) if c['block']//10<a.stratum and c['block']%a.worker_count==a.worker_index]
        if any(k not in completed for k in previous): raise RuntimeError('previous strata must finish before this stratum validation/formal')
    if a.phase!='dev':
        devscores=[s for d in run_dirs(out/'dev-smoke') for s in rows(d/'scores.jsonl')]
        if len(devscores)!=14 or any(s['score_validity']!='valid' for s in devscores): raise RuntimeError('14 valid dev smoke cells required; success rate is not a gate')
    todo=[c for c in matrix if c['block']%a.worker_count==a.worker_index and c['cell_id'] not in completed]
    if not todo: print('No pending cells; no model loaded'); return
    if dest.exists(): dest=dest.with_name(dest.name+'-continuation-'+str(time.time_ns()))
    identity=dict(task_id='SUP-03',N=3,unit_id='U4',run_id=dest.name,actual_version=f['actual_version'])
    rec=SequencedRecords(dest,identity)
    save(dest/'manifest.json',dict(**identity,phase=a.phase,worker_index=a.worker_index,worker_count=a.worker_count,attempt=str(out),started_at=now(),status='loading',cells=todo,environment=dict(python=sys.version,executable=sys.executable,visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'))))
    from budget_tree.model import LocalModel
    model=LocalModel(ROOT/'models/Qwen3-8B',cfg['model'])
    for c in todo:
        ep=dest.name+'--'+c['cell_id']; runner=None;t=time.monotonic()
        rec.add('cell_starts',episode_id=ep,**c)
        try:
            sample,_=load_sample(c['sample_id']); env=Craft(sample)
            runner=RootRunner(model,cfg,sample,c['method_id'],16384,c['perturbation'],rec,ep,env)
            rec.runner=runner
            planned=env.fixed_children(sample['goal'],1)
            for child in planned: child['depends_on']=[]
            if len(planned)!=sample['stratum']['W']: raise RuntimeError('root child count mismatch')
            rec.add('scaffold_events',episode_id=ep,node_id='root',event='planned',children=planned)
            result=runner.run()
            rec.add('episodes',episode_id=ep,**c,experiment_config={k:c[k] for k in ['method_id','interface_condition','budget','perturbation','repeat']},sample_sha256=sample['content_sha256'],validity='valid',duration_seconds=time.monotonic()-t,**result)
            score=diagnostics(runner,env,rec,ep,c)
            score.update(exposure(runner,rec,ep))
            rec.add('scores',episode_id=ep,**score_fields(c,score))
            if c['validation']:
                save(out/'validation'/(c['cell_id']+'.json'),dict(cell_id=c['cell_id'],episode_id=ep,run_dir=str(dest),score=score,canonical_episode=str(dest),formal_inclusion=f['validation_in_formal']))
        except Exception as exc:
            rec.add('failures',episode_id=ep,**c,error=repr(exc),traceback=traceback.format_exc(),known_tokens=runner.ledger.used if runner else 0,recovery='blocked; no budget reset, no independent repeat')
            raise
        print(json.dumps(dict(episode_id=ep,score=score['main_score'],tokens=result['actual_tokens'])),flush=True)
    meta=json.loads((dest/'manifest.json').read_text());meta.update(status='finished',ended_at=now(),torch=model.torch.__version__,transformers=__import__('transformers').__version__,numpy=np.__version__,gpu=model.torch.cuda.get_device_name(0))
    save(dest/'manifest.json',meta)
    if a.phase!='dev':
        links=[json.loads(p.read_text()) for p in (out/'validation').glob('U4-test-*.json')]
        expected={c['cell_id'] for c in json.loads((out/'matrix.json').read_text()) if c['validation']}
        observed={l['cell_id'] for l in links}
        save(out/'validation'/('report-'+dest.name+'.json'),dict(expected=56,linked=len(links),
             status='complete' if observed==expected else 'incomplete',missing=sorted(expected-observed),
             unique_episode_count=len({l['episode_id'] for l in links}),
             ledger_and_tools_checked=all(l['score']['ledger_exact'] and l['score']['tool_replay_exact'] for l in links),
             real_successes=sum(l['score']['main_score'] for l in links),
             scores_are_not_gate=True,generated_at=now()))


def exposure(runner,rec,ep):
    calls=[c for c in rows(rec.path/'calls.jsonl') if c['episode_id']==ep and c.get('status')=='completed']
    op=runner.root_operation
    children=runner.env.fixed_children(runner.sample['goal'],1)
    root_nodes=(op or {}).get('child_nodes',{})
    node_parent={n['node_id']:n['parent_id'] for n in runner.nodes}
    def under(node,ancestor):
        while node is not None:
            if node==ancestor:return True
            node=node_parent.get(node)
        return False
    branch_calls={c['id']:[x['request_id'] for x in calls if c['id'] in root_nodes and under(x['node_id'],root_nodes[c['id']])] for c in children}
    denies=[d for d in rows(rec.path/'budget_events.jsonl') if d['episode_id']==ep and d['event']=='deny']
    child_evidence={c['id']:dict(node_id=root_nodes.get(c['id']),paid_requests=branch_calls[c['id']],
        denied=[d for d in denies if c['id'] in root_nodes and under(d['node'],root_nodes[c['id']])],
        physically_completed=runner.env.branch_state()[c['id']]) for c in children}
    applied=False
    if op and runner.perturbation=='reverse_exchangeable_siblings': applied=op['default_order']!=op['execution_order']
    if op and runner.perturbation=='weight_noise_odd_0.5_even_2': applied=op['normalized_weights_changed'] or not op['allocation_unchanged']
    paid=any(branch_calls.values())
    long=max(c['goal']['count'] for c in children)
    long_branches=[dict(child_id=c['id'],demand=c['goal']['count'],position=op['execution_order'].index(c['id'])+1 if op else None,
        completed=runner.env.branch_state()[c['id']]) for c in children if c['goal']['count']==long]
    # Reconstruct conservation without treating transfers as consumption. reserve opens escrow;
    # following allocate events empty it. Intermediate snapshots can be inside that transfer.
    wallet={'root':16384};escrow=0;frozen=0;used=0
    for e in [d for d in rows(rec.path/'budget_events.jsonl') if d['episode_id']==ep]:
        k=e['event']
        if k=='charge':
            if wallet[e['account']]!=e['before']:raise RuntimeError('charge before mismatch')
            wallet[e['account']]-=e['amount'];used+=e['amount']
        elif k=='reserve':
            if wallet[e['node']]!=e['before']:raise RuntimeError('reserve before mismatch')
            escrow+=e['before']-e['after'];wallet[e['node']]=e['after']
        elif k=='allocate':
            escrow-=e['amount'];wallet[e['child_id']]=e['amount']
        elif k in ['return','freeze']:
            if wallet[e['child_id']]!=e['amount']:raise RuntimeError('return before mismatch')
            wallet[e['child_id']]=0
            if k=='return':wallet[e['parent_id']]+=e['amount']
            else:frozen+=e['amount']
        if min(wallet.values())<0 or escrow<0 or sum(wallet.values())+escrow+used+frozen!=16384:raise RuntimeError('event conservation')
    if escrow or wallet!=runner.ledger.wallet or used!=runner.ledger.used:raise RuntimeError('terminal replay mismatch')
    return dict(root_scaffold='required_visible_children',perturbation_scope='root',planned=True,applied=applied,
        reached=applied and paid,root_child_paid=paid,all_root_children_paid=all(branch_calls.values()),
        scaffold_established=op is not None,estimate_evidence=runner.estimate_evidence,root_operation=op,
        root_children=child_evidence,long_branches=long_branches,allocation_unchanged=op['allocation_unchanged'] if op else None,
        descendant_autonomous_delegation=any(n['depth']>1 for n in runner.nodes),ledger_reconstructed=True)


def mcnemar(x):
    b=int(sum(x==1));c=int(sum(x==-1));n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.


def analyze(a):
    out=pathlib.Path(a.attempt); dest=out/'analysis'/('analysis-'+str(time.time_ns()));dest.mkdir()
    scores={}; episodes={}
    failure_records=[];started_cells=set()
    for d in [d for st in ['validation','formal'] for d in run_dirs(out/st)]:
        failure_records.extend(rows(d/'failures.jsonl'))
        started_cells.update(c['cell_id'] for c in rows(d/'cell_starts.jsonl'))
        for e in rows(d/'episodes.jsonl'):
            if e['cell_id'] in episodes: raise RuntimeError('duplicate episode')
            episodes[e['cell_id']]=e
        for s in rows(d/'scores.jsonl'):
            if s['cell_id'] in scores: raise RuntimeError('duplicate score')
            scores[s['cell_id']]=s
    table=[];ids=sample_ids(); y=np.full((80,7),np.nan)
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
        save(dest/(arm+'-exploratory-evidence.json'),dict(scores=ss,milestone_margin_stats=margin_stats,exposure_counts={k:sum(bool(s.get(k)) for s in ss) for k in ['planned','applied','reached','scaffold_established','all_root_children_paid','allocation_unchanged','descendant_autonomous_delegation']},
            strata=[dict(sample_ids=ids[g:g+10],expected=10,valid=sum(s['sample_id'] in ids[g:g+10] for s in ss),successes=sum(s['main_score'] for s in ss if s['sample_id'] in ids[g:g+10])) for g in range(0,80,10)],
            role_tokens_io={r:{io:sum(s['role_tokens_io'][r][io] for s in ss) for io in ['input','output']} for r in ['management','execution','mixed','unknown']},
            all_absent_metrics='NA/unknown, never filled zero',unit='question; eight strata equal weight'))
        table.append(dict(arm_id=arm,expected=80,valid=len(ss),technical_missing=sum((sid+'__'+arm) in started_cells and (sid+'__'+arm) not in scores for sid in ids),not_collected=sum((sid+'__'+arm) not in started_cells and (sid+'__'+arm) not in scores for sid in ids),unscored_or_invalid=missing,successes=success,legal_zero=len(ss)-success,success_rate=success/80 if not missing else None,success_bounds=[success/80,(success+missing)/80],unfinished_bounds=[sum(s['necessary_branch_unfinished_rate'] for s in ss)/80,(sum(s['necessary_branch_unfinished_rate'] for s in ss)+missing)/80],metrics_exploratory=metrics,role_tokens={r:sum(s['role_tokens'][r] for s in ss) for r in ['management','execution','mixed','unknown']},mean_actual_tokens=sum(s['actual_tokens'] for s in ss)/80 if not missing else None))
    save(dest/'cells.json',dict(expected=560,valid=sum(t['valid'] for t in table),configurations=table,technical_failures=failure_records,missing_cell_ids=[s+'__'+arm for s in ids for arm in ARMS if s+'__'+arm not in episodes or s+'__'+arm not in scores]))
    z=np.array([[scores.get(sid+'__'+arm,{}).get('necessary_branch_unfinished_rate',np.nan) for arm in ARMS] for sid in ids])
    if np.isnan(y).any() or np.isnan(z).any():
        save(dest/'primary.json',dict(status='incomplete',reason='fixed M=80 retained; paired inference unavailable; no complete-case replacement'))
        return
    rng=np.random.Generator(np.random.PCG64(20261130))
    boot=np.concatenate([rng.integers(g,g+10,size=(10000,10)) for g in range(0,80,10)],axis=1)
    rng=np.random.Generator(np.random.PCG64(20261130));signs=rng.choice([-1,1],size=(100000,80))
    result=[]
    for left,right in [('A0','P0'),('A0','E0'),('PR','P0'),('ER','E0'),('AR','A0'),('AN','A0')]:
        for endpoint,values in [('success',y),('unfinished',z)]:
            v=values[:,ARMS.index(left)]-values[:,ARMS.index(right)]
            stat=float(v.mean());ci=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist()
            p=mcnemar(v) if endpoint=='success' else (int(np.sum(np.abs((signs*v).mean(axis=1))>=abs(stat)-1e-12))+1)/100001
            result.append(dict(contrast=left+'-'+right,endpoint=endpoint,difference=stat,ci95=ci,p_raw=p,
                favorable_direction='higher' if endpoint=='success' else 'lower',test='exact McNemar' if endpoint=='success' else 'paired label exchange'))
    order=sorted(range(12),key=lambda k:result[k]['p_raw']);last=0
    for rank,k in enumerate(order):
        last=max(last,min(1,(12-rank)*result[k]['p_raw']));result[k]['p_holm']=last
    save(dest/'primary.json',dict(status='complete',M=80,strata=8,bootstrap=10000,randomization=100000,seed=20261130,contrasts=result,
        limitations='exploratory controlled root scaffold; no native delegation or historical scaffold causal claim; applied/reached subsets selected after intervention'))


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
