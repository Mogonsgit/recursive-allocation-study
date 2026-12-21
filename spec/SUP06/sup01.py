"""SUP-01 S1.0: offline evidence reconstruction. No inference/judge imports.

prepare freezes the full matrix and fixed validation IDs without replay.
reconstruct --phase validation|formal writes a fresh, independent stage directory.
analyze uses only a completed reconstruction; missing values are never zeros.
"""
import argparse
import csv
import collections
import hashlib
import itertools
import json
import math
import pathlib
import resource
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
PLATFORM_CODE = pathlib.Path(os.environ['BT_ROOT']).resolve() / 'code'
sys.path.insert(0, str(PLATFORM_CODE))
from budget_tree.common import digest, file_hash, invalidated_episodes, parse_json, version as platform_version
from budget_tree.data import Craft
CODE = PLATFORM_CODE

def version():
    return dict(platform=platform_version(), implementation_sha256=file_hash(__file__),
                implementation_path=str(pathlib.Path(__file__).resolve()))

RUNS = dict(U1='20261202T032742-e7c846b8f5', U2='20261202T032742-1a1b511f4b',
            U3='20261202T032742-1c1cf9eeb2', U4='20261202T123230-41feea0349')
COUNTS = dict(U1=(160,18), U2=(250,18), U3=(80,12), U4=(80,22))
STREAMS = ('episodes','scores','calls','tool_events','budget_events','node_results',
           'delegation_events','protocol_events','failures')
ORIGINAL = '7bfe92e72fa9489dbf6bf1da30843fc8bb87e919'
CFG_HASH = 'beabc08dedd9be1d8260c5cee6c16cb8c7063d91de62877a5c7ec3526cabc07f'
METRICS = ('necessary_branch_unfinished_rate','starvation_local_necessary_branch',
           'starvation_global_necessary_branch','starvation_integration',
           'root_integration_opportunity_denied','strict_integration_call_denied',
           'main_score','actual_tokens','craft_count_gt1','invalid_action',
           'final_without_goal','context_limit','unproposed_branch_rate')

def stamp():
    return datetime.now(timezone.utc).isoformat()

def save(p, obj):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def emit(f, obj):
    f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')

def rows(p):
    with pathlib.Path(p).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def fresh(p):
    p=pathlib.Path(p)
    p.mkdir(parents=True,exist_ok=False)
    return p

def policy(cfg, method):
    p=dict(cfg['methods'][method])
    if 'base' in p:
        base=p.pop('base'); p={**cfg['methods'][base],**p}
    return p

def runpath(root,u):
    return root/'formal'/u/'runs'/RUNS[u]

def leaves(q):
    return sum(leaves(c) for c in q['decomposition']) if q['decomposition'] else 1

def validation_selection(unit, ids, root):
    groups=collections.defaultdict(list); quota={}; sources={}
    if unit=='U2':
        p=root/'data/fanoutqa/fanout-final-dev.json'
        raw={q['id']:q for q in json.loads(p.read_text(encoding='utf-8'))}
        for sid in ids:
            groups[leaves(raw[sid])].append(sid)
            sources[sid]=dict(path=str(p),sha256=file_hash(p),content_sha256=digest(raw[sid]))
        # Normal case: Hamilton allocation of 13. If >13 strata, allocate at least
        # one per stratum, expanding to the minimal target that can cover them.
        target=max(13,len(groups));base=1 if len(groups)>13 else 0
        remaining=target-base*len(groups)
        capacities={k:len(v)-base for k,v in groups.items()}
        total=sum(capacities.values())
        rawquota={k:remaining*v/total if total else 0 for k,v in capacities.items()}
        quota={k:base+math.floor(v) for k,v in rawquota.items()}
        order=sorted(groups,key=lambda k:(-(rawquota[k]-math.floor(rawquota[k])),k))
        for k in order[:target-sum(quota.values())]:quota[k]+=1
        for k in groups:
            groups[k].sort(key=lambda sid:(hashlib.sha256(('S1.0|SUP-01|validation|'+sid).encode('utf-8')).digest(),sid))
        rule='leaf-count strata; Hamilton proportional allocation of 13, numeric-leaf tie; hash then sample_id'
    else:
        for sid in ids:
            p=root/'data/synthetic/D1.1'/unit/(sid+'.json')
            q=json.loads(p.read_text(encoding='utf-8'))
            k='D{D}-W{W}-H{H}'.format(**q['stratum'])
            groups[k].append(sid)
            sources[sid]=dict(path=str(p),sha256=file_hash(p),content_sha256=q['content_sha256'])
        expected={'D%d-W%d-H%d'%x for x in itertools.product((2,4),(2,3),(1,4))}
        if set(groups)!=expected:raise RuntimeError('Missing synthetic strata: '+unit)
        quota={k:2 if unit=='U1' else 1 for k in groups}
        for k in groups:groups[k].sort()
        rule='Eight synthetic strata; ID ascending first 2 per U1 stratum, first 1 for U3/U4'
    selected=[];details=[]
    for k in sorted(groups):
        chosen=groups[k][:quota[k]]
        if len(chosen)!=quota[k]:raise RuntimeError('Insufficient fixed stratum: '+str((unit,k,quota[k])))
        selected.extend(chosen)
        for sid in chosen:details.append(dict(unit=unit,stratum=k,sample_id=sid,source=sources[sid],
            selection_rule=rule,stratum_size=len(groups[k]),stratum_quota=quota[k]))
    return sorted(selected),details

def prepare(args):
    root=pathlib.Path(args.resource_root).resolve();out=fresh(args.output)
    cfg=CODE/'configs/design-D1.1.json'
    if file_hash(cfg)!=CFG_HASH:raise RuntimeError('D1.1 configuration changed')
    expected=[];validation={};sources=[];issues=[];details=[]
    for u,(m,nc) in COUNTS.items():
        p=runpath(root,u)/'manifest.json'
        if not p.exists():
            issues.append(dict(unit=u,reason='original_manifest_missing_cannot_confirm_matrix',expected_episodes=m*nc));continue
        man=json.loads(p.read_text(encoding='utf-8'))
        ids=man.get('all_selected_sample_ids',man['selected_sample_ids']);configs=man['configurations']
        if len(ids)!=m or len(set(ids))!=m or len(configs)!=nc or len({digest(c) for c in configs})!=nc:
            raise RuntimeError('Original matrix identity/count mismatch: '+u)
        if man['actual_version']['commit']!=ORIGINAL or man['design_config_sha256']!=CFG_HASH:
            raise RuntimeError('Original manifest version mismatch: '+u)
        selected,d=validation_selection(u,ids,root);validation[u]=selected;details.extend(d)
        for ci,c in enumerate(configs):
            if set(c)!={'method_id','budget','perturbation'}:raise RuntimeError('Unknown configuration keys')
            for sid in sorted(ids):
                expected.append(dict(unit_id=u,sample_id=sid,config_index=ci,experiment_config=c,repeat=1,
                    episode_id=f'{RUNS[u]}-{ci:02d}-{sid}',validation=sid in selected))
        sources.append(dict(unit=u,path=str(p),sha256=file_hash(p),bytes=p.stat().st_size,
                            original_version=man['actual_version'],samples=m,configurations=configs))
    with (out/'expected-matrix.jsonl').open('w',encoding='utf-8') as f:
        for e in expected:emit(f,e)
    with (out/'expected-matrix.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['unit_id','sample_id','config_index','method_id','budget','perturbation','repeat','episode_id','validation'])
        writer.writeheader()
        for e in expected:writer.writerow({**{k:v for k,v in e.items() if k!='experiment_config'},**e['experiment_config']})
    with (out/'validation-mapping.jsonl').open('w',encoding='utf-8') as f:
        for e in expected:
            if e['validation']:emit(f,e)
    for d in details:
        d['old_episode_ids']=[e['episode_id'] for e in expected if e['unit_id']==d['unit'] and e['sample_id']==d['sample_id']]
    save(out/'validation-manifest.json',dict(task_id='SUP-01',scheme='S1.0',samples=sorted(details,key=lambda d:(d['unit'],d['sample_id'])),
        count=len(details),source_manifests=sources,selection_independent_of_scores=True))
    save(out/'validation-ids.json',validation)
    save(out/'manifest.json',dict(task_id='SUP-01',N=1,scheme='S1.0',created=stamp(),resource_root=str(root),
        code=str(pathlib.Path(__file__).parent),platform_code=str(CODE),python=sys.executable,actual_version=version(),
        original_commit=ORIGINAL,config_sha256=file_hash(cfg),expected_count=10100,confirmed_expected_rows=len(expected),unique_samples=570,
        missing_expected_rows=10100-len(expected),validation_samples=len(details),validation_episodes=sum(e['validation'] for e in expected),
        expected_sha256=file_hash(out/'expected-matrix.jsonl'),validation_ids_sha256=file_hash(out/'validation-ids.json'),
        validation_mapping_sha256=file_hash(out/'validation-mapping.jsonl'),sources=sources,issues=issues,
        original_bundle_index='not supplied; hashes newly computed, not claimed to match unavailable historical indexes',
        new_model_tokens=0,gpus=0,recovery_of=args.recovery_of,phase='prepared_not_replayed'))
    print(json.dumps(dict(prepared=str(out),expected=10100,confirmed=len(expected),validation=sum(e['validation'] for e in expected))))


def index_sources(db, root, selected, out):
    """Disk backed, one decoded log row at a time, with original byte/line identity."""
    db.executescript('CREATE TABLE events(ep TEXT,kind TEXT,line INTEGER,ts TEXT,body TEXT);'
                     'CREATE INDEX ep_kind ON events(ep,kind); PRAGMA cache_size=-32768;')
    inventory=[]; errors=[]
    for u in RUNS:
        for kind in STREAMS:
            p=runpath(root,u)/(kind+'.jsonl')
            if not p.exists():
                inventory.append(dict(unit=u,kind=kind,path=str(p),exists=False)); continue
            h=hashlib.sha256(); n=0; kept=0; before=p.stat()
            with p.open('rb') as f:
                for n,line in enumerate(f,1):
                    h.update(line)
                    if not line.strip(): continue
                    try: r=json.loads(line)
                    except (ValueError,UnicodeDecodeError) as ex:
                        errors.append(dict(path=str(p),line=n,error=str(ex)));continue
                    ep=r.get('episode_id')
                    if ep not in selected: continue
                    db.execute('INSERT INTO events VALUES (?,?,?,?,?)',(ep,kind,n,r.get('timestamp'),line.decode('utf-8')))
                    kept+=1
                    if kept%1000==0:
                        db.commit()
                        if sum(q.stat().st_size for q in out.iterdir() if q.is_file())>16*1024**3:
                            raise RuntimeError('16 GiB temporary-disk plan exceeded; preserve attempt and investigate')
            after=p.stat()
            inventory.append(dict(unit=u,kind=kind,path=str(p),exists=True,bytes=after.st_size,
                                  sha256=h.hexdigest(),lines=n,selected_rows=kept,
                                  changed_during_read=(before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns)))
            db.commit()
    save(out/'source-index.json',inventory)
    save(out/'source-read-errors.json',errors)
    return inventory,errors

def fetch(db,ep):
    grouped=collections.defaultdict(list)
    for kind,line,ts,body in db.execute('SELECT kind,line,ts,body FROM events WHERE ep=? ORDER BY kind,line',(ep,)):
        r=json.loads(body);r['_line']=line;r['_kind']=kind
        grouped[kind].append(r)
    return grouped

def ref(r):
    return {k:r.get(k) for k in ('_kind','_line','record_id','event_id','request_id','node_id','timestamp')}

def state_accounts(wallet,protected,frozen,used,budget,pending):
    return dict(parent_available=wallet.get('root',0),parent_protected=protected.get('root',0),
                parent_unprotected=wallet.get('root',0)-protected.get('root',0),
                other_active_subtrees=sum(v for k,v in wallet.items() if k!='root'),
                frozen=frozen,global_unspent=budget-used,used=used,pending_allocation=pending)

def ledger_replay(g,budget,p):
    wallet={'root':budget}; protected={}; frozen=used=pending=0; issues=[]; snaps=[]; denials=[]
    calls={}; duplicate_calls=[]
    for c in g['calls']:
        if '-judge-' in c.get('request_id','') or c.get('role')=='judge':continue
        rid=c.get('request_id')
        if rid in calls: duplicate_calls.append(rid)
        calls[rid]=c
    charged=set(); shared=p['authorization']=='global_pool'
    events=[r for r in g['budget_events'] if r.get('scope','agent')=='agent']
    ids=[e.get('event_id') for e in events]
    if len(set(ids))!=len(ids):issues.append({'reason':'duplicate_or_missing_budget_event_id'})
    # Event IDs are ledger-local monotonic counters; do not sort lexical timestamps over them.
    try:
        seq=[int(e['event_id'].rsplit('e',1)[1]) for e in events]
        if seq!=list(range(1,len(seq)+1)):issues.append({'reason':'noncontiguous_budget_event_sequence'})
    except (KeyError,ValueError):issues.append({'reason':'unreadable_budget_event_sequence'})
    for e in events:
        kind=e.get('event'); errs=[]
        try:
            n=e.get('amount',0)
            if type(n) is not int or n<0:raise ValueError('invalid amount')
            if kind=='charge':
                a=e['account']; c=calls.get(e['request_id']);charged.add(e['request_id'])
                if not c:errs.append('missing_matching_call')
                elif c.get('status')!='completed' or c.get('output_tokens') is None:errs.append('unknown_usage')
                else:
                    if n!=c['input_tokens']+c['output_tokens']:errs.append('call_charge_mismatch')
                    if wallet.get(a,0)<c['input_tokens']+1:errs.append('pre_call_input_plus_one_illegal')
                    if c.get('input_template_sha256')!=digest(c.get('messages')):errs.append('input_template_hash_mismatch')
                    if c['output_tokens']>c.get('output_limit',-1):errs.append('output_limit_exceeded')
                if e['before']!=wallet.get(a):errs.append('before_balance_mismatch')
                if n>wallet.get(a,0) or n>budget-used:errs.append('overspend')
                wallet[a]=wallet.get(a,0)-n;used+=n
                if a in protected:protected[a]=min(protected[a],wallet[a])
                if e['after']!=wallet[a]:errs.append('after_balance_mismatch')
            elif kind=='reserve':
                a=e['node']; before=wallet[a]
                expected=protected.get(a,math.ceil(before*p.get('reserve_fraction',0.2)))
                if e['before']!=before or n!=expected or e['after']!=n:errs.append('reserve_mismatch')
                if pending:errs.append('unfinished_previous_allocation')
                pending=before-n;wallet[a]=n;protected[a]=n
            elif kind=='allocate':
                a=e['child_id']
                if a in wallet:errs.append('reused_account')
                wallet[a]=n;pending-=n
                if pending<0:errs.append('allocation_exceeds_available')
            elif kind in ('return','freeze'):
                child=e['child_id'];parent=e['parent_id']
                if wallet.get(child)!=n:errs.append('close_amount_mismatch')
                wallet[child]=0
                if kind=='return':wallet[parent]+=n
                else:frozen+=n
                if (kind=='return')!=p.get('recycle',True):errs.append('recycle_policy_mismatch')
            elif kind=='deny':
                a='root' if shared else e['account']; bal=wallet.get(a)
                if bal!=e.get('account_balance'):errs.append('deny_balance_mismatch')
                if bal is not None and bal>=e['input_tokens']+1:errs.append('denial_without_budget_limit')
                reason='global_budget' if shared or budget-used<e['input_tokens']+1 else 'subtree_budget'
                if reason!=e['reason']:errs.append('denial_reason_mismatch')
                denials.append((e,state_accounts(wallet,protected,frozen,used,budget,pending)))
            else:errs.append('unknown_budget_event')
            if e['global_used']!=used or e['global_remaining']!=budget-used:errs.append('global_counter_mismatch')
            if sum(wallet.values())+frozen+used+pending!=budget:errs.append('conservation_failure')
            if min(wallet.values())<0:errs.append('negative_balance')
        except (KeyError,TypeError,ValueError) as ex:errs.append('missing_or_invalid_ledger_field:'+str(ex))
        if errs:issues.append(dict(evidence=ref(e),reasons=errs))
        snaps.append((e,state_accounts(wallet,protected,frozen,used,budget,pending)))
    if pending:issues.append({'reason':'unclosed_allocation_transaction'})
    if set(calls)!=charged:issues.append({'reason':'call_charge_coverage','unmatched':sorted(set(calls)^charged)})
    if duplicate_calls:issues.append({'reason':'duplicate_request_id','ids':duplicate_calls})
    if not events:issues.append({'reason':'missing_budget_events'})
    # Match authorization to its recorded sibling group; test exact largest-remainder shares.
    for d in g['delegation_events']:
        if shared:continue
        accounts=d.get('accounts',{});weights=d.get('allocation_weights',{})
        try:
            matched=[(i,x) for i,x in enumerate(events) if x.get('event')=='allocate' and x.get('child_id') in set(accounts.values())]
            if len(matched)!=len(accounts) or not accounts:raise ValueError('allocation coverage mismatch')
            reserves=[x for x in events[:matched[0][0]] if x.get('event')=='reserve' and x.get('node')==matched[0][1]['parent_id']]
            if not reserves:raise ValueError('missing reserve transaction')
            reserve=reserves[-1];available=reserve['before']-reserve['amount']
            ids=list(accounts);ws=[max(1e-12,float(weights[k])) if p['authorization']=='difficulty_weighted' else 1. for k in ids]
            raw=[available*w/sum(ws) for w in ws];shares=[math.floor(x) for x in raw]
            order=sorted(range(len(ids)),key=lambda i:(-(raw[i]-shares[i]),ids[i]))
            for i in order[:available-sum(shares)]:shares[i]+=1
            actual={x['child_id']:x['amount'] for _,x in matched}
            if any(actual[accounts[k]]!=n for k,n in zip(ids,shares)):raise ValueError('largest-remainder share mismatch')
        except (KeyError,ValueError,TypeError) as ex:
            issues.append(dict(reason='delegation_allocation_not_verified',detail=str(ex),evidence=ref(d)))
    return dict(issues=issues,snapshots=snaps,denials=denials,used=used,
                terminal=state_accounts(wallet,protected,frozen,used,budget,pending))

def contains(recipes, product, item):
    return product==item or any(contains(recipes,x,item) for x in recipes.get(product,{}))

def workload(recipes,item,count,stock):
    """Structural no-redundancy lower bound, using only inventory visible in request."""
    inventory=collections.Counter(stock); primitives=collections.Counter();crafts=0
    def need(x,n):
        nonlocal crafts
        take=min(n,inventory[x]);inventory[x]-=take;n-=take
        if not n:return
        if x not in recipes:primitives[x]+=n;return
        crafts+=n
        for y,k in recipes[x].items():need(y,n*k)
    need(item,count)
    return dict(craft_lower_bound=crafts,get_lower_bound=len(primitives),
                total_atomic_lower_bound=crafts+len(primitives))

def weight_rows(g,episode,sample):
    if not sample or episode['unit_id'] not in ('U1','U3'):return []
    recipes={r['output']:r['inputs'] for r in sample['recipes']};out=[]
    for d in g['delegation_events']:
        parent=d['node_id']
        candidates=[c for c in g['calls'] if c.get('node_id')==parent and c.get('requested_role')=='management'
                    and c.get('timestamp','')<d.get('timestamp','')]
        c=max(candidates,key=lambda r:r['timestamp']) if candidates else None
        raw={};task={};reason=None
        if c:
            try:raw=parse_json(c['response']).get('weights',{})
            except (ValueError,TypeError):reason='invalid_response'
            if not isinstance(raw,dict):raw={};reason='invalid_estimate_shape'
            try:task=json.JSONDecoder().raw_decode(c['messages'][1]['content'])[0]
            except (ValueError,KeyError,IndexError,TypeError):reason='visible_inventory_unavailable'
        else:reason='estimate_call_missing'
        weights=d.get('estimated_weights',{});total=sum(weights.values())
        parent_goals=[n.get('goal') for n in g['node_results'] if n.get('node_id')==parent]
        goal=parent_goals[0] if len(parent_goals)==1 else None
        children={x:k*goal['count'] for x,k in recipes.get(goal['item'],{}).items() if x in recipes} if isinstance(goal,dict) else {}
        for child,w in weights.items():
            v=raw.get(child);valid=type(v) in (int,float) and math.isfinite(v) and v>=1
            lb=workload(recipes,child,children[child],task['inventory']) if child in children and 'inventory' in task else None
            out.append(dict(episode_id=episode['episode_id'],sample_id=episode['sample_id'],unit_id=episode['unit_id'],
                 experiment_config=episode['experiment_config'],parent_id=parent,child_id=child,
                 estimate_raw=v if valid else None,estimate_missing=child not in raw,
                 estimate_invalid=child in raw and not valid,fallback_one=(not valid) if c else None,
                 estimate_recorded=w,normalized_weight=w/total if total else None,structural_reference=lb,
                 raw_estimate_reason=reason,delegation_evidence=ref(d),request_evidence=ref(c) if c else None))
    return out

def reconstruct_episode(e,g,root,cfg,invalid):
    ep=e['episode_id']; problems=[]; mismatches=[]
    er=g['episodes'];sr=g['scores']
    if len(er)!=1:problems.append('episode_count_'+str(len(er)))
    if len(sr)!=1:problems.append('score_count_'+str(len(sr)))
    original=sr[0] if len(sr)==1 else {}; episode=er[0] if len(er)==1 else {}
    for r in er+sr:
        if r.get('sample_id')!=e['sample_id'] or r.get('experiment_config')!=e['experiment_config']:
            problems.append('sample_or_config_identity_mismatch')
    for kind,rr in g.items():
        if kind.startswith('_'):continue
        for r in rr:
            if r.get('run_id')!=RUNS[e['unit_id']] or r.get('unit_id')!=e['unit_id']:
                problems.append('event_run_or_unit_identity_mismatch')
    if len(episode.get('tree',[]))>1 and not g['delegation_events']:
        problems.append('delegation_events_missing')
    if ep in invalid or episode.get('validity')!='valid' or original.get('score_validity')!='valid':
        problems.append('original_technical_missing_or_invalidated')
    all_events=[r for k in ('budget_events','tool_events','node_results','delegation_events','protocol_events','calls') for r in g[k]
                if r.get('scope','agent')=='agent' and r.get('role')!='judge']
    times=collections.defaultdict(list)
    for r in all_events:times[r.get('timestamp')].append(r)
    ambiguous=[{'timestamp':t,'evidence':[ref(x) for x in rs]} for t,rs in times.items()
               if t is None or len({r['_kind'] for r in rs})>1]
    if ambiguous:problems.append('order_ambiguous')
    for kind in ('tool_events','budget_events','calls'):
        ts=[r.get('timestamp','') for r in g[kind]]
        if ts!=sorted(ts):
            problems.append('nonmonotonic_'+kind)
            ambiguous.append({'stream':kind,'reason':'nonmonotonic_timestamps'})
    ledger=ledger_replay(g,e['experiment_config']['budget'],policy(cfg,e['experiment_config']['method_id']))
    if episode and episode.get('actual_tokens')!=ledger['used']:
        ledger['issues'].append(dict(reason='episode_token_total_mismatch',recorded=episode.get('actual_tokens'),replayed=ledger['used']))
    if ledger['issues']:problems.append('ledger_not_exact')
    metrics={k:None for k in METRICS};metrics['actual_tokens']=ledger['used'] if not ledger['issues'] else None
    call_links=[]
    for t in g['tool_events']:
        preceding=[c for c in g['calls'] if c.get('node_id')==t.get('node_id') and c.get('timestamp','')<t.get('timestamp','')]
        latest=max((c.get('timestamp','') for c in preceding),default=None)
        matching=[c for c in preceding if c.get('timestamp')==latest]
        call_links.append(dict(tool_evidence=ref(t),request_evidence=ref(matching[0]) if len(matching)==1 else None,
                               association_rule='nearest preceding completed call at the same node; inferred, no request ID on legacy tool log',
                               status='unique_temporal_candidate' if len(matching)==1 else 'unknown'))
    sample=None;sample_identity=None;milestone=None;branch_snapshots=[];tool_mismatch=[];evidence=[]
    integration_margin=None;branch_coverage=None;direct_unproposed=None;counts={};strict_evidence=[]
    tools=g['tool_events']; denials=ledger['denials']; allcomplete=False
    if e['unit_id']!='U2':
        path=root/'data/synthetic/D1.1'/e['unit_id']/(e['sample_id']+'.json')
        if not path.exists():problems.append('frozen_sample_missing')
        else:
            sample=json.loads(path.read_text(encoding='utf-8'))
            sample_identity=dict(path=str(path),sha256=file_hash(path),content_sha256=sample.get('content_sha256'))
            if digest({'goal':sample['goal'],'recipes':sample['recipes']})!=sample.get('content_sha256') or episode.get('sample_sha256')!=sample.get('content_sha256'):
                problems.append('frozen_sample_hash_mismatch')
            env=Craft(sample);replay_failed=False; counts=dict(craft=0,craft_count_gt1=0,invalid=0,craft_gt1_success=0,craft_output=0)
            direct=set()
            for t in tools:
                try:
                    a=t['action'];before=env.stock.get(a.get('item'),0);before_milestones=set(env.milestones);result=env.step(a)
                    if a.get('tool')=='craft':
                        counts['craft']+=1
                        counts['craft_output']+=int(result['ok'])
                        if isinstance(a.get('count'),(int,float)) and a['count']>1:
                            counts['craft_count_gt1']+=1;counts['craft_gt1_success']+=int(result['ok'])
                            evidence.append(dict(kind='craft_count_gt1',evidence=ref(t),action=a,
                                                 inventory_delta=env.stock.get(a.get('item'),0)-before,result=result))
                    if not result['ok']:counts['invalid']+=1
                    if result!=t['result']:tool_mismatch.append(dict(evidence=ref(t),recorded=t['result'],replayed=result))
                    state=env.branch_state();branch_snapshots.append((t,state.copy(),env.complete()))
                    if t.get('node_id')=='root':direct.update(env.milestones-before_milestones)
                    if milestone is None and all(state.values()):milestone=t
                except (KeyError,TypeError,ValueError) as ex:
                    replay_failed=True;tool_mismatch.append(dict(evidence=ref(t),reason=str(ex)));break
            if tool_mismatch:problems.append('tool_feedback_replay_mismatch')
            if not replay_failed:
                metrics.update(main_score=int(env.complete()),necessary_branch_unfinished_rate=sum(not v for v in env.branch_state().values())/len(env.branch_state()),
                               craft_count_gt1=bool(counts['craft_count_gt1']),invalid_action=bool(counts['invalid']))
                allcomplete=all(env.branch_state().values())
                nonroot=[n.get('goal',{}).get('item') for n in episode.get('tree',[]) if n.get('node_id')!='root' and n.get('parent_id') is not None and isinstance(n.get('goal'),dict)]
                branch_coverage={b['item']:any(contains(env.recipes,item,b['item']) for item in nonroot) for b in sample['necessary_branches']}
                metrics['unproposed_branch_rate']=sum(not v for v in branch_coverage.values())/len(branch_coverage)
                direct_unproposed=[b for b,v in branch_coverage.items() if not v and b in direct]
                # Tool file order is reliable within its stream. Cross-stream ties invalidate timing-dependent metrics.
                if not ambiguous:
                    local=[];global_=[];integration=[];root_op=[];strict=[];unknown_node=False;unknown_strict=False
                    nodes={n['node_id']:n.get('goal') for n in episode.get('tree',[])}
                    for d,s in denials:
                        prior=[x for x in branch_snapshots if x[0].get('timestamp','')<d.get('timestamp','')]
                        state=prior[-1][1] if prior else {b['item']:False for b in sample['necessary_branches']}
                        root_done=prior[-1][2] if prior else False
                        if state!=d.get('necessary_state'):mismatches.append(dict(kind='denial_state',evidence=ref(d),replay=state,original=d.get('necessary_state')))
                        goal=nodes.get(d['node']);mapped=None
                        if isinstance(goal,dict):mapped=any(not v and contains(env.recipes,b,goal.get('item')) for b,v in state.items())
                        if mapped is None and d['reason']=='subtree_budget':unknown_node=True
                        local.append(d['reason']=='subtree_budget' and mapped is True)
                        global_.append(d['reason']=='global_budget' and not all(state.values()))
                        integration.append(all(state.values()))
                        eligible=all(state.values()) and not root_done and d['node']=='root'
                        root_op.append(eligible)
                        # An opportunity is the first root denial after the milestone, independent of child denials.
                        # Denied requests carry no response: only explicit final-stage evidence is admissible.
                        explicit=d.get('phase') in ('final_integration','final_execution')
                        strict.append(eligible and explicit)
                        if eligible and not explicit:unknown_strict=True
                        strict_evidence.append(dict(evidence=ref(d),unfinished_branch_node=mapped,
                                 root_opportunity=eligible,strict_intent=True if eligible and explicit else None,
                                 reason='explicit_stage' if explicit else 'unsent_response_intent_unobservable',accounts=s))
                    metrics.update(starvation_local_necessary_branch=True if any(local) else None if unknown_node else False,
                        starvation_global_necessary_branch=any(global_),starvation_integration=any(integration),
                        root_integration_opportunity_denied=any(root_op),strict_integration_call_denied=True if any(strict) else None if unknown_strict else False)
                    if milestone and not ledger['issues']:
                        prior=[s for r,s in ledger['snapshots'] if r.get('timestamp','')<milestone.get('timestamp','')]
                        if prior:integration_margin={**prior[-1],'at_tool_event':ref(milestone)}
                        else:problems.append('no_ledger_snapshot_at_milestone')
                else:problems.append('timing_dependent_diagnostics_unknown')
                if original.get('main_score')!=metrics['main_score']:mismatches.append(dict(kind='environment_reward',original=original.get('main_score'),replay=metrics['main_score']))
    # Final and stopping diagnostics use exact node results; no semantic judge.
    nr=g['node_results'];roots=[r for r in nr if r.get('node_id')=='root']
    stops=[r for r in nr if r.get('reason')=='model_stopped']
    tree={n['node_id']:n.get('goal') for n in episode.get('tree',[])}
    premature=[]
    for r in stops:
        if not sample:continue
        prior=[t for t in tools if t.get('timestamp','')<r.get('timestamp','')]
        inv=prior[-1].get('result',{}).get('inventory') if prior else {}
        goal=tree.get(r['node_id'])
        if inv is not None and isinstance(goal,dict):
            premature.append(inv.get(goal['item'],0)<goal['count'])
    if sample and not ambiguous and roots:metrics['final_without_goal']=any(premature)
    if nr:metrics['context_limit']=any(r.get('reason')=='context_exhausted' for r in nr)
    if not roots:problems.append('root_stop_record_missing')
    # Match only actions the historical runner actually dispatches. A response
    # containing actions+children is explicitly rejected, not a missing tool log.
    # Management responses are estimates, never tool execution requests.
    dispatch_evidence=[]
    for c in g['calls']:
        if c.get('requested_role')=='management' or c.get('role')=='judge':continue
        try:obj=parse_json(c.get('response') or '')
        except ValueError:continue
        has_actions=isinstance(obj.get('actions'),list) and bool(obj['actions'])
        later=[x.get('timestamp','') for x in g['calls'] if x.get('node_id')==c.get('node_id') and x.get('timestamp','')>c.get('timestamp','')]
        end=min(later) if later else None
        in_window=lambda x: x.get('node_id')==c.get('node_id') and x.get('timestamp','')>c.get('timestamp','') and (end is None or x.get('timestamp','')<end)
        if has_actions and obj.get('children'):
            rejected=[x for x in g['protocol_events'] if in_window(x) and x.get('adaptation')=='conflicting_actions_children_rejected' and x.get('raw_object')==obj]
            dispatch_evidence.append(dict(request_evidence=ref(c),decision='conflicting_actions_children_rejected',protocol_evidence=[ref(x) for x in rejected]))
            if len(rejected)!=1:problems.append('protocol_rejection_not_uniquely_verified')
            continue
        if ('final' in obj or obj.get('children')) and not has_actions:continue
        actions=obj.get('actions',[])
        if not sample and 'actions' not in obj and obj.get('tool') in ('search_articles','read_article'):actions=[obj]
        if not isinstance(actions,list):continue
        expected_actions=[x for x in actions[:4] if isinstance(x,dict)]
        if not expected_actions:continue
        actual=[x for x in tools if in_window(x)]
        # The original runner stops dispatching remaining actions if root is complete.
        completed=next((i for i,t in enumerate(actual) if sample and t.get('result',{}).get('target_completed')),None)
        if completed is not None:expected_actions=expected_actions[:completed+1]
        matched=expected_actions==[t.get('action') for t in actual]
        dispatch_evidence.append(dict(request_evidence=ref(c),decision='dispatch_matched' if matched else 'dispatch_mismatch',
            expected_actions=expected_actions,tool_evidence=[ref(x) for x in actual],association='same node, after response before next response at that node; temporal inference'))
        if not matched:problems.append('recorded_tool_actions_missing')
    if sample and metrics['main_score'] is not None and (tool_mismatch or 'frozen_sample_hash_mismatch' in problems):
        # Keep replay for inspection but do not certify it as an exact diagnostic.
        problems.append('environment_validity_requires_review')
    for key in METRICS:
        if key in original and metrics[key] is not None and original[key] is not None and original[key]!=metrics[key]:
            mismatches.append(dict(kind='diagnostic_difference',metric=key,original=original[key],reconstructed=metrics[key]))
    raw_metrics=metrics.copy()
    if ledger['issues']:
        for k in ('starvation_local_necessary_branch','starvation_global_necessary_branch',
                  'starvation_integration','root_integration_opportunity_denied','strict_integration_call_denied'):
            metrics[k]=None
        integration_margin=None
    if not g['calls']:
        problems.append('calls_missing_cannot_certify_action_coverage')
        metrics={k:None for k in METRICS}
    if not er or not sr or any(x in problems for x in ('sample_or_config_identity_mismatch','event_run_or_unit_identity_mismatch','original_technical_missing_or_invalidated')):
        metrics={k:None for k in METRICS}
    elif any(x in problems for x in ('frozen_sample_hash_mismatch','recorded_tool_actions_missing','tool_feedback_replay_mismatch','protocol_rejection_not_uniquely_verified')):
        metrics={k:None if k!='actual_tokens' else v for k,v in metrics.items()}
    if branch_coverage is not None and original.get('unproposed_necessary_branches') is not None:
        proposed_missing=sorted(b for b,v in branch_coverage.items() if not v)
        if proposed_missing!=sorted(original['unproposed_necessary_branches']):
            mismatches.append(dict(kind='plan_coverage_definition_difference',
                original=original['unproposed_necessary_branches'],nonroot_only_unproposed=proposed_missing))
    if not er:status='unreconstructable'
    elif problems or metrics.get('strict_integration_call_denied') is None and sample:status='partially_reconstructable'
    else:status='reconstructable'
    return dict(**e,status=status,reasons=sorted(set(problems)),original_score=original,
        original_episode_evidence=[ref(r) for r in er],score_evidence=[ref(r) for r in sr],metrics=metrics,
        original_actual_tokens=episode.get('actual_tokens'),uncertified_replay_metrics=raw_metrics,ledger_terminal=ledger['terminal'],
        ledger_issues=ledger['issues'],ledger_exact=not ledger['issues'],order_ambiguous=ambiguous,
        sample_identity=sample_identity,tool_feedback_differences=tool_mismatch,diagnostic_differences=mismatches,
        necessary_branches_complete=allcomplete if sample else None,first_all_branches_complete=ref(milestone) if milestone else None,
        integration_margin=integration_margin,nonroot_plan_coverage=branch_coverage,
        unproposed_completed_by_root=direct_unproposed,action_counts=counts,quantity_evidence=evidence,
        denial_evidence=strict_evidence,tool_request_links=call_links,dispatch_evidence=dispatch_evidence,root_stop=[{'reason':r.get('reason'),'evidence':ref(r)} for r in roots],
        retrieval_actions=[{'tool':r.get('action',{}).get('tool'),'ok':r.get('result',{}).get('ok'),'evidence':ref(r)} for r in tools] if not sample else None,
        node_count=len(episode.get('tree',[])),delegations=len(g['delegation_events'])),weight_rows(g,e,sample)

def reconstruct(args):
    started=time.monotonic();prepared=pathlib.Path(args.prepared)
    man=json.loads((prepared/'manifest.json').read_text(encoding='utf-8'))
    recovery_record=None
    if args.recovery_of:
        prior=pathlib.Path(args.recovery_of)
        previous=prior/'manifest.json' if (prior/'manifest.json').exists() else prior/'reconstruction/manifest.json'
        recovery_record=json.loads(previous.read_text(encoding='utf-8'))
        if recovery_record.get('phase')!=args.phase or recovery_record.get('task_id')!='SUP-01':
            raise ValueError('Recovery identity/phase mismatch')
    for name,key in [('expected-matrix.jsonl','expected_sha256'),('validation-ids.json','validation_ids_sha256'),('validation-mapping.jsonl','validation_mapping_sha256')]:
        if file_hash(prepared/name)!=man[key]:raise RuntimeError('Frozen manifest mutated: '+name)
    if man['actual_version']!=version():raise RuntimeError('Implementation/platform changed since prepare; freeze a new attempt')
    if man['confirmed_expected_rows']!=10100 or man['issues']:raise RuntimeError('Matrix incomplete; keep fixed denominator and resolve source gap')
    if args.phase=='formal' and not getattr(args,'validation_reconstruction',None):raise ValueError('Formal requires unchanged fixed validation reconstruction for reuse')
    root=pathlib.Path(man['resource_root']);out=fresh(args.output)
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    expected=[r for r in rows(prepared/'expected-matrix.jsonl') if args.phase=='formal' or r['validation']]
    selected={e['episode_id'] for e in expected}
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    db=sqlite3.connect(out/'evidence.sqlite')
    save(out/'manifest.json',dict(task_id='SUP-01',phase=args.phase,started=stamp(),state='indexing',prepared=str(prepared),
        actual_version=version(),expected_count=len(expected),gpus=0,new_model_tokens=0,recovery_of=args.recovery_of,
        prior_attempt_manifest=recovery_record,recovery_cost_rule='prior CPU and disk records retained; new predictions/tokens always zero'))
    inventory,errors=index_sources(db,root,selected,out)
    reuse={};reuse_weights=collections.defaultdict(list)
    reuse_path=getattr(args,'validation_reconstruction',None)
    if reuse_path:
        if args.phase!='formal':raise ValueError('Validation reuse applies only to formal')
        rp=pathlib.Path(reuse_path);rm=json.loads((rp/'manifest.json').read_text())
        if rm['phase']!='validation' or rm['actual_version']!=version() or pathlib.Path(rm['prepared']).resolve()!=prepared.resolve():
            raise RuntimeError('Validation reuse version/phase/prepared mismatch')
        if file_hash(rp/'diagnostics.jsonl')!=rm['diagnostics_sha256']:raise RuntimeError('Validation diagnostics changed')
        old=json.loads((rp/'source-index.json').read_text())
        signature=lambda index: {(x['path'],x.get('exists'),x.get('sha256'),x.get('bytes')) for x in index}
        if signature(old)!=signature(inventory):raise RuntimeError('Source logs changed since validation')
        reuse={r['episode_id']:r for r in rows(rp/'diagnostics.jsonl')}
        target={e['episode_id'] for e in expected if e['validation']}
        if set(reuse)!=target:raise RuntimeError('Validation coverage mismatch; do not silently drop validation rows')
        if file_hash(rp/'weights.jsonl')!=rm['weights_sha256']:raise RuntimeError('Validation weights changed')
        for r in reuse.values():
            si=r.get('sample_identity')
            if si and file_hash(si['path'])!=si['sha256']:raise RuntimeError('Frozen sample changed since validation')
        for w in rows(rp/'weights.jsonl'):reuse_weights[w['episode_id']].append(w)
    invalid={u:invalidated_episodes(runpath(root,u)) for u in RUNS}
    if reuse_path and digest({u:sorted(v) for u,v in invalid.items()})!=rm['invalidations_sha256']:
        raise RuntimeError('Original invalidations changed since validation')
    total=collections.Counter()
    with (out/'diagnostics.jsonl').open('w',encoding='utf-8') as f,(out/'weights.jsonl').open('w',encoding='utf-8') as w:
        for e in expected:
            g=fetch(db,e['episode_id'])
            try:
                if e['episode_id'] in reuse:
                    r=dict(reuse[e['episode_id']],reused_from=str(reuse_path));weights=reuse_weights[e['episode_id']]
                else:r,weights=reconstruct_episode(e,g,root,cfg,invalid[e['unit_id']])
            except Exception as ex:
                import traceback
                r=dict(**e,status='unreconstructable',reasons=['reconstruction_exception'],exception=repr(ex),traceback=traceback.format_exc(),metrics={k:None for k in METRICS})
                weights=[]
            unit_sources=[x for x in inventory if x['unit']==e['unit_id']]
            source_bad=any(x.get('changed_during_read') for x in unit_sources) or any(x['path'].startswith(str(runpath(root,e['unit_id']))) for x in errors)
            if source_bad:
                r['reasons'].append('source_changed_or_malformed');r['status']='partially_reconstructable'
                r['metrics']={k:None for k in METRICS}
            emit(f,r)
            for x in weights:emit(w,x)
            total[r['status']]+=1
    db.close()
    save(out/'completion.json',dict(phase=args.phase,expected=len(expected),written=sum(total.values()),states=total,
         source_read_errors=len(errors),source_changes=[r for r in inventory if r.get('changed_during_read')],
         elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         temporary_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
         budget=dict(cpu_wall_plan_seconds=14400,memory_limit_bytes=8*1024**3,disk_plan_bytes=16*1024**3,gpus=0,new_tokens=0),
         interpretation='Process completion is not exact scientific reconstruction; inspect per-episode states and evidence.'))
    current=json.loads((out/'manifest.json').read_text())
    current.update(state='reconstruction_written_inspect_completion',ended=stamp(),diagnostics_sha256=file_hash(out/'diagnostics.jsonl'),weights_sha256=file_hash(out/'weights.jsonl'),invalidations_sha256=digest({u:sorted(v) for u,v in invalid.items()}),validation_reused=len(reuse))
    save(out/'manifest.json',current)
    print(json.dumps({'directory':str(out),'states':total}))

def exact_mcnemar(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n) if n else 1.

def stratified_ci(values, sample_ids, unit):
    rng=np.random.Generator(np.random.PCG64(20261130))
    strata=collections.defaultdict(list)
    for i,s in enumerate(sample_ids):
        key='all' if unit=='U2' else s.split('-test-',1)[1].rsplit('-',1)[0]
        strata[key].append(i)
    result=np.zeros(10000)
    for key in sorted(strata):
        idx=np.array(strata[key]); drawn=rng.integers(0,len(idx),size=(10000,len(idx)))
        result+=values[idx[drawn]].sum(axis=1)
    return [float(x) for x in np.quantile(result/len(values),[.025,.975])]

def paired_record(a,b,ids,unit,label,binary=False):
    valid=[i for i,(x,y) in enumerate(zip(a,b)) if x is not None and y is not None]
    rec=dict(unit=unit,comparison=label,expected=len(ids),identifiable=len(valid),missing=len(ids)-len(valid),
             p_label='exploratory, uncorrected',bootstrap_seed=20261130,bootstrap_replicates=10000)
    if binary:
        n01=sum(a[i]==0 and b[i]==1 for i in valid);n10=sum(a[i]==1 and b[i]==0 for i in valid)
        k=len(ids)-len(valid);s=sum(float(a[i])-float(b[i]) for i in valid)
        rec.update(n01=n01,n10=n10,difference_bounds=[(s-k)/len(ids),(s+k)/len(ids)])
    if len(valid)!=len(ids):
        rec.update(mean_difference=None,ci95=None,exact_p=None,status='incomplete_pairs_no_full_denominator_inference');return rec
    diff=np.array(a,dtype=float)-np.array(b,dtype=float)
    rec.update(mean_difference=float(diff.mean()),ci95=stratified_ci(diff,ids,unit),status='complete')
    if binary:rec['exact_p']=exact_mcnemar(rec['n01'],rec['n10'])
    return rec

def analyze(args):
    src=pathlib.Path(args.reconstruction);out=fresh(args.output)
    rr=list(rows(src/'diagnostics.jsonl'));groups=collections.defaultdict(list)
    for r in rr:groups[(r['unit_id'],digest(r['experiment_config']))].append(r)
    summaries=[];paired=[];policy_tables=[]
    for (u,c),rs in groups.items():
        config=rs[0]['experiment_config'];n=len(rs)
        original_valid=[r for r in rs if r.get('original_score',{}).get('score_validity')=='valid' and 'original_technical_missing_or_invalidated' not in r.get('reasons',[])]
        successes=sum(r['original_score'].get('main_score',0) for r in original_valid)
        row=dict(unit=u,configuration=config,expected=n,formal_M=COUNTS[u][0],valid=len(original_valid),technical_missing=n-len(original_valid),
                 legal_zero_scores=sum(r['original_score'].get('main_score')==0 for r in original_valid),successes=successes,
                 success_rate_bounds=[successes/n,(successes+n-len(original_valid))/n],
                 states=dict(collections.Counter(r['status'] for r in rs)),metrics={})
        for k in METRICS:
            vals=[r['metrics'].get(k) for r in rs];known=[v for v in vals if v is not None]
            binary=bool(known) and all(isinstance(v,bool) for v in known)
            row['metrics'][k]=dict(identifiable=len(known),unknown=n-len(known),mean=float(np.mean(known)) if known else None)
            if binary:row['metrics'][k]['rate_bounds']=[sum(known)/n,(sum(known)+n-len(known))/n]
            a=[r.get('original_score',{}).get(k) if k!='actual_tokens' else r.get('original_actual_tokens') for r in rs]
            if any(v is not None for v in a):
                rec=paired_record(vals,a,[r['sample_id'] for r in rs],u,'reconstructed_minus_original:'+k,
                                  k not in ('actual_tokens','necessary_branch_unfinished_rate','unproposed_branch_rate'))
                rec['configuration']=config;paired.append(rec)
        margins=[r['integration_margin']['parent_available'] for r in rs if r.get('integration_margin') is not None]
        globals_=[r['integration_margin']['global_unspent'] for r in rs if r.get('integration_margin') is not None]
        def dist(v):
            return dict(valid_n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,
                        quantiles=dict(zip(('p05','p25','p75','p95'),map(float,np.quantile(v,[.05,.25,.75,.95]))))) if v else dict(valid_n=0,mean=None,median=None,quantiles=None)
        row['integration_parent_margin']=dist(margins);row['integration_global_margin']=dist(globals_)
        row['all_branches_completed_n']=sum(r.get('necessary_branches_complete') is True for r in rs)
        craft=sum(r.get('action_counts',{}).get('craft',0) for r in rs)
        multi=sum(r.get('action_counts',{}).get('craft_count_gt1',0) for r in rs)
        row['craft_count_gt1_actions']=dict(n=multi,all_craft_actions=craft,rate=multi/craft if craft else None,
            affected_samples=sum(r['metrics'].get('craft_count_gt1') is True for r in rs),sample_denominator=n)
        row['root_direct_unproposed_branches']=sum(len(r.get('unproposed_completed_by_root') or []) for r in rs)
        row['unproposed_branches']=sum(sum(not v for v in (r.get('nonroot_plan_coverage') or {}).values()) for r in rs)
        row['whole_denominator_actual_token_mean']=sum(r['metrics']['actual_tokens'] for r in rs)/n if all(r['metrics']['actual_tokens'] is not None for r in rs) else None
        summaries.append(row)
    by=collections.defaultdict(dict)
    for r in rr:by[(r['unit_id'],r['experiment_config']['budget'],r['experiment_config']['perturbation'])][(r['experiment_config']['method_id'],r['sample_id'])]=r
    for (u,b,p),table in by.items():
        if u=='U2':continue  # descriptive S/P/E/A by budget only
        baselines=['P','E'] if u in ('U1','U4') else sorted({m for m,s in table if m!='A'})
        if u in ('U3','U4') and b!=16384:continue
        ids=sorted({s for m,s in table if m=='A'})
        for baseline in baselines:
            for k in METRICS:
                a=[table.get(('A',s),{}).get('metrics',{}).get(k) for s in ids]
                bb=[table.get((baseline,s),{}).get('metrics',{}).get(k) for s in ids]
                if not ids:continue
                binary=k not in ('actual_tokens','necessary_branch_unfinished_rate','unproposed_branch_rate')
                rec=paired_record(a,bb,ids,u,f'A-minus-{baseline}:{k}',binary)
                rec.update(budget=b,perturbation=p);policy_tables.append(rec)
    save(out/'cell-summary.json',summaries);save(out/'original-new-paired.json',paired)
    save(out/'policy-paired.json',policy_tables)
    wr=list(rows(src/'weights.jsonl'));parents=collections.defaultdict(list)
    episode_lookup={r['episode_id']:r for r in rr}
    for w in wr:parents[(w['unit_id'],digest(w['experiment_config']),w['sample_id'],w['parent_id'],w['delegation_evidence']['record_id'])].append(w)
    correlations=[]
    def ranks(v):
        a=np.array(v);return np.array([(np.sum(a<x)+(np.sum(a==x)-1)/2) for x in a])
    for (u,c,s,p,d),ww in parents.items():
        ww=[w for w in ww if w['structural_reference'] is not None]
        weights=[w['estimate_recorded'] for w in ww];lb=[w['structural_reference']['total_atomic_lower_bound'] for w in ww]
        corr=float(np.corrcoef(ranks(weights),ranks(lb))[0,1]) if len(ww)>1 and len(set(weights))>1 and len(set(lb))>1 else None
        associated=episode_lookup.get(ww[0]['episode_id'],{}) if ww else {}
        correlations.append(dict(unit=u,configuration=ww[0]['experiment_config'] if ww else None,config_hash=c,sample_id=s,parent_id=p,delegation_id=d,
             associated_episode_metrics=associated.get('metrics'),association_interpretation='observational only; parents cluster within sample',
             rank_correlation=corr,children=len(ww),long_branch_weight_share=sum(w['normalized_weight'] for w in ww if w['structural_reference']['total_atomic_lower_bound']==max(lb)) if lb else None))
    save(out/'parent-weight-correlations.json',correlations)
    clustered=[]
    for u,c in sorted({(r['unit'],r['config_hash']) for r in correlations}):
        data=[r for r in correlations if (r['unit'],r['config_hash'])==(u,c) and r['rank_correlation'] is not None]
        rs=[r for r in rr if r['unit_id']==u and digest(r['experiment_config'])==c];ids=sorted(r['sample_id'] for r in rs)
        clusters=collections.defaultdict(list)
        for r in data:clusters[r['sample_id']].append(r['rank_correlation'])
        sums=np.array([sum(clusters[s]) for s in ids]); ns=np.array([len(clusters[s]) for s in ids]); rng=np.random.Generator(np.random.PCG64(20261130))
        strata=collections.defaultdict(list)
        for i,s in enumerate(ids):strata[s.split('-test-')[1].rsplit('-',1)[0]].append(i)
        numer=np.zeros(10000);denom=np.zeros(10000)
        for key in sorted(strata):
            idx=np.array(strata[key]);draw=idx[rng.integers(0,len(idx),size=(10000,len(idx)))];numer+=sums[draw].sum(axis=1);denom+=ns[draw].sum(axis=1)
        dist_=numer[denom>0]/denom[denom>0]
        ww=[w for w in wr if w['unit_id']==u and digest(w['experiment_config'])==c]
        clustered.append(dict(unit=u,config_hash=c,parent_n=len(data),sample_n=len(clusters),expected_samples=len(ids),
            mean_parent_correlation=float(sums.sum()/ns.sum()) if ns.sum() else None,
            cluster_ci95=[float(v) for v in np.quantile(dist_,[.025,.975])] if len(dist_) else None,
            bootstrap_identifiable_replicates=len(dist_),fallback_identifiable=sum(w['fallback_one'] is not None for w in ww),
            fallback_one=sum(w['fallback_one'] is True for w in ww),missing_estimates=sum(w['estimate_missing'] for w in ww),
            invalid_estimates=sum(w['estimate_invalid'] for w in ww),child_estimates=len(ww)))
    save(out/'weight-cluster-summary.json',clustered)
    save(out/'analysis-manifest.json',dict(source=str(src),diagnostics_sha256=file_hash(src/'diagnostics.jsonl'),
         weights_sha256=file_hash(src/'weights.jsonl'),actual_version=version(),created=stamp(),exploratory=True,
         bootstrap='PCG64 20261130, 10000, same-sample configuration pairing; synthetic eight-stratum resampling',
         p_values='McNemar exact, uncorrected; no significance gate',
         limitations=['No causal mediation claim','U2 historical judge retained without new semantic evaluation',
          'Missing pairs suppress whole-denominator point estimates and confidence intervals',
          'Structural work lower bounds are not token oracle estimates']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare',help='Read only manifests; freeze 10100 rows and 49 validation samples / 794 episodes (U2 may expand)')
    a.add_argument('--resource-root',required=True);a.add_argument('--output',required=True);a.add_argument('--recovery-of')
    a=sub.add_parser('reconstruct',help='CPU only; stream original logs into disk index, then replay selected episodes')
    a.add_argument('--prepared',required=True);a.add_argument('--phase',choices=['validation','formal'],required=True)
    a.add_argument('--output',required=True);a.add_argument('--recovery-of');a.add_argument('--validation-reconstruction')
    a=sub.add_parser('analyze',help='Compute all cells, paired diagnostics, policy comparisons and clustered weight references')
    a.add_argument('--reconstruction',required=True);a.add_argument('--output',required=True)
    a=sub.add_parser('execute',help='Independent stage: reconstruction then complete analysis; use remote-job for execution')
    a.add_argument('--prepared',required=True);a.add_argument('--phase',choices=['validation','formal'],required=True)
    a.add_argument('--output',required=True);a.add_argument('--recovery-of');a.add_argument('--validation-reconstruction')
    args=p.parse_args()
    if args.command=='execute':
        stage=fresh(args.output)
        reconstruct(argparse.Namespace(prepared=args.prepared,phase=args.phase,output=str(stage/'reconstruction'),recovery_of=args.recovery_of,validation_reconstruction=args.validation_reconstruction))
        analyze(argparse.Namespace(reconstruction=str(stage/'reconstruction'),output=str(stage/'analysis')))
        return
    return dict(prepare=prepare,reconstruct=reconstruct,analyze=analyze)[args.command](args)

if __name__=='__main__':main()
