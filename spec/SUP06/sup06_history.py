"""Read-only historical association. Keep original scores/version; replay comparable fields."""
import json
from types import SimpleNamespace
from sup02 import ROOT, rows, file_hash, Craft, tools

REV='b968826d9c46dd6066d109eabc6255188de91218'
def historical_audit(cfg):
    from sup06 import ids,load_sample,METHODS
    free=ROOT/'formal/U4/runs/20261202T123230-41feea0349'
    scaffold=ROOT/'supplement/S1.0/20261206T010647Z/task_3_SUP-03/attempt-0004'
    out=dict(expected=560,links={},evidence={},issues=[],role_sensitivity='original validation flags retained; primary remains all80',interpretation='8B F/G span implementation versions: descriptive only, never same-version causal')
    dirs=[(free,False)]+[(d,True) for phase in ['validation','formal'] for d in sorted((scaffold/phase).glob('*')) if d.is_dir()]
    for d,is_g in dirs:
        try:
            for name in ['manifest.json','episodes.jsonl','scores.jsonl','calls.jsonl','tool_events.jsonl','budget_events.jsonl','delegation_events.jsonl','scaffold_events.jsonl']:
                p=d/name
                if p.exists():out['evidence'][str(p)]=file_hash(p)
            mf=json.loads((d/'manifest.json').read_text()); ss={s['episode_id']:s for s in rows(d/'scores.jsonl')}
            streams={k:{} for k in ['calls','tool_events','budget_events','delegation_events','scaffold_events']}
            for k in streams:
                for r in rows(d/(k+'.jsonl')):streams[k].setdefault(r['episode_id'],[]).append(r)
            for e in rows(d/'episodes.jsonl'):
                ec=e.get('experiment_config',e); m=e.get('arm_id',ec.get('method_id'))
                if is_g and m not in ['P0','E0','A0']:continue
                if not is_g and (m not in ['S','P','E','A'] or ec['budget']!=16384 or ec['perturbation']!='none'):continue
                sid=e['sample_id']; arm=m[0]+('-G' if is_g else '-F'); key=sid+'__'+arm
                if sid not in ids('test'):continue
                if key in out['links']:raise RuntimeError('duplicate historical identity '+key)
                score=ss[e['episode_id']]; sample,path=load_sample(sid); calls=streams['calls'].get(e['episode_id'],[]); reasons=[]
                env=Craft(sample)
                try:
                    assert ec['budget']==16384 and ec.get('perturbation','none')=='none'
                    assert e['sample_sha256']==sample['content_sha256']
                    assert calls and all(r['model_revision']==REV and r['status']=='completed' and r['messages'][0]['content'].startswith(tools('I0')) for r in calls)
                    for t in streams['tool_events'].get(e['episode_id'],[]):assert env.step(t['action'])==t['result']
                    assert score['score_validity']=='valid' and int(env.complete())==score['main_score']
                    rate=sum(not v for v in env.branch_state().values())/len(env.branch_state())
                    assert abs(rate-score['necessary_branch_unfinished_rate'])<1e-12
                except (AssertionError,KeyError,ValueError) as exc:reasons.append('I0/model/sample/tool/score compatibility failed: '+repr(exc))
                from sup06_exposure import exposure
                scaffold_events=[r for r in streams['scaffold_events'].get(e['episode_id'],[]) if r.get('event')=='accounts_established']
                proxy=SimpleNamespace(nodes=e['tree'],sample=sample,env=env,root_operation=scaffold_events[0] if scaffold_events else None)
                exp=exposure(proxy,SimpleNamespace(path=d,episode_streams=streams),e['episode_id'],{'arm_id':arm})
                out['links'][key]=dict(sample_id=sid,arm_id=arm,actual_prediction_identity=str(d)+'#'+e['episode_id'],episode_id=e['episode_id'],score_record_id=score['record_id'],run=str(d),original_validation=e.get('validation',sid.endswith('-0001') if is_g else False),source_version=e.get('actual_version',mf.get('version')),original_episode=e,original_score=score,comparable=not reasons,incompatibility=reasons,metrics=dict(main_score=score['main_score'],necessary_branch_unfinished_rate=score['necessary_branch_unfinished_rate']),exposure=exp,model_revision=REV)
        except Exception as exc:out['issues'].append(dict(path=str(d),error=repr(exc)))
    out.update(found=len(out['links']),comparable=sum(x['comparable'] for x in out['links'].values()))
    out['missing']=[sid+'__'+arm for sid in ids('test') for arm in METHODS if sid+'__'+arm not in out['links']]
    return out
