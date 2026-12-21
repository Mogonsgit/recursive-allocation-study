"""SUP06 fixed question paired primary Holm14 and historical descriptive comparisons."""
import json,time
import numpy as np
from sup02 import rows,save,file_hash,mcnemar
ARMS=['S-F','P-F','E-F','A-F','P-G','E-G','A-G']
METRICS=['main_score','necessary_branch_unfinished_rate']

def estimate(v,per_stratum,test=False,binary=False):
    n=len(v); rng=np.random.Generator(np.random.PCG64(20261130))
    boot=np.concatenate([rng.integers(g,g+per_stratum,size=(10000,per_stratum)) for g in range(0,n,per_stratum)],axis=1)
    mean=float(v.mean()); r=dict(difference=mean,ci95=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist(),n=n,nonzero_pairs=int(np.count_nonzero(v)),floor_or_constant=bool(np.all(v==v[0])))
    if test:
        if binary:
            p=mcnemar(v);r.update(discordant_positive=int(sum(v==1)),discordant_negative=int(sum(v==-1)))
        else:
            rng=np.random.Generator(np.random.PCG64(20261130));extreme=0
            for _ in range(100):
                signs=rng.choice([-1,1],size=(1000,n));extreme+=int(np.sum(np.abs((signs*v).mean(axis=1))>=abs(mean)-1e-12))
            p=(extreme+1)/100001
        r['p_raw']=p
    return r

def statistics(y,per_stratum):
    pairs=[(m+'-G',m+'-F') for m in ['P','E','A']]+[('A-'+z,m+'-'+z) for z in ['G','F'] for m in ['P','E']]
    primary=[];costs=[]
    for a,b in pairs:
        for t,metric in enumerate(METRICS):
            primary.append(dict(contrast=a+' minus '+b,metric=metric,**estimate(y[:,ARMS.index(a),t]-y[:,ARMS.index(b),t],per_stratum,True,t==0)))
        costs.append(dict(contrast=a+' minus '+b,metric='actual_tokens',**estimate(y[:,ARMS.index(a),2]-y[:,ARMS.index(b),2],per_stratum)))
    last=0
    for rank,i in enumerate(sorted(range(14),key=lambda i:primary[i]['p_raw'])):
        last=max(last,min(1,(14-rank)*primary[i]['p_raw']));primary[i]['p_holm']=last
    return dict(status='complete',seed=20261130,bootstrap=10000,randomization=100000,primary_holm14=primary,cost_contrasts=costs,rule='eight strata equal weight; all seven arms retained in each question bootstrap row',limitations='Sparse discordance reported. Zero empirical CI does not prove population zero. Null is not equivalence. 14B token fairness is not equal hardware cost.')

def history_analysis(out,dest,y,samples,phase):
    if phase!='formal':return
    h=json.loads((out/'history-audit.json').read_text())
    for p,sha in h['evidence'].items():
        if file_hash(p)!=sha:raise RuntimeError('historical source drift '+p)
    old=np.full((80,7,2),np.nan)
    for x in h['links'].values():
        if x['comparable']:
            for t,m in enumerate(METRICS):old[samples.index(x['sample_id']),ARMS.index(x['arm_id']),t]=x['metrics'][m]
    comparisons=[]
    def add(name,v):
        comparisons.append(dict(contrast=name,exploratory=True,**estimate(v,10)) if np.isfinite(v).all() else dict(contrast=name,status='incomplete_or_incomparable',expected=80,paired_n=int(np.isfinite(v).sum())))
    for j,a in enumerate(ARMS):
        for t,m in enumerate(METRICS):add(a+' 14B-8B '+m,y[:,j,t]-old[:,j,t])
    for m in ['P','E','A']:
        g,f=ARMS.index(m+'-G'),ARMS.index(m+'-F')
        for t,metric in enumerate(METRICS):
            add(m+' historical8B G-F '+metric,old[:,g,t]-old[:,f,t])
            add(m+' (G-F)14-(G-F)8 '+metric,(y[:,g,t]-y[:,f,t])-(old[:,g,t]-old[:,f,t]))
    # Older validation roles were test j1; do not change the all80 primary denominator.
    sensitivity=[]
    keep=[i for i,sid in enumerate(samples) if not any(x['sample_id']==sid and x['original_validation'] for x in h['links'].values())]
    for j,a in enumerate(ARMS):
        sensitivity.append(dict(arm=a,n=len(keep),new_mean=y[keep,j,:2].mean(axis=0).tolist() if np.isfinite(y[keep,j,:2]).all() else None,historical_mean=old[keep,j,:].mean(axis=0).tolist() if np.isfinite(old[keep,j,:]).all() else None))
    sensitivity_contrasts=[]
    if len(keep)==72:
        for j,a in enumerate(ARMS):
            for t,m in enumerate(METRICS):
                v=y[keep,j,t]-old[keep,j,t]
                sensitivity_contrasts.append(dict(contrast=a+' 14B-8B '+m,**estimate(v,9)) if np.isfinite(v).all() else dict(contrast=a+' 14B-8B '+m,status='incomplete',paired_n=int(np.isfinite(v).sum())))
        for m in ['P','E','A']:
            g,f=ARMS.index(m+'-G'),ARMS.index(m+'-F')
            for t,metric in enumerate(METRICS):
                v=((y[:,g,t]-y[:,f,t])-(old[:,g,t]-old[:,f,t]))[keep]
                sensitivity_contrasts.append(dict(contrast=m+' (G-F)14-(G-F)8 '+metric,**estimate(v,9)) if np.isfinite(v).all() else dict(contrast=m+' interaction '+metric,status='incomplete',paired_n=int(np.isfinite(v).sum())))
    current=json.loads((dest/'prediction-score-identity.json').read_text()); exp_comparisons=[]
    for arm in ARMS:
        for key in ['root_execution_coverage','autonomous_delegation','descendant_autonomous_delegation','autonomous_subtasks','max_management_depth']:
            diffs=[]
            for sid in samples:
                new=next((x for x in current if x['sample_id']==sid and x['arm_id']==arm and x['status']=='valid'),None)
                oldx=h['links'].get(sid+'__'+arm)
                nv=new['diagnostics']['exposure'].get(key) if new else None
                ov=oldx['exposure'].get(key) if oldx and oldx['comparable'] else None
                diffs.append(float(nv)-float(ov) if nv is not None and ov is not None else np.nan)
            v=np.array(diffs)
            exp_comparisons.append(dict(arm=arm,metric=key,**estimate(v,10)) if np.isfinite(v).all() else dict(arm=arm,metric=key,status='not_applicable_or_missing',paired_n=int(np.isfinite(v).sum())))
    save(dest/'historical-comparisons.json',dict(exploratory=comparisons,exposure_differences=exp_comparisons,role_sensitivity=sensitivity,role_sensitivity_contrasts=sensitivity_contrasts,missing=h['missing'],issues=h['issues'],interpretation=h['interpretation']))

def analyze(out,attempt,phase):
    from sup06 import ids,METHODS,verify
    f=verify(out); dest=out/attempt/'analysis'/('analysis-'+phase+'-'+str(time.time_ns())); dest.mkdir(parents=True)
    mat=json.loads((out/('validation-matrix.json' if phase=='validation' else 'matrix.json')).read_text()); samples=ids('dev' if phase=='validation' else 'test'); M=len(samples)
    pairs={}; evidence={}; failures=[]; costs=[]; started=set()
    for d in (out/attempt/phase).glob('*'):
        if not d.is_dir(): continue
        mf=json.loads((d/'manifest.json').read_text()); assert mf['version']==f['version']
        started.update(x['cell_id'] for x in rows(d/'cell_starts.jsonl'))
        scores=rows(d/'scores.jsonl'); ss={s['episode_id']:s for s in scores}; assert len(ss)==len(scores)
        failures.extend(rows(d/'failures.jsonl'))
        for e in rows(d/'episodes.jsonl'):
            assert e['cell_id'] not in pairs, 'duplicate prediction'
            s=ss.get(e['episode_id'])
            if e['validity']=='valid' and s and s['score_validity']=='valid' and s['ledger_exact'] and s['tool_replay_exact'] and s['independent_ledger_replay']['issues']==[]: pairs[e['cell_id']]=(e,s)
        for p in d.glob('*.json*'): evidence[str(p)]=file_hash(p)
    # Preserve costs of all selected and invalidated attempts, including failed calls.
    for d in out.glob('attempt-*/'+phase+'/*'):
        if not d.is_dir(): continue
        calls=rows(d/'calls.jsonl'); mf=json.loads((d/'manifest.json').read_text())
        costs.append(dict(path=str(d),selected=d.parent.parent.name==attempt,known_input_tokens=sum(c.get('input_tokens') or 0 for c in calls),known_output_tokens=sum(c.get('output_tokens') or 0 for c in calls),unknown_usage_calls=sum(c.get('output_tokens') is None for c in calls),load_seconds=mf.get('load_seconds'),hold_seconds=mf.get('hold_seconds'),gpu_card_seconds=mf.get('gpu_card_seconds'),status=mf.get('status'),failures=rows(d/'failures.jsonl')))
    metrics=['main_score','necessary_branch_unfinished_rate','actual_tokens','duration_seconds']; y=np.full((M,7,4),np.nan); linked=[]
    for c in mat:
        pair=pairs.get(c['cell_id'])
        if not pair: linked.append(dict(**c,status='technical_missing' if c['cell_id'] in started else 'not_run')); continue
        e,s=pair; i=samples.index(c['sample_id']); j=METHODS.index(c['arm_id'])
        assert e['sample_sha256']==f['samples'][c['sample_id']]['content_sha256']
        assert e['actual_tokens']==s['actual_tokens']<=16384
        for t,key in enumerate(metrics): y[i,j,t]=e[key] if key=='duration_seconds' else s[key]
        linked.append(dict(**c,status='valid',actual_prediction_identity=e['actual_prediction_identity'],episode_id=e['episode_id'],score_record_id=s['record_id'],diagnostics=s,episode=e))
    cells=[]
    for j,arm in enumerate(METHODS):
        valid=int(np.isfinite(y[:,j,0]).sum()); success=int(np.nansum(y[:,j,0]))
        ds=[s for e,s in pairs.values() if e['arm_id']==arm]
        diag={k:dict(valid_n=sum(s.get(k) is not None for s in ds),values=[s.get(k) for s in ds]) for k in ['starvation_local_necessary_branch','starvation_global_necessary_branch','root_integration_opportunity_denied','strict_integration_call_denied','milestone_balances']}
        not_run=sum(x['arm_id']==arm and x['status']=='not_run' for x in linked)
        cells.append(dict(arm=arm,expected=M,valid=valid,technical_missing=M-valid-not_run,not_run=not_run,unavailable_total=M-valid,successes=success,legal_zero=valid-success,success_bounds=[success/M,(success+M-valid)/M],metrics={key:dict(valid_n=int(np.isfinite(y[:,j,t]).sum()),eight_strata_macro_mean=float(y[:,j,t].mean()) if np.isfinite(y[:,j,t]).all() else None) for t,key in enumerate(metrics)},diagnostics=diag))
    save(dest/'cells.json',dict(M=M,phase=phase,configurations=cells,failures=failures)); save(dest/'prediction-score-identity.json',linked); save(dest/'attempt-costs.json',costs); save(dest/'evidence.json',evidence)
    known=sum(s['actual_tokens'] for e,s in pairs.values()); cap=917504 if phase=='validation' else 9175040; assert known<=cap
    result=statistics(y,M//8) if np.isfinite(y).all() else dict(status='incomplete',expected=len(mat),valid=len(pairs),rule='retain fixed denominator, no zero imputation or complete-case inference')
    result.update(phase=phase,formal_inference=phase=='formal',actual_tokens=known,token_cap=cap)
    if np.isfinite(y).all():
        points=[dict(arm=a,success=float(y[:,j,0].mean()),unfinished=float(y[:,j,1].mean()),tokens=float(y[:,j,2].mean()),seconds=float(y[:,j,3].mean())) for j,a in enumerate(METHODS)]
        result['observed_points']=points
        result['observed_nondominated']=[p['arm'] for p in points if not any(q['success']>=p['success'] and q['unfinished']<=p['unfinished'] and q['tokens']<=p['tokens'] and (q['success']>p['success'] or q['unfinished']<p['unfinished'] or q['tokens']<p['tokens']) for q in points)]
        result['frontier_rule']='Observed token points only, not statistically established dominance; all arms and legal failures retained; hardware seconds separate, no interpolation.'
    save(dest/'statistics.json',result); history_analysis(out,dest,y,samples,phase); print(dest)
