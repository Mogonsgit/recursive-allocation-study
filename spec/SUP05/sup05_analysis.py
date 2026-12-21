"""Fixed paired S2.0 SUP05 inference. No inference on incomplete fixed matrix."""
import itertools, json, time
import numpy as np
from sup02 import rows, save, file_hash, mcnemar

def statistics(y,per_stratum):
    # Axis: question (stratum-major), W/R/V lexicographic, metric.
    n=len(y); rng=np.random.Generator(np.random.PCG64(20261130))
    boot=np.concatenate([rng.integers(g,g+per_stratum,size=(10000,per_stratum)) for g in range(0,n,per_stratum)],axis=1)
    def contrast(name,v,test=False,binary=False):
        mean=float(v.mean()); r=dict(contrast=name,difference=mean,ci95=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist(),n=n,nonzero_pairs=int(np.count_nonzero(v)),floor_or_constant=bool(np.all(v==v[0])))
        if test:
            if binary:
                p=mcnemar(v); r.update(discordant_positive=int(sum(v==1)),discordant_negative=int(sum(v==-1)))
            else:
                random=np.random.Generator(np.random.PCG64(20261130)); extreme=0
                for _ in range(100):
                    signs=random.choice([-1,1],size=(1000,n)); extreme+=int(np.sum(np.abs((signs*v).mean(axis=1))>=abs(mean)-1e-12))
                p=(extreme+1)/100001
            r.update(p_raw=p,test='exact two-sided McNemar' if binary else '100000 paired label exchanges; plus-one p')
        return r
    conditional=[]; factorial=[]; cost=[]
    for other in [3,5,6]:
        for t,metric in enumerate(['main_score','necessary_branch_unfinished_rate']):
            conditional.append(contrast(f'111-{other:03b} {metric}',y[:,7,t]-y[:,other,t],True,t==0))
        cost.append(contrast(f'111-{other:03b} actual_tokens',y[:,7,2]-y[:,other,2]))
    last=0
    for rank,i in enumerate(sorted(range(6),key=lambda i:conditional[i]['p_raw'])):
        last=max(last,min(1,(6-rank)*conditional[i]['p_raw'])); conditional[i]['p_holm']=last
    factors=['W','R','V']; levels=list(itertools.product([0,1],repeat=3))
    for order in [1,2,3]:
        for subset in itertools.combinations(range(3),order):
            # Signed difference operator for included factors; equally average other factors.
            weights=np.array([np.prod([1 if bits[k] else -1 for k in subset])/2**(3-order) for bits in levels])
            for t,metric in enumerate(['main_score','necessary_branch_unfinished_rate']):
                r=contrast(''.join(factors[k] for k in subset)+' '+metric,y[:,:,t]@weights)
                r.update(weights=weights.tolist(),exploratory=True); factorial.append(r)
    assert len(conditional)==6 and len(factorial)==14
    return dict(status='complete',seed=20261130,bootstrap=10000,randomization=100000,conditional_holm6=conditional,factorial14_marginal_CI_no_p=factorial,cost_contrasts=cost,rule='eight strata equal weight; resample questions with all8 arms together',limitations='Exploratory. Zero empirical CI is not proof of population zero; no significance selection for factorial effects; null is not equivalence, correlations do not identify mediation.')

def analyze(out,attempt,phase):
    from sup05 import ids,METHODS,verify
    f=verify(out); dest=out/attempt/'analysis'/('analysis-'+phase+'-'+str(time.time_ns())); dest.mkdir(parents=True)
    mat=json.loads((out/('validation-matrix.json' if phase=='validation' else 'matrix.json')).read_text()); samples=ids('dev' if phase=='validation' else 'test'); M=len(samples)
    pairs={}; evidence={}; failures=[]; costs=[]
    for d in (out/attempt/phase).glob('*'):
        if not d.is_dir(): continue
        mf=json.loads((d/'manifest.json').read_text()); assert mf['version']==f['version']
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
    metrics=['main_score','necessary_branch_unfinished_rate','actual_tokens','duration_seconds']; y=np.full((M,8,4),np.nan); linked=[]
    for c in mat:
        pair=pairs.get(c['cell_id'])
        if not pair: linked.append(dict(**c,status='technical_missing_or_not_run')); continue
        e,s=pair; i=samples.index(c['sample_id']); j=METHODS.index(c['arm_id'])
        assert e['sample_sha256']==f['samples'][c['sample_id']]['content_sha256']
        assert e['actual_tokens']==s['actual_tokens']<=32768
        for t,key in enumerate(metrics): y[i,j,t]=e[key] if key=='duration_seconds' else s[key]
        linked.append(dict(**c,status='valid',actual_prediction_identity=e['actual_prediction_identity'],episode_id=e['episode_id'],score_record_id=s['record_id'],diagnostics=s,episode=e))
    cells=[]
    for j,arm in enumerate(METHODS):
        valid=int(np.isfinite(y[:,j,0]).sum()); success=int(np.nansum(y[:,j,0]))
        ds=[s for e,s in pairs.values() if e['arm_id']==arm]
        diag={k:dict(valid_n=sum(s.get(k) is not None for s in ds),values=[s.get(k) for s in ds]) for k in ['starvation_local_necessary_branch','starvation_global_necessary_branch','root_integration_opportunity_denied','strict_integration_call_denied','milestone_balances']}
        cells.append(dict(arm=arm,expected=M,valid=valid,technical_missing=M-valid,successes=success,legal_zero=valid-success,success_bounds=[success/M,(success+M-valid)/M],metrics={key:dict(valid_n=int(np.isfinite(y[:,j,t]).sum()),eight_strata_macro_mean=float(y[:,j,t].mean()) if np.isfinite(y[:,j,t]).all() else None) for t,key in enumerate(metrics)},diagnostics=diag))
    save(dest/'cells.json',dict(M=M,phase=phase,configurations=cells,failures=failures)); save(dest/'prediction-score-identity.json',linked); save(dest/'attempt-costs.json',costs); save(dest/'evidence.json',evidence)
    known=sum(s['actual_tokens'] for e,s in pairs.values()); cap=2097152 if phase=='validation' else 20971520; assert known<=cap
    result=statistics(y,M//8) if np.isfinite(y).all() else dict(status='incomplete',expected=len(mat),valid=len(pairs),rule='retain fixed denominator, no zero imputation or complete-case inference')
    result.update(phase=phase,formal_inference=phase=='formal',actual_tokens=known,token_cap=cap)
    save(dest/'statistics.json',result); print(dest)
