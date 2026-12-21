"""Portable exact reproduction of frozen SUP04 statistics. Requires numpy1.26.4; no models/GPU/network."""
import argparse,json,math,pathlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args()
dest=pathlib.Path(a.out);dest.mkdir(parents=True,exist_ok=False);out=pathlib.Path(a.data).parent;attempt='attempt-0001'
MODELS=['8B','14B'];BUDGETS=[16384,32768];METHODS=['S','P','E','A']
def ids(split):return [f'U1-test-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,21)]
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def mcnemar(x):
    b=int(sum(x==1));c=int(sum(x==-1));n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.
records=[json.loads(line) for line in pathlib.Path(a.data).read_text(encoding='utf-8').splitlines() if line.strip()]
mat=[r['cell'] for r in records];pairs={r['cell']['cell_id']:(r['episode'],r['score'],r['actual_prediction_identity'],r['historical_reference']) for r in records}
assert len(records)==len(pairs)==2560
failures=[];evidence={}
columns=[(m,b,a) for m in MODELS for b in BUDGETS for a in METHODS]
samples=ids('test'); metrics=['main_score','necessary_branch_unfinished_rate','actual_tokens','duration_seconds']
y=np.full((160,16,4),np.nan); linked=[]; table=[]
for c in mat:
    k=c['cell_id']; i=samples.index(c['sample_id']); j=columns.index((c['model'],c['budget'],c['method_id']))
    if k not in pairs:
        linked.append(dict(**c,status='technical_missing_or_not_run')); continue
    e,s,pred,hist=pairs[k]
    for t,metric in enumerate(metrics): y[i,j,t]=e[metric] if metric=='duration_seconds' else s[metric]
    linked.append(dict(**c,status='valid',actual_prediction_identity=pred,historical_reference=hist,episode_id=e['episode_id'],score_record_id=s['record_id'],original_validation=e.get('validation',False),metrics={metric:float(y[i,j,t]) for t,metric in enumerate(metrics)},role_tokens_io=s.get('role_tokens_io'),diagnostics=s))
for j,(m,b,a) in enumerate(columns):
    valid=int(np.isfinite(y[:,j,0]).sum()); successes=int(np.nansum(y[:,j,0]))
    table.append(dict(model=m,budget=b,arm=a,expected=160,valid=valid,technical_missing=160-valid,successes=successes,legal_zero=valid-successes,success_bounds=[successes/160,(successes+160-valid)/160],metrics={metric:dict(valid_n=int(np.isfinite(y[:,j,t]).sum()),eight_strata_macro_mean=float(np.mean(y[:,j,t])) if np.isfinite(y[:,j,t]).all() else None) for t,metric in enumerate(metrics)}))
attempt_costs=[] # Original job/load/attempt costs are supplied separately in indexes/run-list.csv.
save(dest/'attempt-costs.json',attempt_costs)
save(dest/'prediction-score-identity.json',linked); save(dest/'cells.json',dict(configurations=table,failures=failures,M=160)); save(dest/'evidence.json',evidence)
if np.isnan(y).any():
    save(dest/'statistics.json',dict(status='incomplete',reason='fixed M160 retained; no complete-case inference or zero imputation',valid=len(pairs),expected=2560)); raise SystemExit('incomplete matrix')

rng=np.random.Generator(np.random.PCG64(20261130)); boot=np.concatenate([rng.integers(g,g+20,size=(10000,20)) for g in range(0,160,20)],axis=1)
def col(m,b,a,t): return y[:,columns.index((m,b,a)),t]
def contrast(name,v,binary=False,test=True):
    mean=float(v.mean()); ci=np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist(); r=dict(contrast=name,difference=mean,ci95=ci,n=160,nonzero_pairs=int(np.count_nonzero(v)),floor_or_constant=bool(np.all(v==v[0])))
    if test:
        if binary: p=mcnemar(v); r.update(discordant_positive=int(sum(v==1)),discordant_negative=int(sum(v==-1)))
        else:
            random=np.random.Generator(np.random.PCG64(20261130)); extreme=0
            for _ in range(100):
                signs=random.choice([-1,1],size=(1000,160)); extreme+=int(np.sum(np.abs((signs*v).mean(axis=1))>=abs(mean)-1e-12))
            p=(extreme+1)/100001
        r.update(p_raw=p,test='exact two-sided McNemar' if binary else '100000 paired label exchanges; plus-one p')
    return r
def holm(rs):
    order=sorted(range(len(rs)),key=lambda i:rs[i]['p_raw']); last=0
    for rank,i in enumerate(order): last=max(last,min(1,(len(rs)-rank)*rs[i]['p_raw'])); rs[i]['p_holm']=last
primary=[]; secondary=[]; exploratory=[]
for m in MODELS:
    for b in BUDGETS:
        for arm in ['P','E','S']:
            for t in [0,1]:
                r=contrast(f'{m} {b} A-{arm} {metrics[t]}',col(m,b,'A',t)-col(m,b,arm,t),t==0)
                (secondary if arm=='S' else primary).append(r)
holm(primary); holm(secondary)
for b in BUDGETS:
    for arm in ['P','E']:
        for t in [0,1]: exploratory.append(contrast(f'{b} (A-{arm})14B-(A-{arm})8B {metrics[t]}',(col('14B',b,'A',t)-col('14B',b,arm,t))-(col('8B',b,'A',t)-col('8B',b,arm,t)),test=False))
    for arm in METHODS:
        for t in range(4): exploratory.append(contrast(f'{b} {arm} 14B-8B {metrics[t]}',col('14B',b,arm,t)-col('8B',b,arm,t),test=False))
# Historical rolling dev roles remain visible; remove j1 across ALL columns for matched sensitivity.
keep=np.array([not s.endswith('-0001') for s in samples])
sensitivity=dict(n=int(keep.sum()),description='same 152 questions across all16 columns; excludes historical j1; not main M160',means=y[keep].mean(axis=0).tolist())
points=[dict(model=m,budget=b,arm=a,success=float(y[:,j,0].mean()),unfinished=float(y[:,j,1].mean()),tokens=float(y[:,j,2].mean()),wall_seconds=float(y[:,j,3].mean())) for j,(m,b,a) in enumerate(columns)]
frontier=[]
for p in points:
    if not any(q['model']==p['model'] and q['tokens']<=p['tokens'] and q['success']>=p['success'] and q['unfinished']<=p['unfinished'] and (q['tokens']<p['tokens'] or q['success']>p['success'] or q['unfinished']<p['unfinished']) for q in points): frontier.append(p)
strata=[]
for g in range(8): strata.append(dict(sample_ids=samples[g*20:(g+1)*20],means=y[g*20:(g+1)*20].mean(axis=0).tolist()))
# Preserve missing hardware measurements in historical records instead of fabricating GPU costs.
cost_fields=['input_tokens','output_tokens','management','execution','mixed','unknown','gpu_card_seconds','gpu_peak_bytes']
costs=np.full((160,16,len(cost_fields)),np.nan)
for c in mat:
    e,s,_,_=pairs[c['cell_id']]; i=samples.index(c['sample_id']); j=columns.index((c['model'],c['budget'],c['method_id']))
    io=s.get('role_tokens_io',{})
    for t,key in enumerate(cost_fields):
        if key in ['input_tokens','output_tokens']:
            component=key.split('_')[0]
            values=[io.get(role,{}).get(component) for role in ['management','execution','mixed','unknown']]
            value=sum(values) if all(v is not None for v in values) else None
        elif key in ['management','execution','mixed','unknown']: value=s.get('role_tokens',{}).get(key)
        elif key=='gpu_peak_bytes':
            value=e.get(key); value=max(value) if isinstance(value,list) and value else value
        else: value=e.get(key)
        if value is not None: costs[i,j,t]=value
cost_table=[]; cost_model_differences=[]
for j,(m,b,a) in enumerate(columns):
    cost_table.append(dict(model=m,budget=b,arm=a,metrics={key:dict(valid_n=int(np.isfinite(costs[:,j,t]).sum()),mean=float(costs[:,j,t].mean()) if np.isfinite(costs[:,j,t]).all() else None) for t,key in enumerate(cost_fields)}))
for b in BUDGETS:
    for a in METHODS:
        for t,key in enumerate(cost_fields):
            v=costs[:,columns.index(('14B',b,a)),t]-costs[:,columns.index(('8B',b,a)),t]
            cost_model_differences.append(contrast(f'{b} {a} 14B-8B {key}',v,test=False) if np.isfinite(v).all() else dict(budget=b,arm=a,metric=key,status='measurement_missing',paired_n=int(np.isfinite(v).sum()),expected=160))
save(dest/'cost-comparisons.json',dict(configurations=cost_table,model_differences=cost_model_differences,rule='historical GPU metrics may be unknown; failed attempts and load overhead in attempt-costs; no zero imputation'))
groups=[]
for factor in ['D','H']:
    for level in ([2,4] if factor=='D' else [1,4]):
        keep_group=np.array([f'-{factor}{level}-' in sid for sid in samples]); contrasts=[]
        for m in MODELS:
            for b in BUDGETS:
                for arm in ['P','E','S']:
                    for t in [0,1]:
                        v=(col(m,b,'A',t)-col(m,b,arm,t))[keep_group]
                        contrasts.append(dict(model=m,budget=b,contrast='A-'+arm,metric=metrics[t],difference=float(v.mean()),n=len(v)))
        groups.append(dict(factor=factor,level=level,status='prespecified_exploratory_description',contrasts=contrasts))
save(dest/'depth-height-policy.json',groups)
save(dest/'statistics.json',dict(status='complete',seed=20261130,bootstrap=10000,randomization=100000,primary_holm16=primary,A_minus_S_holm8=secondary,exploratory=exploratory,columns=columns,metrics=metrics,sensitivity=sensitivity,strata=strata,observed_points=points,observed_nondominated=frontier,limitations='Exploratory S2.0. [0,0] bootstrap is not proof of zero population effect; no interpolation. Token fairness is not hardware cost fairness; GPU load/hold and failed-attempt costs reported separately.'))
