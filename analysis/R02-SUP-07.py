"""Fixed-250 paired inference with explicit missing-outcome sensitivity, never repaired labels."""
import argparse,collections,csv,itertools,json,math,pathlib
import numpy as np
def exact(a,b):
    n=a+b;return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.
def ci(x):return np.quantile(x,[.025,.975]).tolist()
def compute(data,out):
    out.mkdir(parents=True,exist_ok=False)
    rs=[json.loads(s) for s in data.read_text(encoding='utf-8').splitlines() if s.strip()];assert len(rs)==1000
    methods=['S','P','E','A'];ids=sorted({r['sample_id'] for r in rs});assert len(ids)==250
    lookup={(r['sample_id'],r['method']):r for r in rs};assert len(lookup)==1000
    old=np.array([[lookup[s,m]['old_score'] for m in methods] for s in ids],dtype=float)
    new=np.array([[np.nan if lookup[s,m]['new_score'] is None else lookup[s,m]['new_score'] for m in methods] for s in ids])
    missing=list(zip(*np.where(np.isnan(new))));assert len(missing)<=1, 'enumeration designed for actual single missing; extend explicitly if different'
    idx=np.random.Generator(np.random.PCG64(20261130)).integers(0,250,size=(10000,250));bo=old[idx].mean(axis=1)
    results=[]
    for values in itertools.product([0,1],repeat=len(missing)):
        x=new.copy()
        for (i,j),value in zip(missing,values):x[i,j]=value
        bn=x[idx].mean(axis=1);contrasts=[]
        for other in ['P','E','S']:
            a=3;b=methods.index(other);n01=int(np.sum((x[:,a]==0)&(x[:,b]==1)));n10=int(np.sum((x[:,a]==1)&(x[:,b]==0)))
            contrasts.append(dict(contrast='A-'+other,expected_n=250,observed_pair_n=int(np.sum(~np.isnan(new[:,a])&~np.isnan(new[:,b]))),difference=float(np.mean(x[:,a]-x[:,b])),ci=ci(bn[:,a]-bn[:,b]),old_difference=float(np.mean(old[:,a]-old[:,b])),old_ci=ci(bo[:,a]-bo[:,b]),difference_in_differences=float(np.mean((x[:,a]-x[:,b])-(old[:,a]-old[:,b]))),difference_in_differences_ci=ci((bn[:,a]-bn[:,b])-(bo[:,a]-bo[:,b])),n01=n01,n10=n10,p=exact(n01,n10)))
        running=0.
        for k,r in enumerate(sorted(contrasts,key=lambda r:r['p'])):running=max(running,min(1.,(3-k)*r['p']));r['holm_p']=running
        results.append(dict(missing_binary_assumption=list(values),not_actual_scores=True,method_rate={m:float(x[:,j].mean()) for j,m in enumerate(methods)},method_ci={m:ci(bn[:,j]) for j,m in enumerate(methods)},contrasts=contrasts))
    cost=np.array([[lookup[s,m]['historical_agent_tokens'] for m in methods] for s in ids]);bcost=cost[idx].mean(axis=1)
    coststats={m:dict(mean=float(cost[:,j].mean()),ci=ci(bcost[:,j]),minus_S=float((cost[:,j]-cost[:,0]).mean()),minus_S_ci=ci(bcost[:,j]-bcost[:,0])) for j,m in enumerate(methods)}
    report=dict(seed=20261130,bootstrap_replicates=10000,unit='question; all4 methods and both judges share identical resample indices',expected_questions=250,complete_paired_primary=not missing,missing=[dict(sample_id=ids[i],method=methods[j]) for i,j in missing],interpretation='Original unknown stays unknown in all real tables. Scenarios enumerate both logical bounds on its unobserved binary outcome, not extra model judgments or substituted main scores. A-P/E observed pair n250; full 3-test family and A-S are incomplete; scenario p/Holm values are sensitivity only.',scenarios=results,historical_cost=coststats)
    (out/'paired-sensitivity.json').write_text(json.dumps(report,indent=2)+'\n')
    summaries=[]
    for i,other in enumerate(['P','E','S']):
        cs=[r['contrasts'][i] for r in results]
        summaries.append(dict(contrast='A-'+other,expected_n=250,observed_pair_n=cs[0]['observed_pair_n'],new_diff_lower=min(c['difference'] for c in cs),new_diff_upper=max(c['difference'] for c in cs),old_diff=cs[0]['old_difference'],did_lower=min(c['difference_in_differences'] for c in cs),did_upper=max(c['difference_in_differences'] for c in cs),ci_envelope_low=min(c['ci'][0] for c in cs),ci_envelope_high=max(c['ci'][1] for c in cs),did_ci_envelope_low=min(c['difference_in_differences_ci'][0] for c in cs),did_ci_envelope_high=max(c['difference_in_differences_ci'][1] for c in cs),p_lower=min(c['p'] for c in cs),p_upper=max(c['p'] for c in cs),holm_lower=min(c['holm_p'] for c in cs),holm_upper=max(c['holm_p'] for c in cs),full_family_complete=not missing))
    with open(out/'contrast-bounds.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();compute(a.data,a.out)
