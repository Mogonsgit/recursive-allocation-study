"""Portable SUP05 paired statistics from actual saved predictions/scores; NumPy1.26.4."""
import argparse,itertools,json,math,pathlib
import numpy as np
def mcnemar(x):
    b=int(sum(x==1)); c=int(sum(x==-1)); n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.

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

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=pathlib.Path,required=True); p.add_argument('--out',type=pathlib.Path,required=True); p.add_argument('--reference',type=pathlib.Path); a=p.parse_args()
    data=[json.loads(x) for x in a.data.read_text(encoding='utf-8').splitlines() if x.strip()]
    samples=[f'U3-test-D{d}-W{w}-H{h}-{j:04d}' for d in [2,4] for w in [2,3] for h in [1,4] for j in range(1,11)]
    arms=[f'W{w}R{r}V{v}' for w in [0,1] for r in [0,1] for v in [0,1]]
    y=np.full((80,8,4),np.nan); identities=set()
    for r in data:
        c=r['configuration']; e=r['episode']; s=r['score']; key=(c['sample_id'],c['arm_id']); assert key not in identities; identities.add(key)
        assert e['validity']=='valid' and s['score_validity']=='valid'; i=samples.index(c['sample_id']); j=arms.index(c['arm_id'])
        y[i,j,:]=[s['main_score'],s['necessary_branch_unfinished_rate'],s['actual_tokens'],e['duration_seconds']]
    assert len(identities)==640 and np.isfinite(y).all()
    result=statistics(y,10); result.update(phase='formal',formal_inference=True,actual_tokens=int(y[:,:,2].sum()),token_cap=20971520)
    if a.reference: assert result==json.loads(a.reference.read_text()), 'statistics differ from runtime reference'
    assert not a.out.exists(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='reproduced_from_actual640',reference_exact=a.reference is not None,numpy=np.__version__,output=str(a.out))))
if __name__=='__main__': main()
