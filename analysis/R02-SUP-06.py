"""Reproduce SUP06 primary Holm14 and cost contrasts from delivered records; NumPy only."""
import argparse,json,pathlib,math
import numpy as np
ARMS=['S-F','P-F','E-F','A-F','P-G','E-G','A-G']
METRICS=['main_score','necessary_branch_unfinished_rate']
def mcnemar(v):
    b=int(sum(v==1));c=int(sum(v==-1));n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.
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
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--reference');a=p.parse_args()
    records=[json.loads(x) for x in pathlib.Path(a.data).read_text(encoding='utf-8').splitlines() if x.strip()]
    samples=sorted(set(x['sample_id'] for x in records));assert len(samples)==80 and len(records)==560
    y=np.full((80,7,4),np.nan)
    for r in records:
        i=samples.index(r['sample_id']);j=ARMS.index(r['arm_id']);assert np.isnan(y[i,j,0])
        y[i,j]=[r[k] for k in ['main_score','necessary_branch_unfinished_rate','actual_tokens','duration_seconds']]
    assert np.isfinite(y).all();result=statistics(y,10)
    if a.reference:
        old=json.loads(pathlib.Path(a.reference).read_text())
        for key in ['primary_holm14','cost_contrasts']:assert result[key]==old[key],key+' mismatch'
        result['reference_comparison']='primary14 and cost7 exactly equal executed reference'
    pathlib.Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print('primary14/cost7 reproduced from all560 paired records')
if __name__=='__main__':main()
