"""Predeclared paired analysis; missing runs remain incomplete, never silently dropped."""
import math
import numpy as np

def cost_role(call,parents_with_children=()):
    """Classify visible response actions; requested mixed role alone is not evidence of mixed cost."""
    from .common import parse_json
    if call.get('role') in ['judge','management']:return call['role']
    try:obj=parse_json(call.get('response') or '')
    except ValueError:return 'mixed'
    organizational=bool(obj.get('children')) or 'weights' in obj or 'note' in obj
    execution=bool(obj.get('actions')) or obj.get('tool') in ['search_articles','read_article']
    if organizational and execution:return 'mixed'
    if organizational:return 'management'
    if execution:return 'execution'
    if 'final' in obj:return 'management' if call.get('node_id') in parents_with_children else 'execution'
    return 'mixed'

def exact_mcnemar(a,b):
    ab=sum(x==1 and y==0 for x,y in zip(a,b))
    ba=sum(x==0 and y==1 for x,y in zip(a,b))
    n=ab+ba
    return min(1.,2*sum(math.comb(n,k) for k in range(min(ab,ba)+1))/2**n) if n else 1.

def holm(values):
    out=[None]*len(values);maximum=0.
    order=sorted(range(len(values)),key=lambda i:values[i])
    for k,i in enumerate(order):
        maximum=max(maximum,min(1.,(len(values)-k)*values[i]))
        out[i]=maximum
    return out

def paired(manifest,episodes,scores):
    uid=manifest['unit_id']
    keys=lambda c:(c['method_id'],c['budget'],c['perturbation'])
    by={keys(c):{} for c in manifest['configurations']}
    strata={}
    for row in episodes:
        score=scores.get(row['episode_id'],{})
        if row['validity']=='valid' and score.get('score_validity')=='valid':
            by[keys(row['experiment_config'])][row['sample_id']]=score['main_score']
            strata[row['sample_id']]=str(row['stratum'])
    pairs=[]
    if uid in ['U1','U2']:
        for b in [8192,16384,32768]:
            for other in ['P','E']:pairs.append((('A',b,'none'),(other,b,'none')))
    elif uid=='U3':
        for other in ['A-no-return','A-no-reserve','A-uniform']:pairs.append((('A',16384,'none'),(other,16384,'none')))
    else:
        pairs=[(('A',16384,'none'),(m,16384,'none')) for m in ['P','E']]
        pairs += [((m,16384,'reverse_exchangeable_siblings'),(m,16384,'none')) for m in ['P','E','A']]
        pairs += [(('A',16384,'weight_noise_odd_0.5_even_2'),('A',16384,'none'))]
    results=[]
    rng=np.random.Generator(np.random.PCG64(20261130))
    expected=manifest['samples_per_configuration']
    for left,right in pairs:
        rng=np.random.Generator(np.random.PCG64(20261130))
        if left not in by or right not in by:continue
        ids=sorted(set(by[left])&set(by[right]))
        if len(ids)!=expected:
            results.append({'left':left,'right':right,'status':'incomplete','paired_count':len(ids),'expected_count':expected});continue
        a=[by[left][s] for s in ids];b=[by[right][s] for s in ids]
        delta=np.array(a,dtype=float)-b
        groups=[[i for i,s in enumerate(ids) if strata[s]==layer] for layer in sorted(set(strata[s] for s in ids))] if uid!='U2' else [list(range(len(ids)))]
        draws=np.zeros(10000)
        for group in groups:
            indexes=rng.choice(group,(10000,len(group)),replace=True)
            draws+=delta[indexes].mean(axis=1)/len(groups)
        results.append({'left':left,'right':right,'status':'complete_for_selected_phase','paired_count':len(ids),'difference':float(delta.mean()),'bootstrap_95ci':[float(x) for x in np.quantile(draws,[.025,.975])],'mcnemar_exact_p':exact_mcnemar(a,b),'bootstrap_repetitions':10000,'seed':20261130})
    valid=[r for r in results if 'mcnemar_exact_p' in r]
    if len(valid)==len(pairs):
        for row,p in zip(valid,holm([r['mcnemar_exact_p'] for r in valid])):row['holm_p']=p
    elif valid:
        for row in valid:row['holm_p']=None;row['holm_status']='required comparison family incomplete'
    return results
