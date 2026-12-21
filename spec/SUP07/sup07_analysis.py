"""Paired question bootstrap, migration, fixed-denominator bounds and Holm(3)."""
import argparse, collections, csv, json, math, pathlib
import numpy as np
METHODS=['S','P','E','A']
def rows(p):
    with open(p,encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]
def save(p,value): p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csvout(p,rs):
    rs=list(rs)
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)

def exact(n01,n10):
    n=n01+n10
    return min(1.,2*sum(math.comb(n,k) for k in range(min(n01,n10)+1))/2**n) if n else 1.
def ci(x): return [float(v) for v in np.quantile(x,[.025,.975])]
def analyze(frozen,results,out):
    out.mkdir(parents=True,exist_ok=False)
    mapping=[m for m in rows(frozen/'private-mapping.jsonl') if m['phase']=='formal']
    assert len(mapping)==1000
    scores=rows(results/'scores.jsonl') if (results/'scores.jsonl').exists() else []
    bykey={s['anonymous_key']:s for s in scores}; assert len(bykey)==len(scores)
    assert set(bykey)<=set(m['anonymous_key'] for m in mapping)
    calls=rows(results/'calls.jsonl') if (results/'calls.jsonl').exists() else []
    callmap=collections.defaultdict(list)
    for c in calls: callmap[c['episode_id']].append(c)
    joined=[]
    for m in mapping:
        s=bykey.get(m['anonymous_key'],{}); old=m['old_score']; e=m['old_episode']
        valid=s.get('score_validity')=='valid'; oldvalid=old.get('score_validity')=='valid'
        cs=callmap[m['anonymous_key']]
        joined.append(dict(sample_id=m['sample_id'],stratum=m['stratum'],method=m['method'],episode_id=m['episode_id'],anonymous_key=m['anonymous_key'],old_label=old.get('judge_label','unknown'),old_score=old.get('main_score') if oldvalid else None,new_label=s.get('judge_label','unknown'),new_score=s.get('main_score') if valid else None,status=s.get('score_validity','not_run'),old_loose=old.get('loose'),old_strict=old.get('strict'),answer_chars=m['candidate_chars'],agent_tokens=e['actual_tokens'],agent_seconds=e['duration_seconds'],judge_input_tokens=sum(c.get('input_tokens') or 0 for c in cs),judge_output_tokens=sum(c.get('output_tokens') or 0 for c in cs),judge_unknown_usage_calls=sum(c.get('output_tokens') is None for c in cs),judge_seconds=sum(c.get('duration_seconds',0) for c in cs)))
    csvout(out/'paired-labels.csv',joined)
    methods=[]; migrations=[]
    for method in METHODS:
        rs=[r for r in joined if r['method']==method]; assert len(rs)==250
        for scale,oldkey,newkey,labels in [('AF','old_label','new_label',list('ABCDEF')+['unknown']),('binary','old_score','new_score',[0,1,None])]:
            cnt=collections.Counter((r[oldkey],r[newkey]) for r in rs)
            for a in labels:
                for b in labels: migrations.append(dict(method=method,scale=scale,old=str(a),new=str(b),count=cnt[a,b]))
        paired=[r for r in rs if r['old_score'] is not None and r['new_score'] is not None]
        pos=[r for r in paired if r['old_score']==1]; neg=[r for r in paired if r['old_score']==0]
        valid=[r for r in rs if r['new_score'] is not None]; success=sum(r['new_score'] for r in valid)
        knownold=[r for r in rs if r['old_score'] is not None]; oldsuccess=sum(r['old_score'] for r in knownold)
        methods.append(dict(method=method,expected=250,valid=len(valid),technical_missing=sum(r['status']=='technical_missing' for r in rs),not_run=sum(r['status']=='not_run' for r in rs),new_success=success,new_rate_lower=success/250,new_rate_upper=(success+250-len(valid))/250,old_rate_lower=oldsuccess/250,old_rate_upper=(oldsuccess+250-len(knownold))/250,paired_valid=len(paired),positive_agreement=sum(r['new_score']==1 for r in pos)/len(pos) if pos else None,positive_denominator=len(pos),negative_agreement=sum(r['new_score']==0 for r in neg)/len(neg) if neg else None,negative_denominator=len(neg),answer_chars_quantiles=np.quantile([r['answer_chars'] for r in rs],[0,.25,.5,.75,1]).tolist(),mean_agent_tokens=np.mean([r['agent_tokens'] for r in rs]).item(),mean_agent_seconds=np.mean([r['agent_seconds'] for r in rs]).item(),judge_input_tokens=sum(r['judge_input_tokens'] for r in rs),judge_output_tokens=sum(r['judge_output_tokens'] for r in rs),judge_unknown_usage_calls=sum(r['judge_unknown_usage_calls'] for r in rs),judge_seconds=sum(r['judge_seconds'] for r in rs)))
    for summary in methods:
        rs=[r for r in joined if r['method']==summary['method'] and r['old_score'] is not None and r['new_score'] is not None]
        a=sum(r['old_score']==r['new_score']==1 for r in rs); d=sum(r['old_score']==r['new_score']==0 for r in rs)
        discord=sum(r['old_score']!=r['new_score'] for r in rs)
        summary['symmetric_positive_agreement']=2*a/(2*a+discord) if 2*a+discord else None
        summary['symmetric_negative_agreement']=2*d/(2*d+discord) if 2*d+discord else None
        summary['length_by_new_label']={label:dict(n=len(v),char_quantiles=np.quantile(v,[0,.25,.5,.75,1]).tolist() if v else None) for label in list('ABCDEF')+['unknown'] for v in [[r['answer_chars'] for r in joined if r['method']==summary['method'] and r['new_label']==label]]}
    csvout(out/'migrations.csv',migrations); save(out/'method-summary.json',methods)
    ids=sorted({r['sample_id'] for r in joined}); lookup={(r['sample_id'],r['method']):r for r in joined}
    complete=all(r['old_score'] is not None and r['new_score'] is not None for r in joined)
    stats=dict(complete_paired_primary=complete,expected_questions=250,seed=20261130,bootstrap_replicates=10000,unit='question, four methods and both judges kept together',contrasts=[],incomplete_reason=None if complete else 'Full fixed-denominator paired inference unavailable; do not delete unknown questions')
    if complete:
        old=np.array([[lookup[s,m]['old_score'] for m in METHODS] for s in ids]); new=np.array([[lookup[s,m]['new_score'] for m in METHODS] for s in ids])
        idx=np.random.Generator(np.random.PCG64(20261130)).integers(0,250,size=(10000,250))
        bo=old[idx].mean(axis=1); bn=new[idx].mean(axis=1)
        stats['method_CIs']={m:dict(old=ci(bo[:,i]),new=ci(bn[:,i])) for i,m in enumerate(METHODS)}
        for other in ['P','E','S']:
            a=METHODS.index('A'); b=METHODS.index(other)
            n01=int(np.sum((new[:,a]==0)&(new[:,b]==1))); n10=int(np.sum((new[:,a]==1)&(new[:,b]==0)))
            stats['contrasts'].append(dict(contrast='A-'+other,n=250,n01=n01,n10=n10,new_difference=float((new[:,a]-new[:,b]).mean()),new_ci=ci(bn[:,a]-bn[:,b]),old_difference=float((old[:,a]-old[:,b]).mean()),old_ci=ci(bo[:,a]-bo[:,b]),difference_in_differences=float(((new[:,a]-new[:,b])-(old[:,a]-old[:,b])).mean()),difference_in_differences_ci=ci((bn[:,a]-bn[:,b])-(bo[:,a]-bo[:,b])),p=exact(n01,n10)))
        running=0.
        for k,r in enumerate(sorted(stats['contrasts'],key=lambda r:r['p'])):
            running=max(running,min(1.,(3-k)*r['p'])); r['holm_p']=running
        stats['holm_family']='three new-judge A-P/E/S exact two-sided McNemar tests'
    save(out/'statistics.json',stats)
    # Observed points only; no interpolation or unsupported claim of reliable dominance.
    for r in methods:
        r['observed_frontier']=not any(q['mean_agent_tokens']<=r['mean_agent_tokens'] and q['new_rate_lower']>=r['new_rate_lower'] and (q['mean_agent_tokens']<r['mean_agent_tokens'] or q['new_rate_lower']>r['new_rate_lower']) for q in methods) if complete else None
    save(out/'observed-frontier.json',methods)
    xmax=max(r['mean_agent_tokens'] for r in methods)*1.15
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="440"><rect width="800" height="440" fill="white"/><text x="30" y="22">Observed 14B rates vs historical agent cost (unknowns use lower bounds)</text><path d="M60 50 V370 H750" fill="none" stroke="black"/><text x="230" y="420">Historical mean agent tokens; judge costs in separate table</text><text x="5" y="45">rate 1</text><text x="5" y="375">0</text>']
    for r in methods:
        x=60+650*r['mean_agent_tokens']/xmax; y=370-300*r['new_rate_lower']
        yo=370-300*r['old_rate_lower']
        parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="navy"/><text x="{x+7}" y="{y-7}">{r["method"]} 14B</text><circle cx="{x}" cy="{yo}" r="5" fill="none" stroke="gray"/><text x="{x+7}" y="{yo+13}">{r["method"]} 8B</text>')
    (out/'observed-frontier.svg').write_text(''.join(parts)+'</svg>',encoding='utf-8')
    csvout(out/'judge-costs.csv',[{k:r[k] for k in ['method','judge_input_tokens','judge_output_tokens','judge_unknown_usage_calls','judge_seconds']} for r in methods])
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--frozen',required=True,type=pathlib.Path); p.add_argument('--results',required=True,type=pathlib.Path); p.add_argument('--out',required=True,type=pathlib.Path); a=p.parse_args(); analyze(a.frozen,a.results,a.out)
