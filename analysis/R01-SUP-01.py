"""Export applicability-aware SUP01 tables from immutable completed artifacts.

No inference, resampling changes, or reward changes. Keep raw analysis tables.
Usage: python export_analysis.py --package-dir PATH
"""
import argparse,collections,csv,hashlib,json,pathlib
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--package-dir',required=True)
    root=pathlib.Path(parser.parse_args().package_dir);out=root/'analysis/exported';out.mkdir(exist_ok=False)
    def read(p):return json.loads((root/p).read_text(encoding='utf-8'))
    def save(n,v):(out/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def table(n,rows):
        with (out/n).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    cells=read('analysis/cell-summary.json');raw_policy=read('analysis/policy-paired.json');raw_oldnew=read('analysis/original-new-paired.json')
    manifests=read('design/manifest.json')['sources']
    arms={(s['unit'],c['budget'],c['perturbation'],c['method_id']) for s in manifests for c in s['configurations']}
    policy=[];excluded=[];policy_table=[];primary=[]
    for r in raw_policy:
        baseline=r['comparison'].split(':')[0].split('A-minus-')[1];metric=r['comparison'].split(':',1)[1]
        applicable=all((r['unit'],r['budget'],r['perturbation'],method) in arms for method in ['A',baseline])
        ci=r.get('ci95')
        flat=dict(unit=r['unit'],budget=r['budget'],perturbation=r['perturbation'],comparison=r['comparison'],applicable=applicable,
            reason='' if applicable else 'comparator_arm_not_in_original_matrix',expected=r['expected'],identifiable=r['identifiable'],unknown=r['missing'],
            mean_difference=r.get('mean_difference'),ci95_lower=ci[0] if ci else None,ci95_upper=ci[1] if ci else None,
            n01=r.get('n01'),n10=r.get('n10'),exact_p=r.get('exact_p'),p_label=r['p_label'],status=r['status'])
        policy_table.append(flat)
        if applicable:
            policy.append(r)
            if metric in ['necessary_branch_unfinished_rate','starvation_local_necessary_branch','starvation_global_necessary_branch','main_score','actual_tokens']:primary.append(flat)
        else:excluded.append(r)
    table('policy-comparison-applicability.csv',policy_table);table('primary-contrasts.csv',primary)
    save('policy-paired-applicable.json',policy);save('policy-paired-not-applicable.json',excluded)
    oldnew=[]
    for r in raw_oldnew:
        metric=r['comparison'].split(':',1)[1]
        applicable=not(r['unit']=='U2' and metric not in ['actual_tokens','context_limit'])
        oldnew.append(dict(unit=r['unit'],method_id=r['configuration']['method_id'],budget=r['configuration']['budget'],perturbation=r['configuration']['perturbation'],metric=metric,
            applicable=applicable,reason='' if applicable else 'synthetic_metric_not_applicable_to_U2',
            expected=r['expected'],identifiable=r['identifiable'],unknown=r['missing'],mean_difference=r.get('mean_difference'),
            ci95=json.dumps(r.get('ci95')),exact_p=r.get('exact_p'),p_label=r['p_label'],status=r['status']))
    table('original-new-applicability.csv',oldnew)
    raw=collections.defaultdict(lambda:dict(n=0,old=0,root=0,strict_true=0,strict_known=0,unproposed_questions=0,direct_unproposed_questions=0))
    directquestions=collections.defaultdict(set);unproposedquestions=collections.defaultdict(set)
    for line in (root/'formal/diagnostics.jsonl').open(encoding='utf-8'):
        r=json.loads(line);u=r['unit_id']
        if u=='U2':continue
        k=(u,r['experiment_config']['method_id'],r['experiment_config']['budget'],r['experiment_config']['perturbation']);x=raw[k];x['n']+=1
        x['old']+=bool(r['original_score'].get('starvation_integration'));x['root']+=r['metrics']['root_integration_opportunity_denied'] is True
        x['strict_true']+=r['metrics']['strict_integration_call_denied'] is True;x['strict_known']+=r['metrics']['strict_integration_call_denied'] is not None
        missed=any(not v for v in (r.get('nonroot_plan_coverage') or {}).values())
        direct=bool(r.get('unproposed_completed_by_root'))
        x['unproposed_questions']+=missed;x['direct_unproposed_questions']+=direct
        if missed:unproposedquestions[u].add(r['sample_id'])
        if direct:directquestions[u].add(r['sample_id'])
    integration=[]
    for k,x in sorted(raw.items()):
        integration.append(dict(unit=k[0],method_id=k[1],budget=k[2],perturbation=k[3],M=x['n'],original_integration_denied=x['old'],
            root_opportunity_denied=x['root'],strict_identifiable=x['strict_known'],strict_unknown=x['n']-x['strict_known'],strict_identified_true=x['strict_true'],
            strict_full_M_lower=x['strict_true']/x['n'],strict_full_M_upper=(x['strict_true']+x['n']-x['strict_known'])/x['n'],
            questions_with_unproposed_branch=x['unproposed_questions'],questions_with_unproposed_branch_completed_by_root=x['direct_unproposed_questions'],
            root_direct_completed_question_rate=x['direct_unproposed_questions']/x['n']))
    table('integration-and-plan-definitions.csv',integration)
    overview=[];quantities=[]
    for c in cells:
        cfg=c['configuration'];u=c['unit'];M=c['formal_M'];key=(u,cfg['method_id'],cfg['budget'],cfg['perturbation'])
        a=c['craft_count_gt1_actions'];margin=c['integration_parent_margin'];unproposed=c['unproposed_branches'];direct=c['root_direct_unproposed_branches']
        overview.append(dict(unit=u,**cfg,M=M,original_valid=c['valid'],original_successes=c['successes'],original_zero_scores=c['legal_zero_scores'],
            states=json.dumps(c['states'],sort_keys=True),branch_completed=c['all_branches_completed_n'],margin_n=margin['valid_n'],margin_mean=margin['mean'],margin_median=margin['median'],
            nonroot_unproposed_branches=unproposed,root_direct_completed_unproposed_branches=direct,root_direct_completed_branch_fraction=direct/unproposed if unproposed else None,
            unproposed_questions=raw[key]['unproposed_questions'] if u!='U2' else None,
            root_direct_completed_unproposed_questions=raw[key]['direct_unproposed_questions'] if u!='U2' else None))
        quantities.append(dict(unit=u,**cfg,M=M,applicable=u!='U2',affected_questions=a['affected_samples'] if u!='U2' else None,
            affected_question_rate=a['affected_samples']/M if u!='U2' else None,count_gt1_actions=a['n'] if u!='U2' else None,
            all_craft_actions=a['all_craft_actions'] if u!='U2' else None,action_fraction=a['rate'] if u!='U2' else None))
    table('cell-overview.csv',overview);table('quantity-by-cell.csv',quantities)
    audit=read('formal/audit-summary.json');partials=read('formal/partial-reconstruction.json')
    unit_result={}
    for u,d in audit['units'].items():
        uc=[c for c in cells if c['unit']==u]
        unit_result[u]=dict(original_successes=sum(c['successes'] for c in uc),original_zero_scores=sum(c['legal_zero_scores'] for c in uc),
            branch_complete=sum(c['all_branches_completed_n'] for c in uc),integration_margin_n=sum(c['integration_parent_margin']['valid_n'] for c in uc),
            strict_unknown=sum(r['unit_id']==u for r in partials),strict_unknown_distinct_questions=len({r['sample_id'] for r in partials if r['unit_id']==u}),
            craft_count_gt1_any_configuration=d['affected_distinct_questions_any_original_configuration'].get('craft_count_gt1'),
            craft_action_counts=d['actual_action_counts'],unproposed_any_configuration_questions=len(unproposedquestions[u]) if u!='U2' else None,
            root_direct_completed_unproposed_any_configuration_questions=len(directquestions[u]) if u!='U2' else None)
    summary=dict(units=unit_result,all_original_prediction_score_valid=10100,formal_statuses=dict(exact=10069,partial=31,unreconstructable=0,unrun=0),
        applicable_policy_rows=len(policy),not_applicable_policy_rows=len(excluded),
        scope_note='All original configurations retained. Raw analyzer attempted comparisons against absent U4 perturbation arms; these rows are preserved raw and explicitly marked not applicable, not counted as missing experiment cells. U2 synthetic metric NA is not a missing evaluation.',
        primary_table_scope='All predeclared applicable policy contrasts, five central outcomes; remaining metrics and uncorrected p values retained in full applicable JSON.',
        export_script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        no_new_inference=True,no_reward_changes=True,partial_is_not_algorithm_failure=True)
    save('summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
