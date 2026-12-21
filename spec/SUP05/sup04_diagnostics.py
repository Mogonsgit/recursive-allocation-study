from sup02 import *
def diagnostics(runner,env,rec,episode,config):
    """SUP-01 definitions, now exact cross-stream order and explicit replay evidence."""
    seq=lambda kind: [x for x in rows(rec.path/(kind+'.jsonl')) if x['episode_id']==episode]
    calls=seq('calls'); events=seq('budget_events'); tools_=seq('tool_events'); nodes=seq('node_results')
    for c in calls:
        text=c['messages'][0]['content']
        if not text.startswith(tools(config['interface_condition'])): raise RuntimeError('actual input prompt drift')
        if config['interface_condition']=='I0' and EXAMPLE in text: raise RuntimeError('I1 leakage')
        if c['output_tokens']>c['output_limit'] or c['input_template_sha256']!=digest(c['messages']): raise RuntimeError('call usage/template mismatch')
    charges={e['request_id']:e for e in events if e['event']=='charge'}
    if len(charges)!=len(calls): raise RuntimeError('request/charge cardinality mismatch')
    for c in calls:
        if charges[c['request_id']]['amount']!=c['input_tokens']+c['output_tokens']: raise RuntimeError('request usage mismatch')
    in_transit=0
    for event in events:
        if event['event']=='reserve':
            if in_transit: raise RuntimeError('unfinished previous allocation')
            in_transit=event['before']-event['after']
        elif event['event']=='allocate': in_transit-=event['amount']
        snap=event.get('account_snapshot')
        if in_transit<0: raise RuntimeError('allocation exceeds reserved transfer')
        if snap and sum(snap['wallet'].values())+snap['frozen']+snap['used']+in_transit!=config['budget']:
            raise RuntimeError('event-level ledger conservation mismatch')
    if in_transit: raise RuntimeError('unallocated transfer remains')
    replay=Craft(runner.sample)
    for t in tools_:
        if replay.step(t['action'])!=t['result']: raise RuntimeError('tool replay mismatch')
    if replay.stock!=env.stock: raise RuntimeError('terminal inventory mismatch')
    charged=sum(e['amount'] for e in events if e['event']=='charge')
    usage=sum(c['input_tokens']+c['output_tokens'] for c in calls if c['status']=='completed')
    if charged!=usage or charged!=runner.ledger.used or sum(runner.ledger.wallet.values())+runner.ledger.frozen+charged!=config["budget"]:
        raise RuntimeError('ledger/usage conservation mismatch')
    goals={n['node_id']:n['goal']['item'] for n in runner.nodes}
    def contains(product,item):
        return product==item or any(contains(x,item) for x in env.recipes.get(product,{}) if x in env.recipes)
    denies=[e for e in events if e['event']=='deny']
    local=any(d['reason']=='subtree_budget' and any(not v and contains(b,goals.get(d['node'],'')) for b,v in d['necessary_state'].items()) for d in denies)
    global_=any(d['reason']=='global_budget' and not all(d['necessary_state'].values()) for d in denies)
    integration=any(all(d['necessary_state'].values()) for d in denies)
    opportunities=[]
    for d in denies:
        prior=[t for t in tools_ if t['event_seq']<d['event_seq']]
        done=prior[-1]['result']['inventory'].get(runner.sample['goal'],0)>0 if prior else False
        opportunities.append(all(d['necessary_state'].values()) and not done and d['node']=='root')
    premature=[]
    for n in nodes:
        if n['reason']!='model_stopped': continue
        prior=[t for t in tools_ if t['event_seq']<n['event_seq']]
        inv=prior[-1]['result']['inventory'] if prior else {}
        premature.append(inv.get(n['goal']['item'],0)<n['goal']['count'])
    craft=[t for t in tools_ if t['action'].get('tool')=='craft']
    count_gt1=[t for t in craft if isinstance(t['action'].get('count'),(int,float)) and t['action']['count']>1]
    from budget_tree.analysis import cost_role as legacy_cost_role
    def cost_role(c,parents):
        from budget_tree.common import parse_json
        if c.get('role')=='management': return 'management'
        try:
            obj=parse_json(c.get('response') or '')
        except ValueError: return 'unknown'
        if not any(k in obj for k in ['children','weights','note','actions','tool','final']): return 'unknown'
        return legacy_cost_role(c,parents)
    parents={n['parent_id'] for n in runner.nodes if n['parent_id'] is not None}
    roles={role:sum(c['input_tokens']+c['output_tokens'] for c in calls if cost_role(c,parents)==role) for role in ['management','execution','mixed','unknown']}
    role_io={r:{io:sum(c[io+'_tokens'] for c in calls if cost_role(c,parents)==r) for io in ['input','output']} for r in ['management','execution','mixed','unknown']}
    milestone=None
    for t in tools_:
        snap=t.get('account_snapshot')
        if snap and all(snap['necessary_state'].values()):
            milestone=dict(event_seq=t['event_seq'],record_id=t['record_id'],parent_available=snap['wallet'].get('root'),parent_protected=snap['protected'].get('root',0),other_active_subtree_balances={k:v for k,v in snap['wallet'].items() if k!='root' and v},**snap);break
    nonroot=[n for n in runner.nodes if n['node_id']!='root']
    coverage={b['item']:any(contains(n['goal']['item'],b['item']) or contains(b['item'],n['goal']['item']) for n in nonroot) for b in runner.sample['necessary_branches']}
    return dict(milestone_balances=milestone,role_tokens_io=role_io,
                planned_branch_coverage=coverage,actual_tree=runner.nodes,root_direct_complete=env.complete() and not nonroot,
                root_stop_reason=next((n['reason'] for n in nodes if n['node_id']=='root'),None),
                craft_count_gt1_actions=len(count_gt1),craft_count_gt1_action_rate=len(count_gt1)/len(craft) if craft else None,
                all_invalid_actions=sum(not t['result']['ok'] for t in tools_),
                main_score=int(env.complete()),environment_reward=int(env.complete()),score_validity='valid',
                necessary_branch_definitions=runner.sample['necessary_branches'],necessary_branch_ever_reached=env.branch_state(),
                necessary_branch_unfinished_rate=sum(not v for v in env.branch_state().values())/len(env.branch_state()),
                starvation_local_necessary_branch=local,starvation_global_necessary_branch=global_,starvation_integration=integration,
                root_integration_opportunity_denied=any(opportunities),strict_integration_call_denied=None if any(opportunities) else False,
                strict_intent_rule='unsent model intent unknown; opportunity is not strict intent',final_without_goal=any(premature),
                craft_count_gt1=bool(count_gt1),craft_actions=len(craft),successful_craft_actions=sum(t['result']['ok'] for t in craft),
                invalid_craft_rate=sum(not t['result']['ok'] for t in craft)/len(craft) if craft else None,
                no_craft_actions=not craft,actual_tokens=charged,role_tokens=roles,ledger_exact=True,tool_replay_exact=True,
                quantity_evidence=[dict(record_id=t['record_id'],event_seq=t['event_seq'],action=t['action'],result=t['result']) for t in count_gt1],
                denial_evidence=[dict(record_id=d['record_id'],event_seq=d['event_seq'],reason=d['reason'],node=d['node'],state=d['necessary_state'],account_snapshot=d.get('account_snapshot'),associated_unfinished_branches=[b for b,v in d['necessary_state'].items() if not v and contains(b,goals.get(d['node'],''))] if d['node'] in goals else None) for d in denies],
                original_diagnostics=dict(starvation_local_necessary_branch=local,starvation_global_necessary_branch=global_,starvation_integration=integration),
                diagnostic_version='SUP-02-exact-event-snapshots-v2')

