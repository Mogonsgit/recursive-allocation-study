"""Question-level exposure; forced root children are never autonomous proposals."""
import json
from sup02 import rows, digest

def exposure(runner,rec,ep,c):
    seq=lambda k:rec.episode_streams[k].get(ep,[]) if hasattr(rec,'episode_streams') else [r for r in rows(rec.path/(k+'.jsonl')) if r['episode_id']==ep]
    calls=seq('calls'); denials=[r for r in seq('budget_events') if r['event']=='deny']
    deleg=seq('delegation_events'); scaff=seq('scaffold_events'); nodes=runner.nodes
    root=getattr(runner,'root_operation',None); is_g=c['arm_id'].endswith('G')
    forced=set(root['child_nodes'].values()) if root and is_g else set()
    # Repeated identical goals are exposed as redundant requests; no success filtering.
    autonomous=[n for n in nodes if n['node_id']!='root' and n['node_id'] not in forced]
    seen=set(); duplicates=[]
    for n in autonomous:
        key=(n['parent_id'],digest(n['goal']))
        if key in seen: duplicates.append(n['node_id'])
        seen.add(key)
    def contains(product,item):
        return product==item or any(contains(x,item) for x in runner.env.recipes.get(product,{}) if x in runner.env.recipes)
    planned={b['item']:any(contains(n['goal']['item'],b['item']) or contains(b['item'],n['goal']['item']) for n in nodes if n['node_id']!='root') for b in runner.sample['necessary_branches']}
    requests=[]
    for child in runner.env.fixed_children(runner.sample['goal'],1):
        node=root['child_nodes'].get(child['id']) if root else None
        requests.append(dict(child=child,node_id=node,paid_request_ids=[r['request_id'] for r in calls if r['node_id']==node],denials=[r for r in denials if r['node']==node],account_established=node is not None))
    if not is_g and scaff: raise RuntimeError('free arm unexpectedly scaffolded')
    if any(n['node_id'] in forced and n['depth']!=1 for n in nodes): raise RuntimeError('nonroot forced children')
    return dict(root_plan_required=is_g,root_account_established=bool(root),root_operation=root,root_child_requests=requests,
        root_estimate_events=scaff,root_execution_coverage=sum(bool(x['paid_request_ids']) for x in requests)/len(requests) if is_g and requests else None,
        autonomous_subtasks=len(autonomous),autonomous_descendant_subtasks=sum(n['depth']>1 for n in autonomous),
        autonomous_delegation=bool(autonomous),descendant_autonomous_delegation=any(n['depth']>1 for n in autonomous),
        max_management_depth=max(n['depth'] for n in nodes),repeated_autonomous_goal_nodes=duplicates,
        invalid_delegation_feedback=[dict(request_id=x['request_id'],message=m['content']) for x in calls for m in x['messages'] if 'Invalid delegation:' in m['content']],
        unproposed_necessary_branches=[k for k,v in planned.items() if not v],necessary_work_ever_reached=runner.env.branch_state(),
        note='No delegation remains in the full question denominator. Coverage is actual paid root-child call coverage, not physical completion.')
