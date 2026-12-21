"""SUP01 ledger replay, extracted unchanged to avoid offline CLI environment side effects."""
import math
from budget_tree.common import digest

def ref(r):
    return {k:r.get(k) for k in ('_kind','_line','record_id','event_id','request_id','node_id','timestamp')}

def state_accounts(wallet,protected,frozen,used,budget,pending):
    return dict(parent_available=wallet.get('root',0),parent_protected=protected.get('root',0),
                parent_unprotected=wallet.get('root',0)-protected.get('root',0),
                other_active_subtrees=sum(v for k,v in wallet.items() if k!='root'),
                frozen=frozen,global_unspent=budget-used,used=used,pending_allocation=pending)

def ledger_replay(g,budget,p):
    wallet={'root':budget}; protected={}; frozen=used=pending=0; issues=[]; snaps=[]; denials=[]
    calls={}; duplicate_calls=[]
    for c in g['calls']:
        if '-judge-' in c.get('request_id','') or c.get('role')=='judge':continue
        rid=c.get('request_id')
        if rid in calls: duplicate_calls.append(rid)
        calls[rid]=c
    charged=set(); shared=p['authorization']=='global_pool'
    events=[r for r in g['budget_events'] if r.get('scope','agent')=='agent']
    ids=[e.get('event_id') for e in events]
    if len(set(ids))!=len(ids):issues.append({'reason':'duplicate_or_missing_budget_event_id'})
    # Event IDs are ledger-local monotonic counters; do not sort lexical timestamps over them.
    try:
        seq=[int(e['event_id'].rsplit('e',1)[1]) for e in events]
        if seq!=list(range(1,len(seq)+1)):issues.append({'reason':'noncontiguous_budget_event_sequence'})
    except (KeyError,ValueError):issues.append({'reason':'unreadable_budget_event_sequence'})
    for e in events:
        kind=e.get('event'); errs=[]
        try:
            n=e.get('amount',0)
            if type(n) is not int or n<0:raise ValueError('invalid amount')
            if kind=='charge':
                a=e['account']; c=calls.get(e['request_id']);charged.add(e['request_id'])
                if not c:errs.append('missing_matching_call')
                elif c.get('status')!='completed' or c.get('output_tokens') is None:errs.append('unknown_usage')
                else:
                    if n!=c['input_tokens']+c['output_tokens']:errs.append('call_charge_mismatch')
                    if wallet.get(a,0)<c['input_tokens']+1:errs.append('pre_call_input_plus_one_illegal')
                    if c.get('input_template_sha256')!=digest(c.get('messages')):errs.append('input_template_hash_mismatch')
                    if c['output_tokens']>c.get('output_limit',-1):errs.append('output_limit_exceeded')
                if e['before']!=wallet.get(a):errs.append('before_balance_mismatch')
                if n>wallet.get(a,0) or n>budget-used:errs.append('overspend')
                wallet[a]=wallet.get(a,0)-n;used+=n
                if a in protected:protected[a]=min(protected[a],wallet[a])
                if e['after']!=wallet[a]:errs.append('after_balance_mismatch')
            elif kind=='reserve':
                a=e['node']; before=wallet[a]
                expected=protected.get(a,math.ceil(before*p.get('reserve_fraction',0.2)))
                if e['before']!=before or n!=expected or e['after']!=n:errs.append('reserve_mismatch')
                if pending:errs.append('unfinished_previous_allocation')
                pending=before-n;wallet[a]=n;protected[a]=n
            elif kind=='allocate':
                a=e['child_id']
                if a in wallet:errs.append('reused_account')
                wallet[a]=n;pending-=n
                if pending<0:errs.append('allocation_exceeds_available')
            elif kind in ('return','freeze'):
                child=e['child_id'];parent=e['parent_id']
                if wallet.get(child)!=n:errs.append('close_amount_mismatch')
                wallet[child]=0
                if kind=='return':wallet[parent]+=n
                else:frozen+=n
                if (kind=='return')!=p.get('recycle',True):errs.append('recycle_policy_mismatch')
            elif kind=='deny':
                a='root' if shared else e['account']; bal=wallet.get(a)
                if bal!=e.get('account_balance'):errs.append('deny_balance_mismatch')
                if bal is not None and bal>=e['input_tokens']+1:errs.append('denial_without_budget_limit')
                reason='global_budget' if shared or budget-used<e['input_tokens']+1 else 'subtree_budget'
                if reason!=e['reason']:errs.append('denial_reason_mismatch')
                denials.append((e,state_accounts(wallet,protected,frozen,used,budget,pending)))
            else:errs.append('unknown_budget_event')
            if e['global_used']!=used or e['global_remaining']!=budget-used:errs.append('global_counter_mismatch')
            if sum(wallet.values())+frozen+used+pending!=budget:errs.append('conservation_failure')
            if min(wallet.values())<0:errs.append('negative_balance')
        except (KeyError,TypeError,ValueError) as ex:errs.append('missing_or_invalid_ledger_field:'+str(ex))
        if errs:issues.append(dict(evidence=ref(e),reasons=errs))
        snaps.append((e,state_accounts(wallet,protected,frozen,used,budget,pending)))
    if pending:issues.append({'reason':'unclosed_allocation_transaction'})
    if set(calls)!=charged:issues.append({'reason':'call_charge_coverage','unmatched':sorted(set(calls)^charged)})
    if duplicate_calls:issues.append({'reason':'duplicate_request_id','ids':duplicate_calls})
    if not events:issues.append({'reason':'missing_budget_events'})
    # Match authorization to its recorded sibling group; test exact largest-remainder shares.
    for d in g['delegation_events']:
        if shared:continue
        accounts=d.get('accounts',{});weights=d.get('allocation_weights',{})
        try:
            matched=[(i,x) for i,x in enumerate(events) if x.get('event')=='allocate' and x.get('child_id') in set(accounts.values())]
            if len(matched)!=len(accounts) or not accounts:raise ValueError('allocation coverage mismatch')
            reserves=[x for x in events[:matched[0][0]] if x.get('event')=='reserve' and x.get('node')==matched[0][1]['parent_id']]
            if not reserves:raise ValueError('missing reserve transaction')
            reserve=reserves[-1];available=reserve['before']-reserve['amount']
            ids=list(accounts);ws=[max(1e-12,float(weights[k])) if p['authorization']=='difficulty_weighted' else 1. for k in ids]
            raw=[available*w/sum(ws) for w in ws];shares=[math.floor(x) for x in raw]
            order=sorted(range(len(ids)),key=lambda i:(-(raw[i]-shares[i]),ids[i]))
            for i in order[:available-sum(shares)]:shares[i]+=1
            actual={x['child_id']:x['amount'] for _,x in matched}
            if any(actual[accounts[k]]!=n for k,n in zip(ids,shares)):raise ValueError('largest-remainder share mismatch')
        except (KeyError,ValueError,TypeError) as ex:
            issues.append(dict(reason='delegation_allocation_not_verified',detail=str(ex),evidence=ref(d)))
    return dict(issues=issues,snapshots=snaps,denials=denials,used=used,
                terminal=state_accounts(wallet,protected,frozen,used,budget,pending))
