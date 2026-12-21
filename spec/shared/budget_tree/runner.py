import json
import math
import time
from .common import digest, parse_json
from .ledger import Ledger
from .model import BudgetLimit, ContextLimit

TOOLS = '''Respond with ONE JSON object, no code. You may issue up to 4 sequential tool actions in "actions".
Craft tools: {"tool":"get","item":"ID","count":integer}, {"tool":"craft","item":"ID"}, {"tool":"inventory"}.
get can obtain only primitive ingredients, in any positive quantity. craft makes exactly ONE product per action and consumes its recipe. No loops or batch crafting.
Retrieval tools (only for questions): {"tool":"search_articles","query":"..."}, {"tool":"read_article","href":"...","query":"..."}.
Use only tools provided by the task. Inspect actual tool feedback; never claim inventory that tools did not produce.
You can explicitly store a note with "note":"..." (up to 2048 tokens).
When finished, return {"final":"answer or concise subtask result"}. For crafting, make the requested quantity with actual tools.
If delegation is allowed, you may instead return {"children":[{"id":"unique local ID","goal":{"item":"ID","count":integer},"weight":estimated_remaining_atomic_steps,"depends_on":[]}]} for crafting.
For retrieval use "goal":"standalone subquestion". Maximum 3 children per response. Only propose real subgoals, not the entire unchanged task.
All children run serially in depth first order. Dependencies refer to sibling IDs. Weight estimates use only visible task information and are required for all delegation policies.
You may coordinate, directly execute tools, and revise after feedback. The same tools, notes and feedback are available to all methods.'''

def policy(cfg,method):
    p=dict(cfg['methods'][method])
    if 'base' in p:
        p={**cfg['methods'][p.pop('base')],**p}
    return p

class AgentRunner:
    def __init__(self,model,cfg,sample,method,budget,perturbation,records,episode,environment):
        self.model=model; self.cfg=cfg; self.sample=sample; self.method=method
        self.policy=policy(cfg,method); self.perturbation=perturbation
        self.records=records; self.episode=episode; self.env=environment
        self.craft=sample['unit_id']!='U2'
        self.ledger=Ledger(budget,self.policy,records,episode,self.state)
        self.nodes=[]; self.next_node=0; self.saved_notes={}
        self.integration_margin=None
        self.outcomes=[]
        self.perturbation_applications=0
    def state(self):
        return self.env.branch_state() if self.craft else {}
    def achieved(self,goal):
        return self.craft and self.env.achieved(goal['item'],goal['count'])
    def next_id(self):
        self.next_node+=1
        return f'n{self.next_node:04d}'
    def prompt(self,goal,depth,fixed):
        allowed=depth<self.policy['max_depth']
        task={'goal':goal,'task_type':'craft' if self.craft else 'open_book_question'}
        if self.craft:
            task['recipes']=self.sample['recipes']
            task['inventory']=dict(self.env.stock)
            if fixed:
                task['visible_dependency_structure']={r['output']:r['inputs'] for r in self.sample['recipes']}
        text=TOOLS+f'\nDelegation allowed: {allowed}. Maximum management depth: {self.policy["max_depth"]}. Current depth: {depth}. Budget policy: {self.policy["authorization"]}, reserve={self.policy.get("reserve_fraction",0)}, recycle={self.policy.get("recycle",True)}.'
        note=self.saved_notes.get(digest(goal),'')
        return [{'role':'system','content':text},{'role':'user','content':json.dumps(task,ensure_ascii=False)+(f'\nRetained explicit note: {note}' if note else '')}]
    def invoke(self,messages,account,node,role='execution',max_new=512):
        text,trimmed=self.model.call(messages,account,self.ledger,node,self.records,self.episode,role,max_new)
        try: obj=parse_json(text)
        except ValueError as e: obj={'_parse_error':str(e)}
        return obj,trimmed+[{'role':'assistant','content':text}]
    def check_margin(self,account):
        if self.craft and account=='root' and self.integration_margin is None and all(self.state().values()):
            self.integration_margin={'parent_available':self.ledger.balance(account),'global_remaining':self.ledger.global_remaining()}
    def children(self,children,parent,account,depth,fixed,messages):
        if not isinstance(children,list):raise ValueError('children must be a list of objects')
        if not children: return messages
        if len(children)>3: raise ValueError('at most 3 children')
        if any(not isinstance(c,dict) or 'id' not in c or 'goal' not in c for c in children):
            raise ValueError('each child must contain id and goal')
        ids=[str(c['id']) for c in children]
        if len(set(ids))!=len(ids): raise ValueError('duplicate sibling ID')
        for c in children:
            c['id']=str(c['id']); c['weight']=float(c.get('weight',1))
            if not math.isfinite(c['weight']): raise ValueError('nonfinite weight')
            c['weight']=max(1,c['weight'])
            if self.craft:
                g=c['goal']
                if not isinstance(g,dict) or g.get('item') not in self.env.recipes or type(g.get('count')) is not int or g['count']<1:
                    raise ValueError('craft child goal must specify craftable item and positive count')
            elif not isinstance(c['goal'],str): raise ValueError('retrieval child goal must be a string')
            if not set(c.get('depends_on',[]))<=set(ids)-{c['id']}: raise ValueError('invalid sibling dependencies')
            c['node_id']=self.next_id()
            c['account_id']=c['node_id']
        # Build dependency-respecting order before assigning/consuming child accounts.
        pending=list(children); ordered=[]; done=set()
        original_weights={c['id']:c['weight'] for c in children}
        reversed_batches=[]
        while pending:
            ready=sorted([c for c in pending if set(c.get('depends_on',[]))<=done],key=lambda c:c['id'])
            if not ready: raise ValueError('cyclic sibling dependencies')
            if self.perturbation=='reverse_exchangeable_siblings':
                if len(ready)>1:
                    reversed_batches.append([c['id'] for c in ready])
                    self.perturbation_applications+=1
                ready.reverse()
            for c in ready:
                ordered.append(c);done.add(c['id']);pending.remove(c)
        if self.perturbation=='weight_noise_odd_0.5_even_2':
            self.perturbation_applications+=1
            for i,c in enumerate(sorted(children,key=lambda c:c['id'])):
                c['weight']*=0.5 if i%2==0 else 2
        accounts=self.ledger.allocate(account,children)
        self.records.add('delegation_events',episode_id=self.episode,node_id=parent,depth=depth,perturbation=self.perturbation,execution_order=[c['id'] for c in ordered],estimated_weights=original_weights,allocation_weights={c['id']:c['weight'] for c in children},reversed_ready_batches=reversed_batches,accounts=accounts)
        self.ledger.nodes[parent]['has_delegated']=True
        feedback=[]
        child_status={}
        for c in ordered:
            description=json.dumps(c['goal'],ensure_ascii=False)
            _,truncated=self.model.clip(description,512)
            unmet=[d for d in c.get('depends_on',[]) if not child_status.get(d,False)]
            if unmet:
                answer='prerequisite sibling did not complete: '+','.join(unmet)
            elif truncated:
                answer='subtask description exceeds 512 tokens; rejected'
            else:
                answer=self.node(c['goal'],accounts[c['id']],c['node_id'],parent,depth+1,fixed)
            self.ledger.close(accounts[c['id']],account)
            self.check_margin(account)
            clipped,cut=self.model.clip(str(answer),512)
            child_status[c['id']]=self.achieved(c['goal']) if self.craft else bool(answer and answer not in ['budget_exhausted','context_exhausted'])
            feedback.append({'id':c['id'],'goal':c['goal'],'return':clipped,'return_truncated':cut,'achieved':child_status[c['id']]})
        messages.append({'role':'user','content':json.dumps({'children_results':feedback,'environment':self.env.view() if self.craft else None},ensure_ascii=False)})
        return messages
    def node(self,goal,account,node,parent,depth,fixed):
        self.nodes.append({'node_id':node,'parent_id':parent,'depth':depth,'goal':goal})
        self.ledger.nodes[node]={'parent_id':parent,'subtree_id':node,'account_id':account}
        messages=self.prompt(goal,depth,fixed)
        final=''
        reason='active'
        try:
            # Fixed decomposition is a shared visible recipe DAG, not a model-dependent plan.
            deps=self.env.fixed_children(goal['item'],goal['count']) if self.craft and fixed and depth<self.policy['max_depth'] else []
            if deps:
                messages.append({'role':'user','content':json.dumps({'fixed_children':deps,'instruction':'Estimate remaining atomic work for each visible child. Return {"weights":{"child_id":number,...}}. Do not execute tools in this estimation response.'})})
                try:
                    obj,messages=self.invoke(messages,account,node,'management')
                    weights=obj.get('weights',{})
                    if not isinstance(weights,dict):
                        weights={}
                        messages.append({'role':'user','content':'Invalid estimate shape; common fallback weight=1 for every child.'})
                    for c in deps:
                        w=weights.get(c['id'],1)
                        c['weight']=max(1,float(w)) if isinstance(w,(int,float)) and math.isfinite(w) else 1
                except ValueError as e:
                    messages.append({'role':'user','content':'Invalid estimate; common fallback weight=1 for every child. '+str(e)})
                messages=self.children(deps,node,account,depth,fixed,messages)
            while not self.achieved(goal):
                try:
                    obj,messages=self.invoke(messages,account,node,'mixed')
                except ValueError as e:
                    messages.append({'role':'user','content':'Invalid JSON response: '+str(e)+'. Respond with one valid JSON object.'})
                    continue
                if 'note' in obj:
                    note,cut=self.model.clip(str(obj['note']),2048)
                    self.saved_notes[digest(goal)]=note
                    messages[1]['content']=messages[1]['content'].split('\nRetained explicit note:')[0]+'\nRetained explicit note: '+note
                    if cut: messages.append({'role':'user','content':'Explicit note truncated to 2048 tokens.'})
                has_actions=isinstance(obj.get('actions'),list) and bool(obj['actions'])
                if has_actions and obj.get('children'):
                    messages.append({'role':'user','content':'No action executed. Nonempty actions and nonempty children are alternative requests; submit one of them. A final field may follow actions after those actions execute.'})
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='conflicting_actions_children_rejected',raw_object=obj)
                    continue
                if 'final' in obj and not has_actions:
                    final=str(obj['final']);reason='model_stopped'
                    break
                if obj.get('children') and not has_actions:
                    if depth>=self.policy['max_depth']:
                        messages.append({'role':'user','content':'Further delegation unavailable at this node; execute directly with the same tools.'})
                    else:
                        try:
                            if fixed:
                                allowed={c['id']:c['goal'] for c in self.env.fixed_children(goal['item'],goal['count'])}
                                if any(c.get('id') not in allowed or c.get('goal')!=allowed[c['id']] for c in obj['children']):
                                    raise ValueError('fixed-plan reauthorization must use exactly the visible dependency goals and IDs')
                            messages=self.children(obj['children'],node,account,depth,fixed,messages)
                        except (ValueError,KeyError,TypeError) as e: messages.append({'role':'user','content':'Invalid delegation: '+str(e)})
                    continue
                # A retrieval tool object shown in the prompt is also an unambiguous
                # single action. Preserve the actual request; do not invent arguments.
                if not self.craft and 'actions' not in obj and obj.get('tool') in ['search_articles','read_article']:
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='single_retrieval_tool_object',raw_object=obj,normalized_actions=[obj])
                    actions=[obj]
                else:actions=obj.get('actions',[])
                if not isinstance(actions,list) or not actions:
                    messages.append({'role':'user','content':'No action executed. Return actions, children, or final.'})
                    continue
                results=[]
                for action in actions[:4]:
                    if not isinstance(action,dict):
                        results.append({'ok':False,'error':'action must be object'});continue
                    tool_started=time.monotonic()
                    result=self.env.step(action)
                    tool_seconds=time.monotonic()-tool_started
                    results.append({'action':action,'result':result})
                    self.records.add('tool_events',episode_id=self.episode,node_id=node,action=action,result=result,duration_seconds=tool_seconds)
                    self.check_margin(account)
                    if self.craft and self.env.complete(): break
                messages.append({'role':'user','content':json.dumps({'tool_feedback':results,'ignored_extra_actions':max(0,len(actions)-4)},ensure_ascii=False)})
                if 'final' in obj:
                    final=str(obj['final']);reason='model_stopped'
                    self.records.add('protocol_events',episode_id=self.episode,node_id=node,adaptation='actions_before_final',executed_actions=len(results),ignored_extra_actions=max(0,len(actions)-4),raw_object=obj)
                    break
            if self.achieved(goal):
                reason='goal_achieved'
                final=final or json.dumps({'achieved':goal,'inventory':dict(self.env.stock)})
        except BudgetLimit:
            reason='budget_exhausted'
        except ContextLimit:
            reason='context_exhausted'
        self.outcomes.append({'node_id':node,'reason':reason,'achieved':self.achieved(goal) if self.craft else None})
        self.records.add('node_results',episode_id=self.episode,node_id=node,parent_id=parent,depth=depth,goal=goal,reason=reason,final=final)
        return final or reason
    def run(self):
        goal={'item':self.sample['goal'],'count':1} if self.craft else self.sample['question']
        result=self.node(goal,'root','root',None,0,self.sample['unit_id'] in ['U1','U3'])
        return {'prediction':result,'tree':self.nodes,'node_outcomes':self.outcomes,'actual_tokens':self.ledger.used,'budget_events_denied':self.ledger.denials,'integration_margin':self.integration_margin,'necessary_branches':self.state(),'management_tree_depth':max(n['depth'] for n in self.nodes),'frozen_tokens':self.ledger.frozen,'delegation_observed':len(self.nodes)>1,'perturbation_application_count':self.perturbation_applications,'perturbation_status':'not_requested' if self.perturbation=='none' else 'applied' if self.perturbation_applications else 'not_triggered'}
