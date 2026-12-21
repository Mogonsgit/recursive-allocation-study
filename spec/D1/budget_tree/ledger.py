import math

class Ledger:
    def __init__(self,budget,policy,records,episode,state,scope='agent'):
        self.initial=budget
        self.used=0
        self.wallet={'root':budget}
        self.policy=policy
        self.shared=policy['authorization']=='global_pool'
        self.records=records
        self.episode=episode
        self.state=state
        self.call_count=0
        self.frozen=0
        self.denials=[]
        self.scope=scope
        self.event_count=0
        self.nodes={}
        self.protected={}
    def event(self,kind,**fields):
        if kind=='deny': self.denials.append(fields)
        self.event_count+=1
        self.records.add('budget_events',episode_id=self.episode,event_id=f'{self.episode}-{self.scope}-e{self.event_count:05d}',scope=self.scope,event=kind,global_used=self.used,global_remaining=self.global_remaining(),**fields)
    def global_remaining(self): return self.initial-self.used
    def balance(self,account): return self.wallet['root' if self.shared else account]
    def charge(self,account,n,request,node):
        account='root' if self.shared else account
        before=self.wallet[account]
        if n>before or n>self.global_remaining(): raise RuntimeError('budget conservation violation')
        self.wallet[account]-=n
        if account in self.protected:
            self.protected[account]=min(self.protected[account],self.wallet[account])
        self.used+=n
        self.event('charge',account=account,node=node,before=before,after=self.wallet[account],amount=n,request_id=request)
    def allocate(self,parent,children):
        if self.shared: return {c['id']:parent for c in children}
        before=self.wallet[parent]
        # A parent's existing integration reserve can fund that parent's own calls,
        # but must never be lent to descendants during a later reauthorization.
        reserve=self.protected.get(parent,math.ceil(before*self.policy.get('reserve_fraction',0.2)))
        self.protected[parent]=reserve
        available=before-reserve
        weights=[max(1e-12,float(c['weight'])) if self.policy['authorization']=='difficulty_weighted' else 1.0 for c in children]
        total=sum(weights)
        raw=[available*w/total for w in weights]
        shares=[math.floor(x) for x in raw]
        order=sorted(range(len(children)),key=lambda i:(-(raw[i]-shares[i]),children[i]['id']))
        for i in order[:available-sum(shares)]: shares[i]+=1
        self.wallet[parent]=reserve
        self.event('reserve',node=parent,amount=reserve,before=before,after=reserve)
        accounts={}
        for c,n in zip(children,shares):
            key=c['account_id']
            if key in self.wallet: raise RuntimeError('account ID reused')
            self.wallet[key]=n
            accounts[c['id']]=key
            self.event('allocate',parent_id=parent,child_id=key,amount=n,transfer_not_cost=True)
        return accounts
    def close(self,child,parent):
        if self.shared: return
        n=self.wallet[child]
        self.wallet[child]=0
        if self.policy.get('recycle',True):
            self.wallet[parent]+=n
            kind='return'
        else:
            self.frozen+=n
            kind='freeze'
        self.event(kind,child_id=child,parent_id=parent,amount=n,transfer_not_cost=True)
        if sum(self.wallet.values())+self.frozen+self.used!=self.initial:
            raise RuntimeError('budget conservation violation after close')
