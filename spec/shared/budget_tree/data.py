import collections
import json
import pathlib
import re
import numpy as np
from .common import ROOT, digest, file_hash, save

def synthetic(unit, split, D, W, H, j):
    key = f'D1.1|{unit}|{split}|D{D}|W{W}|H{H}|{j:04d}'
    seed = int.from_bytes(__import__('hashlib').sha256(key.encode()).digest(), 'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    names = set()
    def name():
        while True:
            s = 'i'+rng.bytes(3).hex()
            if s not in names:
                names.add(s)
                return s
    demands = ([5,5] if W==2 else [6,6,6]) if H==1 else ([8,2] if W==2 else [12,3,3])
    demands = list(np.roll(demands, int(rng.integers(W))))
    recipes, branches = [], []
    for amount in demands:
        prior = name()
        for depth in range(D-1):
            out = name()
            recipes.append({'output':out, 'inputs':{prior:1, name():1}})
            prior = out
        branches.append({'item':prior, 'count':int(amount)})
    goal = name()
    recipes.append({'output':goal, 'inputs':{b['item']:b['count'] for b in branches}})
    recipes = [recipes[int(i)] for i in rng.permutation(len(recipes))]
    obj = {'sample_id':f'{unit}-{split}-D{D}-W{W}-H{H}-{j:04d}', 'unit_id':unit, 'split':split, 'stratum':{'D':D,'W':W,'H':H}, 'seed_key':key, 'seed_sha256':__import__('hashlib').sha256(key.encode()).hexdigest(), 'goal':goal,'recipes':recipes,'necessary_branches':branches,'initial_inventory':{}}
    obj['content_sha256'] = digest({'goal':goal,'recipes':recipes})
    return obj

def materialize_synthetic(unit, cfg):
    directory = ROOT/'data/synthetic/D1.1'/unit
    samples = []
    for split, n in [('dev',cfg['development_per_stratum']),('test',cfg['formal_per_stratum'])]:
        for D in [2,4]:
            for W in [2,3]:
                for H in [1,4]:
                    for j in range(1,n+1):
                        obj = synthetic(unit,split,D,W,H,j)
                        path = directory/(obj['sample_id']+'.json')
                        if path.exists():
                            if json.loads(path.read_text()) != obj:
                                raise RuntimeError(f'Frozen instance differs: {path}')
                        else:
                            save(path,obj)
                        samples.append(obj)
    if len({s['content_sha256'] for s in samples}) != len(samples):
        raise RuntimeError(f'{unit} has duplicate generated contents')
    return samples, {'directory':str(directory),'manifest_sha256':digest(samples),'ids':[s['sample_id'] for s in samples]}

class Craft:
    def __init__(self, sample):
        self.sample=sample
        self.recipes={r['output']:r['inputs'] for r in sample['recipes']}
        self.stock=collections.Counter()
        self.milestones=set()
        self.actions=[]
    def achieved(self,item,count):
        return self.stock[item]>=count
    def complete(self):
        return self.stock[self.sample['goal']]>=1
    def branch_state(self):
        return {b['item']:b['item'] in self.milestones for b in self.sample['necessary_branches']}
    def fixed_children(self,item,count):
        return [{'id':x,'goal':{'item':x,'count':v*count},'weight':1} for x,v in sorted(self.recipes.get(item,{}).items()) if x in self.recipes]
    def view(self):
        return {'inventory':dict(self.stock),'target_completed':self.complete()}
    def step(self, action):
        op=action.get('tool')
        item=action.get('item')
        try:
            if op=='get':
                count=action.get('count',1)
                primitives={x for r in self.recipes.values() for x in r}-set(self.recipes)
                if item not in primitives or type(count) is not int or count<=0:
                    raise ValueError('get only accepts primitive item and positive integer count')
                self.stock[item]+=count
            elif op=='craft':
                if item not in self.recipes: raise ValueError('unknown craftable item')
                if any(self.stock[x]<n for x,n in self.recipes[item].items()):
                    raise ValueError('insufficient ingredients')
                for x,n in self.recipes[item].items(): self.stock[x]-=n
                self.stock[item]+=1
            elif op!='inventory':
                raise ValueError('unknown tool')
            result={'ok':True,**self.view()}
        except (ValueError, TypeError) as e:
            result={'ok':False,'error':str(e),**self.view()}
        for b in self.sample['necessary_branches']:
            if self.achieved(b['item'],b['count']): self.milestones.add(b['item'])
        self.actions.append({'action':action,'result':result})
        return result

def load_fanout(cfg):
    path=ROOT/'data/fanoutqa'/cfg['development_filename']
    raw=json.loads(path.read_text())
    if len(raw)!=310 or len({q['id'] for q in raw})!=310:
        raise RuntimeError('Specified U2 input must contain 310 unique questions')
    def leaves(node):
        return sum(leaves(c) for c in node['decomposition']) if node['decomposition'] else 1
    ranked=sorted(raw,key=lambda q:(leaves(q),q['id']))
    samples=[]
    pilot=[]
    offset=0
    for layer,n in enumerate([103,103,104]):
        group=ranked[offset:offset+n]; offset+=n
        group.sort(key=lambda q:__import__('hashlib').sha256(('U2-split-12001|'+q['id']).encode()).digest())
        dev=group[:20]
        pilot.extend(q['id'] for q in sorted(dev,key=lambda q:__import__('hashlib').sha256(('U2-pilot-12003|'+q['id']).encode()).digest())[:[5,4,4][layer]])
        for idx,q in enumerate(group):
            samples.append({**q,'sample_id':q['id'],'unit_id':'U2','split':'dev' if idx<20 else 'test','stratum':layer,'content_sha256':digest(q)})
    return samples, {'path':str(path),'sha256':file_hash(path),'data_pair_id':cfg['data_pair_id'],'pilot_ids':pilot,'ids':[s['sample_id'] for s in samples]}
