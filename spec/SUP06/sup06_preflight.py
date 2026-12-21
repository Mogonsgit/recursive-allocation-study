"""Targeted deterministic contract checks, never scientific predictions or real validation."""
import json,pathlib,tempfile
import sup06 as s

class ScriptModel:
    def clip(self,text,n):return text,False
    def call(self,messages,account,ledger,node,records,episode,role='execution',max_new=512):
        rid=episode+'-agent-c'+str(ledger.call_count);ledger.call_count+=1
        obj={'weights':{}} if role=='management' else {'final':'contract fixture stop'}
        ledger.charge(account,2,rid,node)
        records.add('calls',episode_id=episode,request_id=rid,node_id=node,**ledger.nodes[node],role=role,model_revision=s.factor_config({'model':{}})['model']['revision'],input_tokens=1,output_tokens=1,output_limit=max_new,messages=messages,response=json.dumps(obj),input_template_sha256=s.b.digest(messages),status='completed')
        return json.dumps(obj),messages

def main():
    cfg=s.factor_config(json.loads((s.CODE/'configs/design-D1.1.json').read_text())); results=[]
    assert len(s.matrix('dev'))==56 and len(s.matrix('test'))==560
    assert not set(s.ids('dev'))&set(s.ids('test'))
    for c in s.matrix('dev'):
        sample,_=s.load_sample(c['sample_id'])
        with tempfile.TemporaryDirectory(prefix='sup06-contract-') as tmp:
            rec=s.b.SequencedRecords(pathlib.Path(tmp)/'streams',{'test_type':'synthetic_model_contract_fixture'})
            env=s.b.Craft(sample);g=c['arm_id'].endswith('G');cls=s.root_impl.RootRunner if g else s.b.InterfaceRunner
            runner=cls(ScriptModel(),cfg,sample,c['method_id'],16384,'none',rec,'fixture',env,**({} if g else {'interface_condition':'I0'}));rec.runner=runner
            result=runner.run();score=s.diagnostics(runner,env,rec,'fixture',c)
            assert score['main_score']==0 and score['necessary_branch_unfinished_rate']==1
            assert bool(getattr(runner,'root_operation',None))==g
            assert all(n['depth']<=1 for n in runner.nodes)
            assert score['exposure']['autonomous_subtasks']==0
            if g:assert score['exposure']['root_execution_coverage']==1
            rec.add('episodes',episode_id='fixture',**c,**result);rec.add('scores',episode_id='fixture',**c,**score)
            results.append({'cell_id':c['cell_id'],'contract_check':'passed','calls':len(s.b.rows(rec.path/'calls.jsonl'))})
    print(json.dumps({'status':'56 targeted synthetic contract fixtures passed; NOT real dev validation','cells':results,'policy':s.policy_audit(cfg)},ensure_ascii=False))
if __name__=='__main__':main()
