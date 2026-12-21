import json
import time
from budget_tree.common import digest
from budget_tree.model import ContextLimit, BudgetLimit, ModelFailure


class ShardedModel:
    def __init__(self,path,cfg):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch=torch
        self.cfg=cfg
        self.tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        assert torch.cuda.device_count()==2, '14B requires exactly two managed visible GPUs'
        self.model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,torch_dtype=torch.bfloat16,device_map={'model.embed_tokens':0, **{'model.layers.'+str(i):int(i>=20) for i in range(40)}, 'model.norm':1,'lm_head':1}).eval()
        assert set(self.model.hf_device_map.values())=={0,1}
        self.model.generation_config.do_sample=False
        self.model.generation_config.temperature=None
        self.model.generation_config.top_p=None
        self.model.generation_config.top_k=None
    def tokens(self,text): return self.tokenizer.encode(text,add_special_tokens=False)
    def clip(self,text,n):
        ids=self.tokens(text)
        return self.tokenizer.decode(ids[:n],skip_special_tokens=True),len(ids)>n
    def prepare(self,messages):
        return self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt')
    def call(self,messages,account,ledger,node,records,episode,role='execution',max_new=512):
        messages=[dict(m) for m in messages]
        while True:
            ids=self.prepare(messages)
            if ids.shape[-1] < self.cfg['max_context_tokens']: break
            # Initial system and user task never truncated; remove oldest complete exchange.
            if len(messages)>3: del messages[2:4]
            else: raise ContextLimit('pinned task/system exceeds context')
        n=int(ids.shape[-1])
        maximum=min(max_new,self.cfg['max_context_tokens']-n,ledger.balance(account)-n)
        if maximum<1:
            ledger.event('deny',node=node,account=account,account_balance=ledger.balance(account),input_tokens=n,messages=messages,input_template_sha256=digest(messages),reason='global_budget' if ledger.shared or ledger.global_remaining()<n+1 else 'subtree_budget',necessary_state=ledger.state())
            raise BudgetLimit('insufficient input+one output token budget')
        request_id=episode+f'-{ledger.scope}-c{ledger.call_count:04d}'
        ledger.call_count+=1
        for device in range(2): self.torch.cuda.synchronize(device)
        started=time.monotonic()
        spans=[]
        pending=[]
        def before_forward(module,args,kwargs):
            events=[]
            for device in range(2):
                with self.torch.cuda.device(device):
                    event=self.torch.cuda.Event(enable_timing=True); event.record(); events.append(event)
            pending.append(events)
        def after_forward(module,args,kwargs,result):
            events=[]
            for device in range(2):
                with self.torch.cuda.device(device):
                    event=self.torch.cuda.Event(enable_timing=True); event.record(); events.append(event)
            spans.append((pending.pop(),events))
        pre=self.model.register_forward_pre_hook(before_forward,with_kwargs=True)
        post=self.model.register_forward_hook(after_forward,with_kwargs=True)
        try:
            with self.torch.inference_mode():
                output=self.model.generate(ids.to(self.model.get_input_embeddings().weight.device),attention_mask=self.torch.ones_like(ids,device=self.model.get_input_embeddings().weight.device),max_new_tokens=int(maximum),do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
            for device in range(2): self.torch.cuda.synchronize(device)
            per_device=[[a[d].elapsed_time(b[d])/1000 for a,b in spans] for d in range(2)]
            forward_seconds=[max(x) for x in zip(*per_device)]
            new=output[0,n:].tolist()
            text=self.tokenizer.decode(new,skip_special_tokens=True)
            ledger.charge(account,n+len(new),request_id,node)
            from budget_tree.analysis import cost_role
            actual_role=cost_role({'role':role,'response':text,'node_id':node},{node} if ledger.nodes.get(node,{}).get('has_delegated') else set())
            records.add('calls',episode_id=episode,request_id=request_id,node_id=node,**ledger.nodes.get(node,{'parent_id':None,'subtree_id':node}),role=actual_role,requested_role=role,phase=role,model_revision=self.cfg['revision'],input_tokens=n,output_tokens=len(new),reasoning_tokens=0,messages=messages,response=text,input_template_sha256=digest(messages),duration_seconds=time.monotonic()-started,prefill_forward_seconds=forward_seconds[0] if forward_seconds else None,decode_forward_seconds=sum(forward_seconds[1:]) if forward_seconds else None,timing_rule='per-device CUDA event spans across whole sharded forward including inter-device waits; max span per forward; not summed GPU compute; wall time separately recorded',output_limit=int(maximum),device_map=self.model.hf_device_map,per_device_forward_seconds=per_device,gpu_peak_bytes_per_device=[self.torch.cuda.max_memory_allocated(d) for d in range(2)],status='completed')
            return text,messages
        except Exception as e:
            # Generation exceptions may have consumed unknown tokens. Never mark the episode budget-valid.
            records.add('calls',episode_id=episode,request_id=request_id,node_id=node,role=role,model_revision=self.cfg['revision'],input_tokens=n,output_tokens=None,response=None,status='technical_failure',error=repr(e),duration_seconds=time.monotonic()-started)
            raise ModelFailure(repr(e)) from e
        finally:
            pre.remove()
            post.remove()

