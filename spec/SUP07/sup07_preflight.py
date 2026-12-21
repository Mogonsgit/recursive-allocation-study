"""Read-only resource/tokenizer audit after freeze; does not load weights or call judge."""
import ast, inspect, json, pathlib, sys
from sup07 import *
def preflight(frozen,out):
    import torch, transformers, numpy, accelerate
    from transformers import AutoTokenizer
    cfg=json.loads((frozen/'config.json').read_text()); check_sources(cfg['sources'])
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    reports={}
    for phase in ['validation','formal']:
        ms=rows(frozen/(phase+'-materials.jsonl')); counts=[]
        for m in ms:
            assert set(m)=={'anonymous_key','question','reference','candidate'}
            messages=fanout.judge_messages(m['question'],m['reference'],m['candidate'])
            counts.append(dict(anonymous_key=m['anonymous_key'],input_tokens=len(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)),prompt_sha256=digest(messages)))
        csvout(out/(phase+'-context-audit.csv'),counts)
        reports[phase]=dict(n=len(ms),max_input_tokens=max(r['input_tokens'] for r in counts),cannot_fit_even_one_output=sum(r['input_tokens']+1>8192 for r in counts),output_cap_reduced_below_256=sum(7936<r['input_tokens']<8192 for r in counts))
    for p in [HERE/'sup07.py',HERE/'sup07_analysis.py',HERE/'sup04_model.py']:
        ast.parse(p.read_text())
    source=inspect.getsource(fanout.judge)
    assert "re.findall(r'^\\s*([A-F])\\s*$',text,re.M)" in source
    assert 'range(2)' in source
    save(out/'preflight.json',dict(time=now(),phases=reports,python=sys.version,executable=sys.executable,dependencies={n:__import__(n).__version__ for n in ['torch','transformers','numpy','accelerate']},prompt_function_sha256=digest(inspect.getsource(fanout.judge_messages)),parser_function_sha256=digest(source),loaded_weights=False,model_calls=0,weight_hashes_recomputed=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--frozen',required=True,type=pathlib.Path); p.add_argument('--out',required=True,type=pathlib.Path); a=p.parse_args(); preflight(a.frozen,a.out)
