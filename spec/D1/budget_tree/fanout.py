"""Frozen-snapshot retrieval and official string / local factuality scoring."""
import importlib.util
import json
import os
import pathlib
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from .common import CODE, ROOT, digest, file_hash

def official_module(name,rel):
    spec=importlib.util.spec_from_file_location(name,CODE/'reference/zhudotexe__fanoutqa/fanoutqa'/rel)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_norm=None
def normalize(text):
    global _norm
    if _norm is None: _norm=official_module('pinned_fanout_norm','norm.py')
    return _norm.normalize(str(text))

def search_candidates(xml_text):
    """Kiwix 3.8.2/libkiwix 14.2 uses RSS items for format=xml.

    Specification: https://github.com/kiwix/libkiwix/blob/14.2.0/static/templates/search_result.xml
    An unexpected response format is an adapter error, never a valid empty search.
    """
    root=ET.fromstring(xml_text)
    ns=root.tag.split('}')[0]+'}' if root.tag.startswith('{') else ''
    tag=root.tag.split('}')[-1]
    if tag=='rss':
        channel=root.find(ns+'channel')
        if channel is None:raise ValueError('Kiwix RSS response has no channel')
        entries=channel.findall(ns+'item')
    elif tag=='feed':entries=root.findall(ns+'entry')
    else:raise ValueError('Kiwix search response is not RSS/Atom XML')
    out=[]
    for entry in entries:
        title=entry.find(ns+'title');link=entry.find(ns+'link')
        if title is None or link is None:raise ValueError('Kiwix result lacks title/link')
        href=(link.text or '').strip() if tag=='rss' else link.get('href','')
        if not href:raise ValueError('Kiwix result has empty link')
        out.append((title.text or '',href))
    return out

def string_score(reference,candidate):
    # Pinned fanoutqa eval/string.py algorithm, using its unmodified normalizer.
    def find(ref):
        if isinstance(ref,list):
            values=[find(x) for x in ref]
            missing=[m for v in values for m in v[2]]
            n=len(ref)
        elif isinstance(ref,dict):
            values=[find(x) for pair in ref.items() for x in pair]
            missing=[m for v in values for m in v[2]]
            n=len(ref)*2
        else:
            text=normalize('yes' if ref is True else 'no' if ref is False else ref)
            missing=[] if re.search(r'\b'+re.escape(text)+r'\b',normalize(candidate)) else [text]
            return not missing, 0 if missing else 1,missing
        if n==0: raise ValueError('empty official reference answer')
        return len(missing)==0,(n-len(missing))/n,missing
    found,score,missing=find(reference)
    return {'loose':score,'strict':int(found),'missing_strings':missing}

class Kiwix:
    def __init__(self,cfg,model):
        self.cfg=cfg;self.model=model
        self.base=cfg['corpus']['service_base'].rstrip('/')
        self.book=cfg['corpus']['book_name']
        archive=ROOT/'data/fanoutqa'/cfg['corpus']['archive']
        if not archive.exists(): raise FileNotFoundError(f'U2 frozen corpus absent: {archive}')
        meta=pathlib.Path(str(archive)+'.sha256.json')
        stat=archive.stat()
        if meta.exists():
            self.archive_meta=json.loads(meta.read_text())
            if self.archive_meta['size']!=stat.st_size or self.archive_meta['mtime_ns']!=stat.st_mtime_ns:
                raise RuntimeError('U2 archive changed; regenerate its acquisition hash record')
        else:
            self.archive_meta={'sha256':file_hash(archive),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
            from .common import save
            save(meta,self.archive_meta)
        self.allowed={};self.events=[]
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def fetch(self,path):
        with self.opener.open(self.base+path,timeout=60) as r: return r.read().decode('utf-8')
    def step(self,action):
        started=time.monotonic()
        if action.get('tool')=='search_articles':
            params=urllib.parse.urlencode({'pattern':str(action.get('query','')),'start':0,'pageLength':10,'books.name':self.book,'format':'xml'})
            entries=search_candidates(self.fetch('/search?'+params))
            found=[]
            for title,href in entries[:10]:
                parsed=urllib.parse.urlsplit(href)
                origin=urllib.parse.urlsplit(self.base)
                if (parsed.netloc and (parsed.scheme,parsed.netloc)!=(origin.scheme,origin.netloc)) or (parsed.scheme and not parsed.netloc) or self.book not in urllib.parse.unquote(parsed.path).split('/'):
                    raise RuntimeError('Kiwix candidate is outside the configured snapshot')
                href=urllib.parse.urlunsplit(('','',parsed.path,parsed.query,parsed.fragment))
                self.allowed[href]=title
                found.append({'title':title,'href':href,'book_name':self.book})
            result={'ok':True,'candidates':found}
        elif action.get('tool')=='read_article':
            href=action.get('href')
            if href not in self.allowed:
                return {'ok':False,'error':'href must come from this episode search in configured book'}
            from markdownify import markdownify
            from rank_bm25 import BM25Plus
            text=markdownify(self.fetch(href))
            # Reuse pinned character-chunking function without importing live/API adapters.
            # Chunk boundaries prefer paragraphs and sentences, with a hard 1024-char maximum.
            def chunks(s,seps=('\n\n','\n','. ',', ',' ')):
                if len(s)<=1024:return [s] if s else []
                if not seps:return [s[i:i+1024] for i in range(0,len(s),1024)]
                out=[]
                for piece in s.split(seps[0]):
                    piece+=seps[0]
                    if len(piece)>1024:out.extend(chunks(piece,seps[1:]))
                    elif out and len(out[-1])+len(piece)<=1024:out[-1]+=piece
                    else:out.append(piece)
                return out
            pieces=chunks(text)
            tokens=[normalize(x).split(' ') or [''] for x in pieces]
            scores=BM25Plus(tokens).get_scores(normalize(str(action.get('query',''))).split(' ')) if pieces else []
            selected=sorted(range(len(pieces)),key=lambda i:(-float(scores[i]),i))[:4]
            returned=[]; left=2048
            for i in selected:
                clip,cut=self.model.clip(pieces[i],left)
                left-=len(self.model.tokens(clip))
                returned.append({'chunk_index':i,'content':clip,'truncated':cut,'article_href':href,'content_sha256':digest(text.encode()),'archive_sha256':self.archive_meta['sha256'],'book_name':self.book})
                if left<=0:break
            result={'ok':True,'chunks':returned}
        else:return {'ok':False,'error':'unknown retrieval tool'}
        self.events.append({'action':action,'duration_seconds':time.monotonic()-started})
        return result

FACT_SYSTEM='You are comparing a submitted answer to an expert answer on a given question.'
def judge_messages(question,reference,answer):
    # Factual A-F protocol from pinned eval/llm.py, adapted only to local non-thinking generation.
    if isinstance(reference,(list,dict)): reference=json.dumps(reference,ensure_ascii=False)
    return [{'role':'system','content':FACT_SYSTEM},{'role':'user','content':f'[Question]: {question}\n[Expert]: {reference}\n[Submission]: {answer}\nCompare factual content, ignoring style, grammar and punctuation. A: submission is a consistent subset. B: consistent superset. C: same factual details. D: disagreement. E: differences do not matter for factuality. F: submission does not answer or is invalid. Briefly explain, then put exactly one label A, B, C, D, E, or F on its own final line. Repeat that letter alone on a new line.'}]

def judge(model,sample,prediction,records,episode):
    from .ledger import Ledger
    messages=judge_messages(sample['question'],sample['answer'],prediction)
    if int(model.prepare(messages).shape[-1])+1>8192:
        return {'score_validity':'technical_missing','failure_reason':'judge_full_question_reference_context_limit'}
    # Evaluation budget is separate and never charged back to the agent.
    ledger=Ledger(17000,{'authorization':'global_pool'},records,episode,lambda:{},scope='judge')
    for attempt in range(2):
        text,_=model.call(messages,'root',ledger,'judge',records,episode,'judge',256)
        labels=re.findall(r'^\s*([A-F])\s*$',text,re.M)
        records.add('judge_outputs',episode_id=episode,judge_attempt=attempt,raw_output=text,judge_config_sha256=digest(messages),model_revision=model.cfg['revision'])
        if labels:
            label=labels[-1]
            return {'score_validity':'valid','judge_label':label,'main_score':int(label in ['B','C','E']),'judge_raw':text,'judge_tokens':ledger.used,'judge_config_sha256':digest(messages)}
    return {'score_validity':'technical_missing','failure_reason':'judge_label_parse_failed','judge_raw':text,'judge_tokens':ledger.used}
