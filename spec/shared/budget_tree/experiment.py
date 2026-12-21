import argparse
import csv
import json
import os
import pathlib
import time
import traceback
from .common import CODE, ROOT, Records, digest, file_hash, new_id, now, save, version, invalidated_episodes
from .data import Craft, load_fanout, materialize_synthetic
from .runner import AgentRunner

def matrix(unit,cfg,phase,methods=None,budget=None,perturbations=None):
    u=cfg['units'][unit]
    if phase=='smoke':
        return [{'method_id':m,'budget':budget or 16384,'perturbation':p} for m in (methods or (['A'] if unit=='U3' else ['S'])) for p in (perturbations or ['none'])]
    out=[{'method_id':m,'budget':b,'perturbation':'none'} for m in u['methods'] for b in u[phase+'_budgets']]
    if unit=='U4':
        out += [{'method_id':m,'budget':16384,'perturbation':'reverse_exchangeable_siblings'} for m in ['P','E','A']]
        out += [{'method_id':'A','budget':16384,'perturbation':'weight_noise_odd_0.5_even_2'}]
    return out

def read_rows(path):
    return [json.loads(s) for s in pathlib.Path(path).read_text(encoding='utf-8').splitlines() if s.strip()] if pathlib.Path(path).exists() else []

def summarize(run_dir,output_dir=None,scores_file=None):
    run_dir=pathlib.Path(run_dir)
    manifest=json.loads((run_dir/'manifest.json').read_text())
    episodes=read_rows(run_dir/'episodes.jsonl')
    scores={s['episode_id']:s for s in read_rows(scores_file or run_dir/'scores.jsonl')}
    destination=pathlib.Path(output_dir) if output_dir else run_dir
    destination.mkdir(parents=True,exist_ok=True)
    calls=read_rows(run_dir/'calls.jsonl')
    invalid=invalidated_episodes(run_dir)
    configs=[]
    for config in manifest['configurations']:
        rows=[r for r in episodes if r['experiment_config']==config]
        valid=[r for r in rows if r['episode_id'] not in invalid and r['validity']=='valid' and scores.get(r['episode_id'],{}).get('score_validity')=='valid']
        successes=sum(scores[r['episode_id']]['main_score'] for r in valid)
        local_expected=manifest['samples_per_configuration']
        expected=len(manifest.get('all_selected_sample_ids',manifest['selected_sample_ids']))
        missing=local_expected-len(valid)
        unassigned=expected-local_expected
        ep_ids={r['episode_id'] for r in rows}
        from .analysis import cost_role
        parents={row['episode_id']:{n['parent_id'] for n in row.get('tree',[]) if n['parent_id'] is not None} for row in rows}
        role_cost={role:sum(c['input_tokens']+(c.get('output_tokens') or 0) for c in calls if c['episode_id'] in ep_ids and cost_role(c,parents[c['episode_id']])==role and c.get('status')=='completed') for role in ['management','execution','mixed','judge']}
        configs.append({**config,'expected_count':expected,'assigned_count':local_expected,'not_assigned_to_this_shard':unassigned,'valid_count':len(valid),'technical_missing_count':missing,'successes':successes,'success_rate':successes/expected if missing==0 and unassigned==0 else None,'success_rate_lower':successes/expected,'success_rate_upper':(successes+missing+unassigned)/expected,'mean_actual_agent_tokens':sum(r.get('actual_tokens',0) for r in valid)/len(valid) if valid else None,'management_tokens':role_cost['management'],'execution_tokens':role_cost['execution'],'mixed_tokens':role_cost['mixed'],'judge_tokens':role_cost['judge']})
    result={'unit_id':manifest['unit_id'],'run_id':manifest['run_id'],'analysis_output_id':destination.name,'source_run_id':manifest['run_id'],'cost_role_rule':'visible-response-keys-v2-single-retrieval-tool; raw requested role is not automatically mixed','phase':manifest['phase'],'actual_version':manifest['actual_version'],'formal_M':manifest['formal_M'],'pilot_n':manifest['pilot_n'],'status':'completed' if all(c['technical_missing_count']==0 for c in configs) else 'incomplete','configurations':configs,'created_at':now()}
    from .analysis import paired
    if manifest.get('worker_count',1)>1:
        result['status']='shard_complete' if result['status']=='completed' else 'incomplete_shard'
        result['paired_comparisons']=[]
    else:result['paired_comparisons']=paired(manifest,[e for e in episodes if e['episode_id'] not in invalid],scores)
    result['invalidated_episode_ids']=sorted(invalid)
    result['analysis_version']=version()
    save(destination/'summary.json',result)
    if configs:
        with open(destination/'analysis.csv','w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(configs[0]));writer.writeheader();writer.writerows(configs)
    return result

def rescore(args):
    source=pathlib.Path(args.run_dir)
    manifest=json.loads((source/'manifest.json').read_text())
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    unit=manifest['unit_id'];score_id=new_id()
    dest=ROOT/'rescores'/unit/score_id
    identity={'run_id':score_id,'unit_id':unit,'generation_run_id':manifest['run_id'],'actual_version':version()}
    rec=Records(dest,identity)
    save(dest/'manifest.json',{**identity,'source_run_dir':str(source),'source_manifest_sha256':file_hash(source/'manifest.json'),'source_episode_sha256':file_hash(source/'episodes.jsonl')})
    if unit=='U2':
        from .model import LocalModel
        from .fanout import string_score,judge
        model=LocalModel(args.model_path,cfg['model'])
        samples,_=load_fanout(cfg['fanoutqa'])
        by={s['sample_id']:s for s in samples}
    else:model=None
    original={r['episode_id']:r for r in read_rows(source/'scores.jsonl')}
    invalid=invalidated_episodes(source)
    for row in read_rows(source/'episodes.jsonl'):
        ep=row['episode_id']
        try:
            if row['validity']!='valid' or ep in invalid:raise RuntimeError('generation is technically invalid; rescore cannot fix generation')
            if unit=='U2':
                sample=by[row['sample_id']]
                score={**string_score(sample['answer'],row['prediction']),**judge(model,sample,row['prediction'],rec,ep)}
            else:
                # Environment reward is immutable evidence, never regenerate actions for offline evaluation.
                score={k:v for k,v in original[ep].items() if k not in ['record_id','actual_version','run_id','timestamp']}
            rec.add('scores',episode_id=ep,sample_id=row['sample_id'],generation_version=row['actual_version'],**{k:v for k,v in score.items() if k not in ['episode_id','sample_id']})
        except Exception as e:
            rec.add('scores',episode_id=ep,sample_id=row['sample_id'],score_validity='technical_missing',main_score=None,failure_reason=repr(e))
    result=summarize(source,dest,dest/'scores.jsonl')
    print(json.dumps({'rescore_id':score_id,'directory':str(dest),'status':result['status']}))
    return 0 if result['status'] in ['completed','shard_complete'] else 2

def run(args,model=None):
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    actual=version()
    if args.design!=cfg['design_version']:raise ValueError('only authoritative D1.1 is configured')
    if args.phase!='smoke' and (args.methods or args.budget or args.perturbations or args.sample_id or args.samples!=1):
        raise ValueError('pilot/formal matrix cannot be silently filtered; overrides are smoke-only')
    configs=matrix(args.unit,cfg,args.phase,args.methods.split(',') if args.methods else None,args.budget,args.perturbations.split(',') if args.perturbations else None)
    for c in configs:
        if c['method_id'] not in cfg['units'][args.unit]['methods']:raise ValueError('method not part of this unit')
        if c['perturbation']!='none' and (args.unit!='U4' or c['method_id'] not in (['P','E','A'] if c['perturbation']=='reverse_exchangeable_siblings' else ['A'])):raise ValueError('invalid unit perturbation')
    run_id=new_id()
    run_dir=pathlib.Path(args.output_parent) / run_id if args.output_parent else ROOT/'runs'/args.unit/run_id
    identity={'unit_id':args.unit,'run_id':run_id,'actual_version':actual,'design_version':args.design,'design_config_sha256':file_hash(CODE/'configs/design-D1.1.json')}
    rec=Records(run_dir,identity)
    print(json.dumps({'run_id':run_id,'run_dir':str(run_dir)}),flush=True)
    manifest={**identity,'phase':args.phase,'formal_M':cfg['units'][args.unit]['formal_M'],'pilot_n':cfg['units'][args.unit]['pilot_n'],'configurations':configs,'model':cfg['model'],'command_args':vars(args),'started_at':now(),'status':'preparing','samples_per_configuration':0}
    save(run_dir/'manifest.json',manifest)
    try:
        samples,data_meta=load_fanout(cfg['fanoutqa']) if args.unit=='U2' else materialize_synthetic(args.unit,cfg['units'][args.unit])
        pilot_ids=data_meta.get('pilot_ids',cfg['units'][args.unit].get('pilot_ids',[]))
        if args.phase=='formal': selected=[s for s in samples if s['split']=='test']
        elif args.phase=='pilot':selected=[s for s in samples if s['sample_id'] in pilot_ids]
        else:
            selected=[s for s in samples if s['split']=='dev' and s['sample_id'] not in pilot_ids]
            if args.sample_id:selected=[s for s in selected if s['sample_id']==args.sample_id]
            selected=selected[:args.samples]
        if not selected:raise ValueError('no eligible sample (smoke excludes pilot and formal IDs)')
        all_selected=selected
        worker_count=getattr(args,'worker_count',1);worker_index=getattr(args,'worker_index',0)
        if not 0<=worker_index<worker_count<=3:raise ValueError('invalid worker index/count')
        if args.phase in ['pilot','formal']:
            expected=cfg['units'][args.unit][args.phase+'_runs']
            if len(all_selected)*len(configs)!=expected:raise RuntimeError('matrix count differs from authoritative design')
        selected=all_selected[worker_index::worker_count]
        if not selected:raise ValueError('no work assigned; use fewer workers')
        manifest.update(data=data_meta,all_sample_ids=[s['sample_id'] for s in samples],pilot_ids=pilot_ids,all_selected_sample_ids=[s['sample_id'] for s in all_selected],selected_sample_ids=[s['sample_id'] for s in selected],samples_per_configuration=len(selected),worker_count=worker_count,worker_index=worker_index)
        save(run_dir/'manifest.json',manifest)
        from .model import LocalModel
        acquisition=pathlib.Path(args.model_path)/'acquisition.json'
        if not acquisition.exists() or json.loads(acquisition.read_text()).get('revision')!=cfg['model']['revision']:
            raise RuntimeError('Fixed-revision model acquisition manifest missing or mismatched')
        resource_path=pathlib.Path(args.model_path)/'resource-manifest.json'
        if not resource_path.exists():
            index=json.loads((pathlib.Path(args.model_path)/'model.safetensors.index.json').read_text())
            files=sorted(set(index['weight_map'].values())|{'config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json'})
            save(resource_path,{'revision':cfg['model']['revision'],'files':{n:{'sha256':file_hash(pathlib.Path(args.model_path)/n),'bytes':(pathlib.Path(args.model_path)/n).stat().st_size,'mtime_ns':(pathlib.Path(args.model_path)/n).stat().st_mtime_ns} for n in files}})
        resource=json.loads(resource_path.read_text())
        expected={s['rfilename']:s['lfs']['sha256'] for s in json.loads(acquisition.read_text())['files']}
        for n,meta in resource['files'].items():
            p=pathlib.Path(args.model_path)/n
            if p.stat().st_size!=meta['bytes'] or p.stat().st_mtime_ns!=meta['mtime_ns']:
                raise RuntimeError('Model resource changed since hash record: '+n)
            if n in expected and meta['sha256']!=expected[n]:raise RuntimeError('Fixed model weight hash mismatch: '+n)
        if model is None:model=LocalModel(args.model_path,cfg['model'])
        manifest['model_resource_manifest']=json.loads(resource_path.read_text())
        manifest['environment']={'python':__import__('sys').version,'executable':__import__('sys').executable,'torch':model.torch.__version__,'transformers':__import__('transformers').__version__,'numpy':__import__('numpy').__version__,'visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),'gpu':model.torch.cuda.get_device_name(0)}
        manifest['status']='running'; save(run_dir/'manifest.json',manifest)
        for ci,config in enumerate(configs):
            for sample in selected:
                episode=f'{run_id}-{ci:02d}-{sample["sample_id"]}'
                started=now();t=time.monotonic();runner=None
                row={'episode_id':episode,'sample_id':sample['sample_id'],'split':sample['split'],'stratum':sample['stratum'],'experiment_config':config,'method_id':config['method_id'],'model_revision':cfg['model']['revision'],'sample_sha256':sample['content_sha256'],'original_target':sample.get('question',sample.get('goal')),'attempt_id':getattr(args,'attempt_id',1),'recovery_of':getattr(args,'recovery_of',None),'repeat':1,'started_at':started}
                try:
                    if args.unit=='U2':
                        from .fanout import Kiwix
                        env=Kiwix(cfg['fanoutqa'],model)
                    else:env=Craft(sample)
                    runner=AgentRunner(model,cfg,sample,config['method_id'],config['budget'],config['perturbation'],rec,episode,env)
                    result=runner.run()
                    row.update(result,validity='valid',status='completed',failure_reason=None)
                    rec.add('episodes',**row,ended_at=now(),duration_seconds=time.monotonic()-t)
                    if args.unit=='U2':
                        from .fanout import string_score,judge
                        score={**string_score(sample['answer'],result['prediction']),**judge(model,sample,result['prediction'],rec,episode)}
                    else:
                        incomplete=[k for k,v in env.branch_state().items() if not v]
                        node_goals={n['node_id']:n['goal']['item'] for n in runner.nodes}
                        def contains(product,item):
                            return product==item or any(contains(x,item) for x in env.recipes.get(product,{}) if x in env.recipes)
                        local=any(d['reason']=='subtree_budget' and any(not complete and contains(branch,node_goals.get(d['node'],'')) for branch,complete in d['necessary_state'].items()) for d in runner.ledger.denials)
                        global_starved=any(d['reason']=='global_budget' and not all(d['necessary_state'].values()) for d in runner.ledger.denials)
                        integration_starved=any(all(d['necessary_state'].values()) for d in runner.ledger.denials)
                        score={'main_score':int(env.complete()),'score_validity':'valid','environment_reward':int(env.complete()),'necessary_branch_unfinished_rate':len(incomplete)/len(env.branch_state()),'integration_margin':runner.integration_margin,'failure_category':'success' if env.complete() else 'method_negative','budget_denials':runner.ledger.denials,'starvation_local_necessary_branch':local,'starvation_global_necessary_branch':global_starved,'starvation_integration':integration_starved,'unproposed_necessary_branches':[b for b in incomplete if not any(contains(b,item) for item in node_goals.values())] if args.unit=='U4' else None}
                    rec.add('scores',episode_id=episode,sample_id=sample['sample_id'],experiment_config=config,**score)
                    print(json.dumps({'episode_id':episode,'main_score':score.get('main_score'),'score_validity':score['score_validity'],'agent_tokens':result['actual_tokens']}),flush=True)
                except Exception as e:
                    rec.add('failures',episode_id=episode,sample_id=sample['sample_id'],error=repr(e),traceback=traceback.format_exc())
                    # If scoring failed, retain the already saved actual prediction as unscored, not a regenerated answer.
                    if not any(r['episode_id']==episode for r in read_rows(run_dir/'episodes.jsonl')):
                        rec.add('episodes',**row,prediction=None,validity='technical_missing',status='failed',failure_reason=repr(e),actual_tokens=runner.ledger.used if runner else 0,ended_at=now(),duration_seconds=time.monotonic()-t)
                    rec.add('scores',episode_id=episode,sample_id=sample['sample_id'],experiment_config=config,score_validity='technical_missing',failure_reason=repr(e),main_score=None)
                    print(json.dumps({'episode_id':episode,'technical_failure':repr(e)}),flush=True)
        manifest['status']='finished';manifest['ended_at']=now();save(run_dir/'manifest.json',manifest)
        summary=summarize(run_dir)
        return 0 if summary['status'] in ['completed','shard_complete'] else 2
    except Exception as e:
        manifest.update(status='unavailable',error=repr(e),ended_at=now())
        save(run_dir/'manifest.json',manifest)
        save(run_dir/'unavailable.json',{'error':repr(e),'traceback':traceback.format_exc(),'actual_version':actual})
        print(json.dumps({'run_dir':str(run_dir),'unavailable':repr(e)}),flush=True)
        return 2

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run'); r.add_argument('--unit',choices=['U1','U2','U3','U4'],required=True)
    r.add_argument('--phase',choices=['smoke','pilot','formal'],default='smoke');r.add_argument('--design',default='D1.1')
    r.add_argument('--model-path',default=str(ROOT/'models/Qwen3-8B'))
    r.add_argument('--methods');r.add_argument('--budget',type=int,choices=[8192,16384,32768]);r.add_argument('--perturbations',choices=['none','reverse_exchangeable_siblings','weight_noise_odd_0.5_even_2'])
    r.add_argument('--samples',type=int,choices=[1,2,3],default=1);r.add_argument('--sample-id');r.add_argument('--output-parent')
    r.add_argument('--recovery-of');r.add_argument('--attempt-id',type=int,default=1)
    r.add_argument('--worker-count',type=int,choices=[1,2,3],default=1);r.add_argument('--worker-index',type=int,choices=[0,1,2],default=0)
    a=sub.add_parser('analyze');a.add_argument('--run-dir',required=True)
    a.add_argument('--scores-file')
    s=sub.add_parser('score');s.add_argument('--run-dir',required=True);s.add_argument('--model-path',default=str(ROOT/'models/Qwen3-8B'))
    m=sub.add_parser('merge');m.add_argument('--run-dirs',nargs='+',required=True)
    args=p.parse_args()
    if args.command=='run':return run(args)
    if args.command=='score':return rescore(args)
    if args.command=='merge':
        from .merge import merge
        result=merge(args.run_dirs)
        print(json.dumps(result,ensure_ascii=False));return 0 if result['status']=='completed' else 2
    destination=ROOT/'analyses'/new_id()
    print(json.dumps(summarize(args.run_dir,destination,args.scores_file),ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
