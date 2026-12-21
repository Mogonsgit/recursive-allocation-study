"""Merge a unit's disjoint episode shards, preserving full frozen denominators."""
import json
import pathlib
from .common import ROOT,Records,digest,file_hash,new_id,save,version,invalidated_episodes

def merge(paths):
    from .experiment import read_rows,summarize
    paths=[pathlib.Path(p) for p in paths]
    manifests=[json.loads((p/'manifest.json').read_text()) for p in paths]
    base=manifests[0]
    fields=['unit_id','phase','design_version','design_config_sha256','actual_version','model','data','configurations','formal_M','pilot_n','all_selected_sample_ids','worker_count']
    if any(any(m.get(k)!=base.get(k) for k in fields) for m in manifests[1:]):
        raise ValueError('shards must share unit, phase, exact generation version/config/backend/model/data and frozen matrix')
    backend=lambda m:{k:m.get('environment',{}).get(k) for k in ['python','torch','transformers','numpy']}
    if any(backend(m)!=backend(base) for m in manifests[1:]):raise ValueError('shard numeric backends differ')
    if len({m['worker_index'] for m in manifests})!=len(manifests):raise ValueError('duplicate worker index; choose explicit recovery attempts')
    assigned=[s for m in manifests for s in m['selected_sample_ids']]
    if len(assigned)!=len(set(assigned)):raise ValueError('overlapping shard sample IDs')
    if not set(assigned)<=set(base['all_selected_sample_ids']):raise ValueError('shard contains an unexpected sample')
    # Missing or unscored episodes are preserved as missing, not a prerequisite gate.
    seen=set()
    for path in paths:
        for ep in read_rows(path/'episodes.jsonl'):
            key=(ep['sample_id'],digest(ep['experiment_config']))
            if key in seen:raise ValueError('duplicate episode comparison; refusing best-attempt selection')
            seen.add(key)
    run_id=new_id();dest=ROOT/'runs'/base['unit_id']/run_id
    rec=Records(dest,{'unit_id':base['unit_id'],'run_id':run_id,'actual_version':base['actual_version'],'aggregation_version':version(),'design_version':base['design_version'],'design_config_sha256':base['design_config_sha256']})
    manifest={**base,'run_id':run_id,'worker_count':1,'worker_index':0,'samples_per_configuration':len(base['all_selected_sample_ids']),'selected_sample_ids':base['all_selected_sample_ids'],'aggregation_version':version(),'status':'merged','source_shards':[{'directory':str(p),'run_id':m['run_id'],'worker_index':m['worker_index'],'manifest_sha256':file_hash(p/'manifest.json')} for p,m in zip(paths,manifests)]}
    save(dest/'manifest.json',manifest)
    invalid=set().union(*(invalidated_episodes(p) for p in paths))
    if invalid:save(dest/'invalidations/inherited-source-reviews.json',{'episode_ids':sorted(invalid),'reason':'Inherited local source-run validity reviews; original predictions retained.'})
    for path,m in zip(paths,manifests):
        for name in ['episodes','calls','budget_events','scores','tool_events','node_results','judge_outputs','failures']:
            for row in read_rows(path/(name+'.jsonl')):
                source_id=row.get('record_id')
                clean={k:v for k,v in row.items() if k not in ['run_id','record_id','actual_version','unit_id','timestamp']}
                rec.add(name,**clean,generation_run_id=m['run_id'],source_record_id=source_id)
    summary=summarize(dest)
    return {'run_id':run_id,'directory':str(dest),'status':summary['status'],'source_shards':manifest['source_shards']}
