"""Representative development-only paths, sharing one read-only model replica.

This is platform implementation evidence, not the 37-question pilot or a paper unit.
"""
import argparse
import json
from types import SimpleNamespace
from .common import CODE, ROOT
from .model import LocalModel
from .experiment import run

def main():
    p=argparse.ArgumentParser();p.add_argument('--path',choices=['direct','remaining'],required=True)
    p.add_argument('--recovery-of');p.add_argument('--attempt-id',type=int,default=1)
    args=p.parse_args()
    cfg=json.loads((CODE/'configs/design-D1.1.json').read_text())
    model=LocalModel(ROOT/'models/Qwen3-8B',cfg['model'])
    specs=[('U1','S','none',16384)] if args.path=='direct' else [
        ('U1','L,D,P,E,A','none',32768),
        ('U3','A,A-no-return,A-no-reserve,A-uniform','none',32768),
        ('U4','S,L,D,P,E,A','none',16384),
        ('U4','P,E,A','reverse_exchangeable_siblings',16384),
        ('U4','A','weight_noise_odd_0.5_even_2',16384),
        ('U2','S','none',16384)]
    statuses=[]
    for unit,methods,perturbation,budget in specs:
        a=SimpleNamespace(unit=unit,phase='smoke',design='D1.1',model_path=str(ROOT/'models/Qwen3-8B'),methods=methods,budget=budget,perturbations=perturbation,samples=1,sample_id=None,output_parent=None,recovery_of=args.recovery_of,attempt_id=args.attempt_id)
        statuses.append({'unit':unit,'methods':methods,'perturbation':perturbation,'exit_code':run(a,model)})
    print(json.dumps({'platform_smoke_statuses':statuses}),flush=True)
    return 0 if all(s['exit_code']==0 for s in statuses) else 2

if __name__=='__main__':raise SystemExit(main())
