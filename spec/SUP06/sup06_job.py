"""Foreground manager lifecycle wrapper; no CUDA device selection or implicit formal run."""
import argparse, os, pathlib, subprocess, sys
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='4'
p=argparse.ArgumentParser(); p.add_argument('--resource-root',required=True); p.add_argument('--run',required=True); p.add_argument('--phase',choices=['validation','formal'],required=True); p.add_argument('--attempt',default='attempt-0001'); p.add_argument('--parent-attempt'); a=p.parse_args()
cmd=[sys.executable,str(pathlib.Path(__file__).with_name('sup06.py')),'--resource-root',a.resource_root,'run','--run',a.run,'--phase',a.phase,'--attempt',a.attempt]
if a.parent_attempt: cmd+=['--parent-attempt',a.parent_attempt]
subprocess.run(cmd,check=True)
