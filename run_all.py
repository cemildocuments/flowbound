"""Reproduce the baseline forest grid and hardware-dependent measurements."""
import os,sys,subprocess,time,json,argparse
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true',help='Run input preparation and independent verifier checks.');p.add_argument('--skip-replay',action='store_true',help='Reuse the recorded loopback timings while regenerating numerical experiments.');a=p.parse_args()
 os.chdir(Path(__file__).resolve().parent);os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
 stages=['fetch_data.py','prepare.py','tests/test_exact.py','tests/test_intervals.py']
 if not a.quick:stages+=['run_experiments.py','run_baselines.py','run_extended.py']
 begin=time.perf_counter()
 for stage in stages:print('\nRunning',stage,flush=True);subprocess.run([sys.executable,stage],check=True)
 if not a.quick:
  if a.skip_replay:
   import shutil
   shutil.copyfile('recorded_results/replay.json','results/replay.json')
  else:subprocess.run([sys.executable,'run_replay.py'],check=True)
  for stage in ['analyze.py','verify_results.py']:subprocess.run([sys.executable,stage],check=True)
 print('Completed in',round(time.perf_counter()-begin,2),'seconds.')
if __name__=='__main__':main()
