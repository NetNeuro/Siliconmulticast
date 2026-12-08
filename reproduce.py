"""Regenerate the independent checks described in README.md."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent

def run(*args, env=None):
    print('Running:', ' '.join(map(str,args)),flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,check=True)

def main():
    for name in ['IME_A4_2015_02.zip','A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3.zip']:
        if not (ROOT/'data/raw'/name).is_file():raise SystemExit(f'Missing data/raw/{name}; this check is offline and will not download it.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    (ROOT/'results').mkdir(exist_ok=True)
    run('src/prepare_data.py',env=env)
    run('src/reconstruct_frontier.py',env=env)
    run('src/reconstruct_policies.py',env=env)
    for width,crossing,tag in [('0','interpolated','center'),('5','interpolated','width5'),('10','inner','inner'),('10','outer','outer'),('15','interpolated','width15')]:
        run('src/reconstruct_frontier.py','--a4-width',width,'--crossing',crossing,'--tag',tag,env=env)
    run('src/verify_reconstruction.py',env=env)
    run('src/analyze.py',env=env)
    run('src/frontier.py',env=env)
    run('src/pilot.py',env=env)
    run('src/reconstruct_uncertainty.py',env=env)
    run('src/verify_extended.py',env=env)
    run('src/plot_checks.py',env=env)
    run('src/extended_reconstruction.py',env=env)
    run('src/publication_figures.py',env=env)
    print('The numerical spot checks completed. Figures 5 and 8 and the reported reconstructed intervals have been regenerated; remaining original figure panels have not been regenerated.')

if __name__=='__main__':main()
