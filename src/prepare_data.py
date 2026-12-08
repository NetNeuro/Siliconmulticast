"""Create common-grid analysis-band files from the original A4 and A1 archives."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile
from urllib.request import urlopen
import shutil

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
REV = 'b96e26205358fef3215b9ea7316120d2fc388595'
SOURCES = {
    'IME_A4_2015_02.zip': '6a62e12e804f13de28a0c2f504242f2376b91cb838bf1855d8ae2768f3c0de47',
    'A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3.zip': 'fea99e2229aeb8098e0c83c9f65bcdcc442732cb18fe3dcfb972cc73eea133da',
}

PACKAGED = {'A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3.zip': 'fea99e2229aeb8098e0c83c9f65bcdcc442732cb18fe3dcfb972cc73eea133da', 'IME_A4_2015_02.zip': '0cbebe9e00f84902e23c74730823791c805a3d92b47ffefca374087cb0211b07'}

def prepare(archive_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, powers = [], []
    for name, expected in SOURCES.items():
        path = archive_dir / name
        if not path.exists():
            url = f'https://media.githubusercontent.com/media/lukasc-ubc/SiP-variability/{REV}/datasets/{name}'
            with urlopen(url,timeout=180) as source, path.open('wb') as dst:
                shutil.copyfileobj(source, dst)
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest() in (expected, PACKAGED[name])
        with ZipFile(path) as z:
            for member in sorted(z.namelist()):
                if member.startswith('__MACOSX/') or not member.endswith('.mat'):
                    continue
                d = loadmat(io.BytesIO(z.read(member)), squeeze_me=True, struct_as_record=False)
                if name.startswith('IME'):
                    die = re.search(r'/die(\d+)/',member).group(1)
                    scan = 2 if '/second measurement run/' in member else 1
                    m = d['metadata']
                    x,y = float(m.gds_x_coord),float(m.gds_y_coord)
                    ident = member.rsplit('_',1)[1][:-4]
                    wave, power = d['scandata'].wavelength, d['scandata'].power
                    when = m.time_seconds
                    platform = 'A4'
                else:
                    x,y = map(float,re.search(r'_x([.\d]+)_y([.\d]+)\.mat',member).groups())
                    ident = f'{x:g}_{y:g}'
                    platform,die,scan,when = 'A1','10',1,0.
                    wave, power = d['wavelengths'],d['power_matrix'][:,0]
                w_pm=np.rint(wave*1e12).astype('int64')
                keep=(w_pm>=1520000)&(w_pm<=1570000)&(w_pm % 10 == 0)
                assert np.array_equal(w_pm[keep],np.arange(1520000,1570001,10))
                rows.append([len(rows),platform,die,scan,ident,x,y,when,int(w_pm.min()),int(np.median(np.diff(w_pm))),name,member])
                powers.append(power[keep])
    with (output/'spectra_index.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('row platform die scan site x_um y_um time_seconds scan_start_pm native_step_pm archive member'.split());w.writerows(rows)
    np.savez_compressed(output/'spectra.npz',wavelength_pm=np.arange(1520000,1570001,10),power=np.asarray(powers))
    (output/'provenance.json').write_text(json.dumps({'repository':'https://github.com/lukasc-ubc/SiP-variability','commit':REV,'original_sha256':SOURCES,'packaged_archive_sha256':PACKAGED,'window_nm':[1520,1570],'sampling_pm':10,'power_conversion':'none','A1_port':'power_matrix column 1 (MATLAB)'},indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archives',type=Path,default=ROOT/'data/raw')
    ap.add_argument('--output',type=Path,default=ROOT/'data')
    args=ap.parse_args()
    args.archives.mkdir(parents=True,exist_ok=True)
    prepare(args.archives,args.output)
