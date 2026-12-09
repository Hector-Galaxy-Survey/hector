"""
Scan blue-arm fcal.fits files (ccd_1 = AAOmega, ccd_3 = Spector) under one or
more runs and compute the SS edge metrics from the stored PSF fit, with S/N,
FWHM and beta.  Needs only those files, so many runs can be checked without
downloading the full reduction:

    rclone copy <remote>/<run>/reduced <run_dir>/reduced \\
        --include "/2*/*/*_F*/main/ccd_[13]/*fcal.fits"

Read-only.  Usage:
    python ss_edge_scan.py <run_dir> [<run_dir> ...] [--out ss_edge_scan.csv]
"""

import argparse
import glob
import os
import warnings

import pandas as pd
import astropy.io.fits as pf

from ss_metrics_existing import frame_metrics

warnings.simplefilter('ignore')

KEYS = ['SNR', 'FWHM', 'BETA', 'GOODPSF', 'PROBENUM', 'STDNAME',
        'XCENREF', 'YCENREF']


def scan(run_dir):
    pattern = os.path.join(run_dir, 'reduced', '*', '*', '*', 'main',
                           'ccd_[13]', '*fcal.fits')
    rows = []
    for path in sorted(glob.glob(pattern)):
        parts = path.split(os.sep)
        rec = dict(run=os.path.basename(run_dir.rstrip('/')), date=parts[-6],
                   field_id=parts[-4], fileroot=os.path.basename(path)[:10],
                   spectrograph='AAOmega' if parts[-2] == 'ccd_1'
                   else 'Spector')
        try:
            h0 = pf.getheader(path)
            if h0.get('MNGRSPMS') or h0.get('NDFCLASS') != 'MFOBJECT':
                continue
            fc = pf.getheader(path, 'FLUX_CALIBRATION')
            rec.update({k: fc.get(k) for k in KEYS}, EXPOSED=h0.get('EXPOSED'))
            rec.update(frame_metrics(path))
        except KeyError as e:
            rec['error'] = 'missing %s' % e
        rows.append(rec)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run_dirs', nargs='+')
    parser.add_argument('--out', default='ss_edge_scan.csv')
    args = parser.parse_args(argv)
    df = pd.DataFrame([r for d in args.run_dirs for r in scan(d)])
    df.to_csv(args.out, index=False)
    print('wrote %d rows to %s' % (len(df), args.out))
    if 'SSEDGE' in df:
        print(df.groupby(['run', 'spectrograph'])['SSEDGE']
              .describe()[['count', 'min', '50%']].round(2).to_string())


if __name__ == '__main__':
    main()
