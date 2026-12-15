"""Write fsaverage's 164k white and pial surfaces from FreeSurfer 7.2.0.

The four GIFTI files of 2019 were converted from FreeSurfer 6's fsaverage. FreeSurfer 7 moved
vertex 40969 of each of these surfaces; every other vertex and every triangle is the same.
This script converts FreeSurfer 7.2.0's surf/{lh,rh}.{white,pial} with mris_convert, as the
2019 files were made: from a folder where sourcedata/fsaverage points to the fsaverage subject,
so that each file keeps the Name sourcedata/fsaverage/surf/<hemi>.<surface>.

Usage: FREESURFER_HOME=/path/to/freesurfer-7.2.0 python surfaces_fs7.py OUT_DIR
"""

import os
import subprocess as sp
import sys
import tempfile
from pathlib import Path

FS_HOME = Path(os.environ['FREESURFER_HOME'])
OUT = Path(sys.argv[1]).absolute()

version = sp.run(['mris_convert', '--version'], capture_output=True, text=True, check=True)
if '7.2.0' not in version.stdout:
    raise SystemExit(f'mris_convert of FreeSurfer 7.2.0 required, found: {version.stdout.strip()}')

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / 'sourcedata').mkdir()
    (Path(tmp) / 'sourcedata' / 'fsaverage').symlink_to(FS_HOME / 'subjects' / 'fsaverage')
    for fs_hemi, hemi in (('lh', 'L'), ('rh', 'R')):
        for surface in ('white', 'pial'):
            out = OUT / f'tpl-fsaverage_hemi-{hemi}_den-164k_{surface}.surf.gii'
            sp.run(
                ['mris_convert', f'sourcedata/fsaverage/surf/{fs_hemi}.{surface}', str(out)],
                cwd=tmp,
                check=True,
            )
            print(out.name)
