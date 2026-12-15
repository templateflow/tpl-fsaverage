"""Write the right-hemisphere Schaefer2018 Kong2022 17-network 1000-parcel labels from CBIG's file.

CBIG replaced rh.Schaefer2018_1000Parcels_Kong2022_17Networks_order.annot on 2023-02-23
(commit c874d05, v0.26.0-Yan2023_homotopic); the 2024 GIFTI had been converted from the
earlier file (commit eca7bc9, 2022-01-17). The annotation to convert is the file at
https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/
stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/
fsaverage/label/rh.Schaefer2018_1000Parcels_Kong2022_17Networks_order.annot
(git blob 4ca1784b463fbedb91576958fef67b66a55f61e1). The conversion is the one of the other
Schaefer2018 files: mris_convert --annot on fsaverage's rh.white (FreeSurfer 7.2.0 gives
the 2024 file from the earlier annotation, all but the Date field).

Usage: FREESURFER_HOME=/path/to/freesurfer-7.2.0 python schaefer_kong2022_rh1000.py ANNOT OUT_DIR
"""

import hashlib
import os
import subprocess as sp
import sys
from pathlib import Path

BLOB = '4ca1784b463fbedb91576958fef67b66a55f61e1'
FS_HOME = Path(os.environ['FREESURFER_HOME'])
annot, out_dir = Path(sys.argv[1]), Path(sys.argv[2])

data = annot.read_bytes()
blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
if blob != BLOB:
    raise SystemExit(f'{annot}: git blob {blob}, expected {BLOB}')

version = sp.run(['mris_convert', '--version'], capture_output=True, text=True, check=True)
if '7.2.0' not in version.stdout:
    raise SystemExit(f'mris_convert of FreeSurfer 7.2.0 required, found: {version.stdout.strip()}')

out = out_dir.absolute() / (
    'tpl-fsaverage_hemi-R_den-164k_atlas-Schaefer2018_seg-kong17n_scale-1000_dseg.label.gii'
)
sp.run(
    ['mris_convert', '--annot', str(annot.absolute()),
     str(FS_HOME / 'subjects' / 'fsaverage' / 'surf' / 'rh.white'), str(out)],
    check=True,
)
print(out.name)
