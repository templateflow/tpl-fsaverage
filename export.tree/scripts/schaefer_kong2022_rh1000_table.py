"""Write the right-hemisphere rows of the 1.x Schaefer2018 Kong2022 1000-parcel table from CBIG's file.

tpl-fsaverage_atlas-Schaefer2018_seg-kong17n_scale-1000_dseg.tsv lists both hemispheres, one row per
entry of each annotation's colour table, in its order: index is the annotation value
(red + green * 256 + blue * 65536), hemi L or R, the name, and the colour as #rrggbbff. Its right
rows came from the annotation that CBIG replaced on 2023-02-23 (see schaefer_kong2022_rh1000.py);
this script writes them again from the current one (git blob 4ca1784b), the annotation of the
refreshed GIFTI file, and keeps the header and the left rows as they are.

Usage: python schaefer_kong2022_rh1000_table.py ANNOT TABLE [--blob SHA1]
"""

import hashlib
import sys
from pathlib import Path

import nibabel as nb

BLOB = '4ca1784b463fbedb91576958fef67b66a55f61e1'
annot, table = Path(sys.argv[1]), Path(sys.argv[2])
expected = sys.argv[sys.argv.index('--blob') + 1] if '--blob' in sys.argv else BLOB

data = annot.read_bytes()
blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
if blob != expected:
    raise SystemExit(f'{annot}: git blob {blob}, expected {expected}')

_, ctab, names = nb.freesurfer.read_annot(str(annot))
right = []
for (r, g, b, _t, value), name in zip(ctab.tolist(), names):
    name = name.decode() if isinstance(name, bytes) else name
    if value != r + g * 256 + b * 65536:
        raise SystemExit(f'{name}: annotation value {value} is not its colour')
    right.append(f'{value}\tR\t{name}\t#{r:02x}{g:02x}{b:02x}ff')

lines = table.read_text().split('\n')
header, rows, tail = lines[0], [x for x in lines[1:] if x], lines[-1]
if tail:
    raise SystemExit(f'{table}: no newline at the end')
left = [x for x in rows if x.split('\t')[1] == 'L']
if len(left) + len(right) != len(rows) or rows[: len(left)] != left:
    raise SystemExit(f'{table}: expected the left rows first, then {len(right)} right rows')
table.write_text('\n'.join([header] + left + right) + '\n')
print(table.name, len(right), 'right rows')
