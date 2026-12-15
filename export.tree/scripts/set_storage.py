"""Copy a gzipped NIfTI-1 image with its voxels stored as TemplateFlow 2.0 stores them.

Discrete segmentations (``*_dseg.nii.gz``) are stored as int16 and masks (``*_mask.nii.gz``)
as uint8, both without scaling (scl_slope and scl_inter 0). The input must hold values that
the new type represents exactly, read without scaling; the script stops otherwise. A T1w
average (``*_T1w.nii.gz``) is stored as int16 with scl_slope = max / 32767, the largest
value above 0, and scl_inter 0, so that each value rounds to a multiple of the slope; the
script stops if a value would round below -32768. Nothing else changes: the header keeps
every other field (grid, codes, description) and any extension, and the voxels keep their
order. Only the datatype and bitpix fields, the two scaling fields and the voxel bytes differ.

Usage: python set_storage.py IN_FILE OUT_FILE
"""

import gzip
import math
import struct
import sys

import numpy as np

TYPES = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}

src, out = sys.argv[1:3]
scaled = False
if src.endswith('_dseg.nii.gz'):
    datatype, bitpix, code = 4, 16, 'i2'
elif src.endswith('_mask.nii.gz'):
    datatype, bitpix, code = 2, 8, 'u1'
elif src.endswith('_T1w.nii.gz'):
    datatype, bitpix, code, scaled = 4, 16, 'i2', True
else:
    raise SystemExit(f'{src}: neither a dseg, a mask nor a T1w image')

with gzip.open(src, 'rb') as f:
    raw = f.read()
order = next((o for o in '<>' if struct.unpack(f'{o}i', raw[:4])[0] == 348), None)
if order is None or raw[344:348] != b'n+1\0':
    raise SystemExit(f'{src}: not a single-file NIfTI-1 image')

dim = struct.unpack(f'{order}8h', raw[40:56])
old_type, = struct.unpack(f'{order}h', raw[70:72])
vox_offset = int(struct.unpack(f'{order}f', raw[108:112])[0])
slope, inter = struct.unpack(f'{order}ff', raw[112:120])
if not ((slope in (0.0, 1.0) or math.isnan(slope)) and (inter == 0.0 or math.isnan(inter))):
    raise SystemExit(f'{src}: stored with scaling (slope {slope}, inter {inter}); re-export instead')

count = math.prod(dim[1:dim[0] + 1])
old = np.dtype(order + TYPES[old_type])
end = vox_offset + count * old.itemsize
if len(raw) != end:
    raise SystemExit(f'{src}: {len(raw) - end} bytes after the voxel data')
data = np.frombuffer(raw, dtype=old, count=count, offset=vox_offset)
if scaled:
    values = data.astype('f8')
    if not np.all(np.isfinite(values)):
        raise SystemExit(f'{src}: values that are not finite')
    # The header holds the slope as float32: round with that value
    new_slope = float(np.float32(values[values > 0].max() / 32767))
    stored = np.round(values / new_slope)
    if stored.min() < -32768 or stored.max() > 32767:
        raise SystemExit(f'{src}: values outside int16 times {new_slope}')
    new = stored.astype(order + code)
    scaling = (new_slope, 0.0)
else:
    new = data.astype(order + code)
    if not np.array_equal(new.astype('f8'), data.astype('f8')):
        raise SystemExit(f'{src}: values that {np.dtype(code).name} does not hold')
    scaling = (0.0, 0.0)

header = bytearray(raw[:vox_offset])
header[70:74] = struct.pack(f'{order}hh', datatype, bitpix)
header[112:120] = struct.pack(f'{order}ff', *scaling)
with open(out, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
    g.write(bytes(header) + new.tobytes())
