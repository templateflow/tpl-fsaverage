"""Give key 0 of the left brainnetome label table the entry of the right one.

tpl-fsaverage_hemi-L_den-164k_atlas-brainnetome_dseg.label.gii names key 0
"ctx-lh-unknown", with colour (0.980392, 0.980392, 0.980392) and alpha 1, while the right
hemisphere's file names it "unknown", transparent (0, 0, 0, 0). Keys 1 to 105 are the same in
both files. With the right file's entry in both, one label table describes both hemispheres.

Only the text of that label entry changes; the data arrays are copied as they are.

Usage: python brainnetome_key0.py IN_FILE OUT_FILE
"""

import sys
from pathlib import Path

OLD = (
    '<Label Key="0" Red="0.980392" Green="0.980392" Blue="0.980392" Alpha="1">'
    '<![CDATA[ctx-lh-unknown]]></Label>'
)
NEW = '<Label Key="0" Red="0" Green="0" Blue="0" Alpha="0"><![CDATA[unknown]]></Label>'

src, out = sys.argv[1:3]
if not Path(out).name.startswith('tpl-fsaverage_hemi-L_den-164k_atlas-brainnetome_dseg.'):
    raise SystemExit(f'{out}: only the left brainnetome file changes')
text = Path(src).read_text(encoding='utf-8')
if text.count(OLD) != 1:
    raise SystemExit(f'{src}: the key 0 entry "ctx-lh-unknown" not found once')
Path(out).write_text(text.replace(OLD, NEW), encoding='utf-8')
