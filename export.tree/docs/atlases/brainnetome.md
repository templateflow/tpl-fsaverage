# brainnetome: the cortical parcellation of the Human Brainnetome Atlas

The Human Brainnetome Atlas (Fan et al., 2016) divides the brain into 246 subregions, 210 cortical
and 36 subcortical, by their connectivity: its authors subdivided the gyral regions of the
Desikan-Killiany atlas with the anatomical connections of 40 adults of the Human Connectome Project,
measured by diffusion MRI tractography. TemplateFlow holds its cortical part on the 164k mesh of
fsaverage, 105 regions per hemisphere.

## Methods

The 40 participants were healthy, unrelated adults (22 to 35 years, 17 men) of the Q3 release of
the Human Connectome Project, scanned on a 3 T Siemens Skyra with a 32-channel head coil. The T1
image of each was parcellated into the 34 cortical regions per hemisphere and the 14 subcortical
regions of the Desikan-Killiany atlas (Desikan et al., 2006); the authors combined regions
"representing (arbitrary) subdivisions of a larger gyrus as well as those whose boundaries are
determined by sulci that are highly variable", and the basal ganglia into one region. These seed
regions were taken to the MNI152 space, averaged over the participants and binarized at 25%, then
brought back to the diffusion space of each participant and corrected by hand, where necessary,
following the Desikan-Killiany protocol.

From each voxel of a seed region, probabilistic tractography (FSL's BEDPOSTX and 5000 streamlines
per voxel) gave a whole-brain connectivity profile. The cross-correlation of the profiles of the
voxels of a region was divided by spectral clustering into 2 to 12 clusters, in each participant
and then at the group level, and a maximum probability map over the participants was made for each
number of clusters. The number of subregions of each region was chosen by the reproducibility of the
parcellation between random halves of the participants (Cramer's V, 100 random splits) and by the
consistency of the topological arrangement of the subregions between the two hemispheres. The
final atlas is a maximum probability map of the 246 subregions in MNI space. The authors also
mapped the structural and resting-state functional connectivity of each subregion and its
functions, from the BrainMap database.

## Evaluation

The authors report the parcellation of each region, with its split-half reproducibility, and its
repeatability in an independent group of 40 right-handed adults (17 to 20 years, scanned on a 3.0 T
GE scanner), in the supplementary figures of Fan et al. (2016).

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-brainnetome_den-164k_dseg.label.gii` (2 files): the cortical
  regions on the 163,842 vertices of each hemisphere of fsaverage, as GIFTI label files (int32, one
  data array) with 106 keys. Keys 1 to 105 are the regions, with the same names and colours in both
  hemispheres, lower-case forms of the labels of Fan et al. (2016), without the hemisphere (e.g.
  `a8vl` for A8vl, `did` for area dId, `a9/46d`). Key 0, "unknown", transparent black, labels
  14,808 left and 14,703 right vertices: all the vertices outside FreeSurfer's `?h.cortex.label` of
  fsaverage and 921 left and 787 right vertices inside it. Until December 2026, key 0 of the left
  file was "ctx-lh-unknown", (250, 250, 250); TemplateFlow then gave it the right file's entry
  (`scripts/brainnetome_key0.py`, which changes the label table only), so that both files have the
  same label table.
- `tpl-fsaverage_atlas-brainnetome_dseg.tsv`: index, name and colour of the 106 keys, one table for
  both files.
- `tpl-fsaverage_atlas-brainnetome_dseg.json` (the sidecar, empty in TemplateFlow 2.0),
  `atlas-brainnetome_description.json` and the row `atlas-brainnetome` of
  `tpl-fsaverage_atlases.tsv`: name ("Brainnetome cortical parcellation"), license, authors and
  references.

TemplateFlow added the files on 2024-03-14 (commit 340a750 of templateflow/tpl-fsaverage, "add
brainnetome annots"). No record says from which file or how they were made. The Brainnetome Center
distributes the atlas for FreeSurfer (https://atlas.brainnetome.org/download.html) as
`BN_Atlas_freesurfer.zip`, which its NITRC project (https://www.nitrc.org/projects/bn_atlas) lists
as "Brainnetome Atlas in Freesurfer and Workbench" (posted on 2017-03-05), and as the FreeSurfer
atlases `lh.BN_Atlas.gcs` and `rh.BN_Atlas.gcs`. Its download page asks visitors to read a legal
agreement first, and TemplateFlow's files were not compared with these downloads.

TemplateFlow 2.0 rebuilt the table from the label tables of the GIFTI files (the migration's table
source `fsaverage-GIFTI`). The table of TemplateFlow 1.x, with the same name, had rows for both
hemispheres, and its `index` was the annotation value (the colour coded as R + 256 G + 65536 B), not
the key of the GIFTI files.

The Brainnetome Center also distributes the volumetric atlas (subcortical regions included), its
probability maps and connectivity maps, which TemplateFlow does not hold for this template.

## License

Brainnetome Atlas terms (`LicenseRef-Brainnetome`): the legal agreement of the download page
(https://atlas.brainnetome.org/download.html) says: "The information, images and data on this
website are the property of the Brainetome Center. Our center is willing to make this information
available to researchers, scientists and others at colleges, universities, not-for-profit
foundations and other similar institutions free of charge, subject to proper attribution and an
agreement to share alike, for use for non-commercial purposes. Brainetome Center will consider
granting a license to individuals and entities that wish to use the information, images and data for
commercial purposes." Use is thus limited to non-commercial purposes and to users at colleges,
universities, not-for-profit foundations and similar institutions. The text is in the template's
`docs/licenses/LicenseRef-Brainnetome.txt`.

## References

- Desikan RS, Ségonne F, Fischl B, Quinn BT, Dickerson BC, Blacker D, Buckner RL, Dale AM, Maguire
  RP, Hyman BT, Albert MS, Killiany RJ (2006). An automated labeling system for subdividing the
  human cerebral cortex on MRI scans into gyral based regions of interest. NeuroImage 31(3):968-980.
  https://doi.org/10.1016/j.neuroimage.2006.01.021
- Fan L, Li H, Zhuo J, Zhang Y, Wang J, Chen L, Yang Z, Chu C, Xie S, Laird AR, Fox PT, Eickhoff SB,
  Yu C, Jiang T (2016). The Human Brainnetome Atlas: A New Brain Atlas Based on Connectional
  Architecture. Cereb Cortex 26(8):3508-3526. https://doi.org/10.1093/cercor/bhw157
