# Schaefer2018 in fsaverage

Schaefer et al. (2018) divided the cerebral cortex into 100 to 1000 parcels from resting-state
functional connectivity and matched each parcel to one of the 7 or 17 networks of Yeo et al. (2011).
The atlas is described in `tf::docs/atlases/Schaefer2018.md`.

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Schaefer2018_seg-{7n,17n,kong17n}_scale-{100,200,300,400,500,600,700,800,900,1000}_den-164k_dseg.label.gii`
  (60 files): the parcellations on the 163,842 vertices of each hemisphere of fsaverage, as GIFTI
  label files (int32, one data array). A file of scale N holds N/2 parcels (keys 1 to N/2) and key
  0, the medial wall, named "Background+FreeSurfer_Defined_Medial_Wall" in `seg-7n` and `seg-17n`
  and "Background" in `seg-kong17n`; key 0 labels the same 13,966 left and 13,957 right vertices in
  every file.
- `tpl-fsaverage_hemi-{L,R}_atlas-Schaefer2018_seg-{7n,17n,kong17n}_scale-{100,200,300,400,500,600,700,800,900,1000}_dseg.tsv`
  (60 files): index, name and colour of the keys of each GIFTI file, one table per hemisphere, since
  the parcel names of the two hemispheres differ (e.g. `7Networks_LH_Vis_1`).
- `tpl-fsaverage_atlas-Schaefer2018_dseg.json`, `atlas-Schaefer2018_description.json` and the row
  `atlas-Schaefer2018` of `tpl-fsaverage_atlases.tsv`: description, name, license, authors,
  references, and the atlas it derives from (`Yeo2011`).

The three values of `seg` are the three versions that CBIG, the authors' laboratory, distributes in
its repository (https://github.com/ThomasYeoLab/CBIG, folder
`stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label/`):
`seg-7n` and `seg-17n` are `{lh,rh}.Schaefer2018_<N>Parcels_7Networks_order.annot` and
`17Networks_order.annot`, matched to the networks of Yeo et al. (2011), and `seg-kong17n` is
`Kong2022_17Networks_order.annot`, the version for which, CBIG's README says, "the Schaefer ROIs
were matched with individual-specific 17-network parcellations from HCP subjects" (Kong et al.,
2021). CBIG's README says that the three versions "have the same ROIs just with different ROI name
and different ROI orderrings"; in TemplateFlow's files too, the three versions of each scale and
hemisphere divide the vertices into the same parcels (checked 2026-12-11). CBIG computed the
parcellations on fsaverage6 and sampled them to fsaverage, and notes that "all labels were created
in freesurfer version 5.3".

TemplateFlow added the files in March 2024 (commits 42d355d, left hemisphere, and 82b8a83, right
hemisphere, of templateflow/tpl-fsaverage); the commit messages credit Yasser Aleman-Gomez's
annotations, and no record says how they were converted. Converting CBIG's annotation of that time
for `seg-kong17n` `scale-1000` of the right hemisphere with `mris_convert --annot` of FreeSurfer
7.2.0, on the `rh.white` surface of fsaverage, gives TemplateFlow's 2024 file but for the date in
its metadata (checked 2026-12-11), so the files were most likely converted that way. Each vertex
holds the index of its label in the annotation's colour table, and 59 of the 60 files equal CBIG's
annotations at commit 634f676 (2026-10-01) in every vertex, name, colour and opacity.

The 60th file,
`tpl-fsaverage_hemi-R_atlas-Schaefer2018_seg-kong17n_scale-1000_den-164k_dseg.label.gii`, was
converted again in December 2026 (`scripts/schaefer_kong2022_rh1000.py`, same conversion) from
CBIG's current `rh.Schaefer2018_1000Parcels_Kong2022_17Networks_order.annot` (git blob
4ca1784b463fbedb91576958fef67b66a55f61e1, sha256
de8f1ed47c69cf6c6e5e292c62909acc0c9171ce9eb6037c1a7ec5866844be9d). The 2024 file came from the
earlier annotation, as of CBIG's commit eca7bc9 (2022-01-17,
"v0.20.1-Reorganize_Schaefer2018_Parcellation"; sha256
46db879248f77f62cd7a6d1442da6894b3ec64687b9f9ae4bd8fa6d090231ce7), which CBIG replaced on 2023-02-23
in commit c874d05, "v0.26.0-Yan2023_homotopic", a release whose message announces the "Initial
release of Yan2023 parcellations"; the same commit replaced this annotation in fsaverage5 and
fsaverage6, and CBIG's README of Schaefer2018 lists no update for it. The two annotations have the
same parcels: 15 parcels of the right hemisphere (4,560 vertices) changed name, two of them to
another network (`17networks_RH_DefaultA_PCC_1` became `17networks_RH_ContC_Cingp_1`, and
`17networks_RH_DefaultA_IPL_1` became `17networks_RH_VisualB_ExStrInf_9`); in the label tables, the
names of 455 of the 501 keys and the colours of 456 differ. The new file matches the current
annotation in every vertex, name and colour.

The tables are new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI`), the table of the right `seg-kong17n` `scale-1000` file
from the refreshed file. They replace the 30 tables of TemplateFlow 1.x,
`tpl-fsaverage_atlas-Schaefer2018_seg-{7n,17n,kong17n}_scale-{100,...,1000}_dseg.tsv`, whose rows
held both hemispheres and whose `index` was the colour coded as an annotation value (R + 256 G +
65536 B), not the key of the GIFTI files. Released clients keep reading those tables under their old
names; in December 2026, before TemplateFlow 2.0, the right-hemisphere rows of the `seg-kong17n`
`scale-1000` table were written again from the current annotation, so that they match the refreshed
file.

CBIG also distributes the parcellations on fsaverage5 and fsaverage6, which TemplateFlow does not
hold for this template, on the fs_LR 32k surfaces and in the MNI152 space of FSL. Other TemplateFlow
templates hold Schaefer2018 too, and each describes its files in its own
`docs/atlases/Schaefer2018.md`.

## License

MIT (`MIT`): CBIG's README (https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/README.md)
says: "See our LICENSE file for license rights and limitations (MIT)." The license
(https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/LICENSE.md),
"Copyright (c) 2016 Computational Brain Imaging Group (CBIG)", covers the whole repository and
speaks of "this software and associated documentation files"; CBIG states no separate terms for
the parcellations. The text, with CBIG's copyright line, is in the template's
`docs/licenses/MIT.txt`.

## References

- Kong R, Yang Q, Gordon E, Xue A, Yan X, Orban C, Zuo XN, Spreng N, Ge T, Holmes A, Eickhoff S,
  Yeo BTT (2021). Individual-Specific Areal-Level Parcellations Improve Functional Connectivity
  Prediction of Behavior. Cereb Cortex 31(10):4477-4500. https://doi.org/10.1093/cercor/bhab101
- Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo XN, Holmes AJ, Eickhoff SB, Yeo BTT (2018).
  Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI.
  Cereb Cortex 28(9):3095-3114. https://doi.org/10.1093/cercor/bhx179
- Yeo BTT, Krienen FM, Sepulcre J, Sabuncu MR, Lashkari D, Hollinshead M, Roffman JL, Smoller JW,
  Zöllei L, Polimeni JR, Fischl B, Liu H, Buckner RL (2011). The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity. J Neurophysiol 106(3):1125-1165.
  https://doi.org/10.1152/jn.00338.2011
