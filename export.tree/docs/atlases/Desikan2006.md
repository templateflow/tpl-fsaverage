# Desikan2006: the Desikan-Killiany atlas of FreeSurfer (aparc)

The Desikan-Killiany atlas (Desikan et al., 2006) divides each cerebral hemisphere into gyral-based
regions of interest, drawn by hand on the MRI scans and cortical surfaces of 40 participants and
built into a probabilistic atlas with which FreeSurfer labels the cortex of new brains: its `aparc`
parcellation. TemplateFlow holds FreeSurfer's labelling of fsaverage at the four densities of the
template, with 35 labels per hemisphere besides "unknown" (the 34 regions of the paper, the corpus
callosum among them, and the insula), and a version of the 164k files corrected by Yasser
Aleman-Gomez (`desc-curated`).

## Methods

The 40 participants were enrolled by the Washington University Alzheimer's Disease Research Center,
in four groups of 10: young adults (mean age 21.5 years, 19 to 24), middle-aged adults (49.8, 41 to
57), elderly adults (74.3, 66 to 87) and patients with Alzheimer's disease (78.2, 71 to 86). Each
was scanned twice with a T1-weighted MP-RAGE sequence on a 1.5 T Siemens Vision (1 x 1 x 1.25 mm,
TR 9.7 ms, TE 4 ms, flip angle 10°), and the two scans were averaged. FreeSurfer reconstructed the
white and pial surfaces of each brain.

One operator, blind to the participants' age, gender and group, divided each hemisphere into 34
regions, most of them by a "sulcal" approach, "manual tracing from the depth of one sulcus to
another, thus incorporating the gyrus within", following neuroanatomical atlases and published
definitions. The regions were first drawn on the T1-weighted volumes, then transposed onto the
inflated surface of each brain and finished there, using the curvature of the cortex. The 34 regions
include the corpus callosum, drawn only "to restrict the boundaries of other regions", and the
frontal pole. FreeSurfer's wiki (https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation)
sums up the convention: "a gyrus was defined as running between the bottoms of two adjacent sulci.
That is, a gyrus includes the part visible on the pial view + adjacent banks of the sulci limiting
this gyrus."

From the 40 labelled brains, the authors built an atlas with FreeSurfer's surface registration,
which aligns the cortical folding patterns of the brains on a sphere, and its probabilistic
labelling (Fischl et al., 2004), which "models the labeling system as a first order anisotropic
non-stationary Markov random field on the curvature of the cortical surface". FreeSurfer
distributes the atlas as `average/?h.curvature.buckner40.filled.desikan_killiany.2010-03-25.gcs`
(version 7.2.0). The colour table of FreeSurfer's annotations has 36 entries: "unknown", the 34
regions of the paper and the insula, which the paper does not list among its regions.

FreeSurfer labelled fsaverage with the atlas: the `recon-all.log` of fsaverage records
`mris_ca_label` with `?h.curvature.buckner40.filled.desikan_killiany.2009-03-04.gcs` in April 2009,
and the CVS history of FreeSurfer's `fsaverage.tar.gz`
(`subjects/fsaverage/scripts/cvs_log_pre_31May2011.txt`) records on 2010-12-30: "ENH: .annot and
.annot.a2009s parcellations updated using mri_ca_label which reconciles the ?h.cortex.label with the
medial wall/unknown/corpus callosum parcellations".

## Evaluation

Desikan et al. (2006) compared the volumes of the automatic and the manual regions in the 40 brains
for 32 regions per hemisphere: the corpus callosum was excluded beforehand, and the frontal pole
after preliminary analyses (average intraclass correlation 0.26). The average intraclass correlation
was 0.835, from 0.623 (left banks of the superior temporal sulcus, right pericalcarine cortex) to
0.977 (right superior frontal gyrus); the smaller regions had the lower values. Maps of the distance
between automatic and manual boundaries showed a mismatch "almost entirely along the boundaries
between the structures and on the magnitude of 1 mm". Atlases built from 39 brains labelled the
40th, in turn, with the same average mismatch as the full atlas ("less than 0.01%" difference). The
automatic regions of the same operator on two occasions, and of two operators, had an average
intraclass correlation of 0.998.

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Desikan2006_seg-aparc_den-{3k,10k,41k}_dseg.label.gii` and
  `tpl-fsaverage_hemi-{L,R}_atlas-Desikan2006_seg-aparc_den-164k_desc-original_dseg.label.gii`
  (8 files): FreeSurfer's labelling, as GIFTI label files (int32, one data array) with 36 keys,
  0 to 35. They are the `{lh,rh}.aparc.annot` of FreeSurfer's fsaverage4, fsaverage5, fsaverage6 and
  fsaverage, the same in FreeSurfer 6.0.1 and 7.2.0, converted with `mris_convert` (the sidecar:
  "Converted with `mris_convert` from
  `$FREESURFER_HOME/subjects/fsaverage{,4,5,6}/label/{l,r}h.aparc.annot`"). Each vertex holds the
  index of its label in the annotation's colour table, with the same names and colours, except key 0
  "unknown": transparent black here, (25, 5, 25) in FreeSurfer.
- `tpl-fsaverage_hemi-{L,R}_atlas-Desikan2006_seg-aparc_den-164k_desc-curated_dseg.label.gii`
  (2 files): the 164k files "after manual correction of errors by Aleman-Gomez Y." (the sidecar),
  with the same label table. 54 left and 103 right vertices change label; the largest changes are
  22 left vertices from medialorbitofrontal to rostralanteriorcingulate, 15 left vertices from
  entorhinal to parahippocampal, 41 right vertices from insula to temporalpole and 13 right vertices
  from rostralanteriorcingulate to medialorbitofrontal. No record describes the corrections further.
- `tpl-fsaverage_atlas-Desikan2006_dseg.tsv`: index, name and colour of the 36 keys, one table for
  the ten files.
- `tpl-fsaverage_atlas-Desikan2006_dseg.json` (the sidecar: the two values of `desc` and the
  provenance above), `atlas-Desikan2006_description.json` and the row `atlas-Desikan2006` of
  `tpl-fsaverage_atlases.tsv`: name, license, authors and references.

TemplateFlow added the files in March 2024: the left 164k file on 2024-03-12 (commit 94e2054 of
templateflow/tpl-fsaverage), the others on 2024-03-14 (c1234a4), the curated files on 2024-03-13
(e184bb5, left) and 2024-03-14 (82b8a83, right).

In the 164k files, the 13,887 left and 13,916 right vertices outside FreeSurfer's `?h.cortex.label`
of fsaverage, the vertices of its `?h.Medial_wall.label`, hold -1, a value that the label table does
not define: the annotation gives them the value 0, which its colour table lacks. TemplateFlow keeps
these values. In `desc-original`, key 0 "unknown" labels 2 left vertices; in `desc-curated` they
hold -1 too. Key 4, corpuscallosum, labels no vertex at 164k. The 3k, 10k and 41k files hold no -1:
the medial wall there is mostly key 0 "unknown" and key 4 corpuscallosum (at 41k, 2,950 and 505 of
the 3,486 left vertices outside fsaverage6's `lh.cortex.label`), and key 0 also labels some vertices
inside it (429 left vertices at 41k). The 164k annotation, most likely, is the one that FreeSurfer
updated in 2010 to agree with `?h.cortex.label` (quoted above).

The table is new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI-FreeSurfer`). The label tables of the densities differ in
one entry, key 33 temporalpole, and the table takes that of the 164k files (plan note M210):

- #4614aa (70, 20, 170) in the 164k files, as in the `aparc.annot` of fsaverage and in FreeSurfer's
  `average/colortable_desikan_killiany.txt`;
- (70, 70, 70) in the 3k, 10k and 41k files, as in the `aparc.annot` of fsaverage4, fsaverage5 and
  fsaverage6 and in FreeSurfer's `FreeSurferColorLUT.txt` (entry 1033, `ctx-lh-temporalpole`), in
  both FreeSurfer 6.0.1 and 7.2.0.

The GIFTI files keep the colour of their own annotation. The `recon-all.log` of fsaverage says that
the colour table of its `aparc.annot` was "originally
/autofs/space/amaebi_026/users/buckner_cortical_atlas/scripts/colortable_final.txt". The table of
TemplateFlow 1.x had one row per hemisphere and label, its `index` was the annotation value (the
colour coded as R + 256 G + 65536 B), and its `fs_index` and `fs_name` columns gave the label's
entry in `FreeSurferColorLUT.txt` (e.g. 1033, `ctx-lh-temporalpole`); TemplateFlow 2.0 drops them.
TemplateFlow 1.x also held `tpl-fsaverage_seg-aparc_dseg.tsv`, a FreeSurfer colour table of 1,374
rows that matches neither FreeSurfer 6.0.1's nor 7.2.0's and labels no file of the template;
TemplateFlow 2.0 removes it.

FreeSurfer also distributes the annotation of fsaverage3 (642 vertices), which TemplateFlow does not
hold, and the atlas (`.gcs` files), with which `recon-all` labels other brains.

## License

FreeSurfer Software License Agreement (`LicenseRef-FreeSurfer`), version 1.0 (February 2011), whose
Part B covers the atlas: "Part B of this Agreement applies to downloads of software and/or data from
FreeSurfer."
(https://github.com/freesurfer/freesurfer/blob/fe590b4f10da6e92901cadab013e745e8d065796/LICENSE.txt).
Its text is the template's `LICENSE`, prefaced, as Part B (1)(b) asks, with "All or portions of this
licensed product (such portions are the "Software") have been obtained under license from The
General Hospital Corporation "MGH" and are subject to the following terms and conditions:". Part B
(1)(d) asks that "modified versions of the Software must be clearly identified and marked as such":
the sidecar marks `desc-curated` as corrected by Aleman-Gomez Y.

## References

- Desikan RS, Ségonne F, Fischl B, Quinn BT, Dickerson BC, Blacker D, Buckner RL, Dale AM, Maguire
  RP, Hyman BT, Albert MS, Killiany RJ (2006). An automated labeling system for subdividing the
  human cerebral cortex on MRI scans into gyral based regions of interest. NeuroImage 31(3):968-980.
  https://doi.org/10.1016/j.neuroimage.2006.01.021
- Fischl B, van der Kouwe A, Destrieux C, Halgren E, Ségonne F, Salat DH, Busa E, Seidman LJ,
  Goldstein J, Kennedy D, Caviness V, Makris N, Rosen B, Dale AM (2004). Automatically Parcellating
  the Human Cerebral Cortex. Cereb Cortex 14(1):11-22. https://doi.org/10.1093/cercor/bhg087
