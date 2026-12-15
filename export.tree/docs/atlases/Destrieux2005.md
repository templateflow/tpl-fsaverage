# Destrieux2005: the 2005 Destrieux atlas of FreeSurfer (aparc.a2005s)

Destrieux2005 is the earlier version of the Destrieux sulco-gyral atlas of FreeSurfer, the
`aparc.a2005s` parcellation (atlas `atlas2005_simple.gcs`), which FreeSurfer replaced in August 2009
(version 4.5) with `aparc.a2009s`, held by TemplateFlow as `Destrieux2009`. Like its successor, it
labels gyri (`G_...`) and sulci (`S_...`) of each hemisphere; FreeSurfer's wiki counts both among
"the C.Destrieux cortical atlases". TemplateFlow holds FreeSurfer's labelling of fsaverage (164k)
with it. Its sidecar says: "This atlas was updated in 2009 and Destrieux2009 SHOULD be used
instead".

## Methods

No publication describes the 2005 version alone. Destrieux et al. (2010), who describe the 2009
version (see `Destrieux2009`), say that it "contains minor changes as compared to versions included
in prior distributions", and that their automatic labelling "was previously published using the same
set of brains (Fischl et al., 2004) with similar results for the average CIO: 80% for the left
hemisphere and 79% for the right hemisphere". Fischl et al. (2004) describe FreeSurfer's automatic
labelling of the cortex: "Examples are given from two different training sets generated using
different neuroanatomical conventions". No source says which training set or rules gave
`atlas2005_simple.gcs`.

FreeSurfer's wiki (https://surfer.nmr.mgh.harvard.edu/fswiki/DestrieuxAtlasChanges) lists the
changes from `aparc.a2005s` to `aparc.a2009s`: a "New parcellation of the cingulate sulci and gyri
based on cytoarchitectonic and functional data", following Vogt and colleagues; names "shortened to
fit in the tksurfer interface window"; and "small labels ... grouped to increase the reproducibility
of labeling". Two labels of 2005, Corpus_callosum and G_and_S_Insula_ONLY_AVERAGE, were "discarded";
for the cingulate labels G_cingulate-Isthmus and G_cingulate-Main_part, the wiki's table refers to
the new cingulate parcellation ("cf. text").

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Destrieux2005_den-164k_dseg.label.gii` (2 files): FreeSurfer's
  labelling, as GIFTI label files (int32, one data array) with 82 keys, 0 to 81. They are the
  `{lh,rh}.aparc.a2005s.annot` of FreeSurfer's fsaverage, the same in FreeSurfer 6.0.1 and 7.2.0,
  converted with `mris_convert` (the sidecar: "Converted with `mris_convert` from
  `$FREESURFER_HOME/subjects/fsaverage/label/{l,r}h.aparc.a2005s.annot`"; only fsaverage holds this
  annotation). Each vertex holds the index of its label in the annotation's colour table, with the
  same names and colours.
- `tpl-fsaverage_atlas-Destrieux2005_dseg.tsv`: index, name and colour of the 82 keys, one table for
  both files.
- `tpl-fsaverage_atlas-Destrieux2005_dseg.json` (the sidecar, with the deprecation note above),
  `atlas-Destrieux2005_description.json` and the row `atlas-Destrieux2005` of
  `tpl-fsaverage_atlases.tsv`: name, license, authors and references.

TemplateFlow added the files in March 2024: the left one on 2024-03-12 (commit 94e2054 of
templateflow/tpl-fsaverage), the right one on 2024-03-14 (c1234a4).

Four keys label no vertex: 0 "Unknown", 1 "Corpus_callosum", 2 "G_and_S_Insula_ONLY_AVERAGE" and 78
"S_supracingulate" (the migration plan's note M207 lists 1, 2 and 78). The 13,887 left and 13,916
right vertices outside FreeSurfer's `?h.cortex.label` of fsaverage, and only those, hold key 41
"Medial_wall" (checked 2026-12-11).

The table is new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI-FreeSurfer`). The table of TemplateFlow 1.x had one row
per hemisphere and label, its `index` was the annotation value (the colour coded as R + 256 G +
65536 B), and its `fs_index` and `fs_name` columns gave the label's entry in FreeSurfer's colour
table (e.g. 1101, `ctx-lh-Corpus_callosum`); TemplateFlow 2.0 drops them.

FreeSurfer also distributes the atlas, `average/?h.atlas2005_simple.gcs`, with which
`mris_ca_label` can label other brains.

## License

FreeSurfer Software License Agreement (`LicenseRef-FreeSurfer`), version 1.0 (February 2011), whose
Part B covers the atlas: "Part B of this Agreement applies to downloads of software and/or data from
FreeSurfer."
(https://github.com/freesurfer/freesurfer/blob/fe590b4f10da6e92901cadab013e745e8d065796/LICENSE.txt).
Its text is the template's `LICENSE`, prefaced, as Part B (1)(b) asks, with "All or portions of this
licensed product (such portions are the "Software") have been obtained under license from The
General Hospital Corporation "MGH" and are subject to the following terms and conditions:".

## References

- Destrieux C, Fischl B, Dale AM, Halgren E (2010). Automatic parcellation of human cortical gyri
  and sulci using standard anatomical nomenclature. NeuroImage 53(1):1-15.
  https://doi.org/10.1016/j.neuroimage.2010.06.010
- Fischl B, van der Kouwe A, Destrieux C, Halgren E, Ségonne F, Salat DH, Busa E, Seidman LJ,
  Goldstein J, Kennedy D, Caviness V, Makris N, Rosen B, Dale AM (2004). Automatically Parcellating
  the Human Cerebral Cortex. Cereb Cortex 14(1):11-22. https://doi.org/10.1093/cercor/bhg087
