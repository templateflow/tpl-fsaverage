# Destrieux2009: the Destrieux sulco-gyral atlas of FreeSurfer (aparc.a2009s)

The Destrieux atlas (Destrieux et al., 2010) divides the cortex of each hemisphere into 74 gyral and
sulcal units named in standard anatomical nomenclature. Its authors labelled 12 brains by hand and
built from them the probabilistic atlas that FreeSurfer has distributed "since August 2009
(Freesurfer v4.5, aparc.a2009s/Destrieux.simple.2009-07-29.gcs atlas)". TemplateFlow holds
FreeSurfer's labelling of fsaverage with it, the `aparc.a2009s` parcellation, at the four densities
of the template. It replaces the 2005 version of the atlas, `Destrieux2005`.

## Methods

The authors scanned 24 healthy right-handed volunteers, 12 men (18 to 25 years) and 12 women (21 to
33 years), twice with a T1-weighted MPRAGE sequence on a 1.5 T Siemens Sonata (TR 2730 ms, TE 3.39
ms, flip angle 7°, 1.3 mm slices) and averaged the two scans. FreeSurfer reconstructed and inflated
the cortical surface of each hemisphere. The participants formed two groups of 12, one (the Initial
set) to develop and test the anatomical rules, the other (the Training set) to train the automatic
labelling.

The nomenclature "is mainly based on that of Duvernoy". Each vertex was first classified as sulcal
or gyral by the average convexity of the surface (a threshold of 0 for most structures of the
lateral and inferior aspects of the brain, 0.18 for most of the medial aspect) or, for smaller
structures such as those of the insula, by the mean curvature: "This process resulted in about 55.5%
of hidden cortex for both hemispheres". FreeSurfer's wiki
(https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation) sums up the convention: "A gyrus
only includes the cortex visible on the pial view, the hidden cortex (banks of sulci) are marked
sulcus." The limits between contiguous gyri and sulci were then drawn by hand on the inflated
surface, and each unit named; the cingulate gyrus was subdivided following the cytoarchitectonic and
functional criteria of Vogt. A Medial_wall label grouped the structures "not involved by the
inflation process, including the hippocampus, thalamus, ventricles, and corpus callosum". One of the
authors labelled the Initial set, revised the rules and fixed the order of labelling; the rules and
procedure were then used to label the 24 hemispheres of the Training set, which were checked for
errors.

The atlas models the labels as "a first order anisotropic non-stationary Markov random field"
(Fischl et al., 2004): the probability of a label at a vertex depends on the curvature and average
convexity of the surface, the prior probability of the label at that vertex, and the labels of the
neighbouring vertices. Units with low concordance between automatic and manual labelling were
grouped with larger neighbours (9 groups), which left 74 units per hemisphere. The units of the
2009 atlas differ from those of 2005: FreeSurfer's wiki
(https://surfer.nmr.mgh.harvard.edu/fswiki/DestrieuxAtlasChanges) lists a new parcellation of the
cingulate gyrus and sulci, shortened names and grouped small labels, and links the "HBM 2009
poster" of the authors, whose abstract is Destrieux et al. (2009).

## Evaluation

In a leave-one-out test on the 12 brains of the Training set (each labelled by an atlas built from
the other 11), the fraction of the cortex labelled the same by the automatic and the manual
procedures, without the boundary vertices of the units, averaged 0.84 (standard deviation 0.024) in
the right and 0.85 (0.017) in the left hemisphere. It was lower "for variable/inconstant structures
(anterior occipital sulcus, sulcus intermedius primus, suborbital sulcus...), for structures without
clear landmarks (subcallosal area), and for sulci not deep enough to be correctly and constantly
recognized", and for small units: 27 of the 33 units below 0.75 were smaller than 11 cm². The
abstract of Destrieux et al. (2010) describes this test as labelling "an additional 12 datasets".

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Destrieux2009_den-{3k,10k,41k,164k}_dseg.label.gii` (8 files):
  FreeSurfer's labelling, as GIFTI label files (int32, one data array) with 76 keys, 0 to 75: 0
  "Unknown", 42 "Medial_wall" and the 74 units. They are the `{lh,rh}.aparc.a2009s.annot` of
  FreeSurfer's fsaverage4, fsaverage5, fsaverage6 and fsaverage, the same in FreeSurfer 6.0.1 and
  7.2.0, converted with `mris_convert` (the sidecar: "Converted with `mris_convert` from
  `$FREESURFER_HOME/subjects/fsaverage{,4,5,6}/label/{l,r}h.aparc.a2009s.annot`"). Each vertex
  holds the index of its label in the annotation's colour table, with the same names and colours.
- `tpl-fsaverage_atlas-Destrieux2009_dseg.tsv`: index, name and colour of the 76 keys, one table for
  the eight files.
- `tpl-fsaverage_atlas-Destrieux2009_dseg.json` (the sidecar),
  `atlas-Destrieux2009_description.json` and the row `atlas-Destrieux2009` of
  `tpl-fsaverage_atlases.tsv`: name, license, authors and references.

TemplateFlow added the files in March 2024: the left 164k file on 2024-03-12 (commit 94e2054 of
templateflow/tpl-fsaverage), the others on 2024-03-14 (c1234a4). FreeSurfer's CVS history of
`fsaverage.tar.gz` records on 2009-12-10 "added ?h.aparc.a2009s.annot (Destrieux parcellations)",
and on 2010-12-30 ".annot and .annot.a2009s parcellations updated using mri_ca_label which
reconciles the ?h.cortex.label with the medial wall/unknown/corpus callosum parcellations".

The medial wall differs between densities. In the 164k files, the 13,887 left and 13,916 right
vertices outside FreeSurfer's `?h.cortex.label` of fsaverage hold key 0 "Unknown", and key 42
"Medial_wall" labels no vertex. In the 3k, 10k and 41k files, the vertices outside the
`?h.cortex.label` of fsaverage4, 5 and 6, and only those, hold key 42 "Medial_wall", and key 0
labels no vertex. At 3k, three more keys label no vertex: 32, 40 and 52 on the left, 32, 56 and 71
on the right (checked 2026-12-11).

The table is new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI-FreeSurfer`), which are the same at every density and in
both hemispheres. The table of TemplateFlow 1.x had one row per hemisphere and label, its `index`
was the annotation value (the colour coded as R + 256 G + 65536 B), and its `fs_index` and `fs_name`
columns gave the label's entry in FreeSurfer's colour table (e.g. 11101,
`ctx_lh_G_and_S_frontomargin`); TemplateFlow 2.0 drops them.

FreeSurfer also distributes the annotation of fsaverage3 (642 vertices), which TemplateFlow does not
hold, and the atlas, `average/?h.destrieux.simple.2009-07-29.gcs`, with which `recon-all` labels
other brains.

## License

FreeSurfer Software License Agreement (`LicenseRef-FreeSurfer`), version 1.0 (February 2011), whose
Part B covers the atlas: "Part B of this Agreement applies to downloads of software and/or data from
FreeSurfer."
(https://github.com/freesurfer/freesurfer/blob/fe590b4f10da6e92901cadab013e745e8d065796/LICENSE.txt).
Its text is the template's `LICENSE`, prefaced, as Part B (1)(b) asks, with "All or portions of this
licensed product (such portions are the "Software") have been obtained under license from The
General Hospital Corporation "MGH" and are subject to the following terms and conditions:".

## References

- Destrieux C, Fischl B, Dale AM, Halgren E (2009). A sulcal depth-based anatomical parcellation of
  the cerebral cortex. NeuroImage 47:S151. https://doi.org/10.1016/S1053-8119(09)71561-7
- Destrieux C, Fischl B, Dale AM, Halgren E (2010). Automatic parcellation of human cortical gyri
  and sulci using standard anatomical nomenclature. NeuroImage 53(1):1-15.
  https://doi.org/10.1016/j.neuroimage.2010.06.010
- Fischl B, van der Kouwe A, Destrieux C, Halgren E, Ségonne F, Salat DH, Busa E, Seidman LJ,
  Goldstein J, Kennedy D, Caviness V, Makris N, Rosen B, Dale AM (2004). Automatically Parcellating
  the Human Cerebral Cortex. Cereb Cortex 14(1):11-22. https://doi.org/10.1093/cercor/bhg087
