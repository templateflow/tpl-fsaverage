# Sabuncu2011: the cortical hubs of FreeSurfer (oasis.chubs)

The "Cortical Hubs" (CHubs) are regions of the cortex that thin in Alzheimer disease. Sabuncu et al.
(2011) drew them on an average cortical surface from a map of thickness differences between older
controls and individuals with incipient Alzheimer disease, and used them to follow cortical atrophy
in the participants of the Alzheimer's Disease Neuroimaging Initiative.
FreeSurfer distributes them as the `oasis.chubs` annotation of fsaverage, with eight regions per
hemisphere, which TemplateFlow holds on the 164k mesh.

## Methods

Sabuncu et al. (2011) used "the cross-sectional Open Access Series of Imaging Studies (OASIS) data
set consisting of 94 participants": 47 older controls (mean age 78 years, standard deviation 5.6;
57.4% women) and 47 individuals "with a Clinical Dementia Rating of 0.5 clinically classified as
having incipient AD" (76.4 years, 4.7; 63.8% women). "A 2-class general linear model yielded a map
of regions exhibiting AD-specific thinning (P<.01, uncorrected) in each hemisphere", and the authors
"delineated 7 regions of interest (ROIs) on the average cortical surface template that demonstrated
the greatest magnitude of bilateral cortical thinning": the entorhinal, temporopolar, lateral
temporal and inferior parietal cortices, the inferior parietal sulcus, the posterior cingulate
cortex and the inferior frontal cortex. They also used "a primary motor and sensory cortex region to
serve as a control ROI by averaging the thickness of the precentral and postcentral gyri", which
FreeSurfer's annotation does not hold. With surface-based registration, they mapped these regions
onto the FreeSurfer results of 317 participants of the Alzheimer's Disease Neuroimaging Initiative.

FreeSurfer's wiki (https://surfer.nmr.mgh.harvard.edu/fswiki/Chubs) says that "Freesurfer v5.2 (and
v5.1 local) contains these ROIs as labels" and gives the names of the eight labels with the names
used in the paper: `ifc` inferior frontal cortex, `ipc` inferior parietal cortex, `ips` inferior
parietal sulcus, `lateraltemporal` lateral temporal cortex, `mtl` "entorhinal cortex (medial
temporal lobe)", `retrosplenial` posterior cingulate, `tp` temporalpolar cortex, and `medialpfc`,
"not used in paper". The wiki disagrees with the paper on the data: "While the paper says these are
from the OASIS data set, they are actually from an earlier data set created at Washington University
whose subjects were later included in the OASIS data set."

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Sabuncu2011_den-164k_dseg.label.gii` (2 files): the regions on
  the 163,842 vertices of each hemisphere of fsaverage, as GIFTI label files (int32, one data array)
  with 9 keys: 0 "unknown" and 1 to 8, `oasis.chubs.ifc`, `ipc`, `ips`, `lateraltemporal`,
  `medialpfc`, `mtl`, `retrosplenial` and `tp`. They are the `{lh,rh}.oasis.chubs.annot` of
  FreeSurfer's fsaverage, the same in FreeSurfer 6.0.1 and 7.2.0, converted with `mris_convert` (the
  sidecar: "Converted with `mris_convert` from
  `$FREESURFER_HOME/subjects/fsaverage/label/{l,r}h.oasis.chubs.annot`"; only fsaverage holds this
  annotation). Each vertex holds the index of its label in the annotation's colour table, with the
  same names and colours, except key 0 "unknown": transparent black here, (25, 5, 25) in
  FreeSurfer.
- `tpl-fsaverage_atlas-Sabuncu2011_dseg.tsv`: index, name and colour of the 9 keys, one table for
  both files.
- `tpl-fsaverage_atlas-Sabuncu2011_dseg.json` (the sidecar), `atlas-Sabuncu2011_description.json`
  and the row `atlas-Sabuncu2011` of `tpl-fsaverage_atlases.tsv`: name, license, authors and
  references.

TemplateFlow added the files in March 2024: the left one on 2024-03-12 (commit 94e2054 of
templateflow/tpl-fsaverage), the right one on 2024-03-14 (c1234a4).

The regions are small: from 184 (`ifc`) to 507 (`mtl`) vertices on the left, from 144 (`tp`) to 419
(`lateraltemporal`) on the right. Key 0 "unknown" labels the other 161,424 left and 161,537 right
vertices, the medial wall included; on the left, 6 vertices of `mtl` lie outside FreeSurfer's
`lh.cortex.label` of fsaverage.

The table is new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI`). The table of TemplateFlow 1.x had one row per
hemisphere and label, its `index` was the annotation value (the colour coded as R + 256 G + 65536
B), and it gave key 0 FreeSurfer's colour, #190519.

FreeSurfer also distributes the regions as 16 label files, `{lh,rh}.oasis.chubs.<name>.label`, which
TemplateFlow does not hold.

## License

FreeSurfer Software License Agreement (`LicenseRef-FreeSurfer`), version 1.0 (February 2011), whose
Part B covers the annotation: "Part B of this Agreement applies to downloads of software and/or data
from FreeSurfer."
(https://github.com/freesurfer/freesurfer/blob/fe590b4f10da6e92901cadab013e745e8d065796/LICENSE.txt).
Its text is the template's `LICENSE`, prefaced, as Part B (1)(b) asks, with "All or portions of this
licensed product (such portions are the "Software") have been obtained under license from The
General Hospital Corporation "MGH" and are subject to the following terms and conditions:".

## References

- Sabuncu MR, Desikan RS, Sepulcre J, Yeo BT, Liu H, Schmansky NJ, Reuter M, Weiner MW, Buckner RL,
  Sperling RA, Fischl B, Alzheimer's Disease Neuroimaging Initiative (2011). The Dynamics of
  Cortical and Hippocampal Atrophy in Alzheimer Disease. Arch Neurol 68(8):1040-1048.
  https://doi.org/10.1001/archneurol.2011.167
