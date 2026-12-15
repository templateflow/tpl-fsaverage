# Lausanne2018: the Lausanne multi-scale cortical parcellation, symmetric version

The Lausanne parcellation (Cammoun et al., 2012) divides the cortex into regions at five scales, for
the mapping of structural connectivity at several resolutions. TemplateFlow holds, on the 164k mesh
of fsaverage, most likely the Connectome Mapper's symmetric version with the medial wall of this
template's `Desikan2006` `desc-curated` (see Files), which Yasser Aleman-Gomez, a co-author of the
Connectome Mapper's data record, gave to TemplateFlow in 2024: 34, 57, 108, 223 and 501 regions per
hemisphere at scales 1 to 5, the regions of scale 1 being those of the Desikan-Killiany atlas
(`Desikan2006`) and those of the finer scales subdivisions of them.

## Methods

Cammoun et al. (2012) "describe an approach to map the connectome by constructing normalized
whole-brain structural connection matrices derived from diffusion MRI tractography at 5 different
scales. Using a template-based approach to match cortical landmarks of different subjects", their
method allows "the selection of identical cortical regions of interest of desired size and location
in different subjects". The Connectome Mapper (https://github.com/connectomicslab/connectomemapper3)
"Generates the Native Freesurfer or Lausanne2018 parcellation from Freesurfer data" of each subject.

The Connectome Mapper's changelog
(https://github.com/connectomicslab/connectomemapper3/blob/2fde4227c63396e6c5889503dabe30b4c8a3bea1/docs/changes.rst)
describes the symmetric version, on 2020-01-24:

> 1. The right hemisphere labels were projected in the left hemisphere to create a symmetric version
>    of the multiscale cortical parcellation proposed by Cammoun2012.
> 2. For scale 1, the boundaries of the projected regions over the left hemisphere were matched to
>    the boundaries of the original parcellation for the left hemisphere.
> 3. This transformation was applied for the rest of the scales.

In version 3.0.0 (2021-12-24), "Lausanne2018 parcellation has completely replaced the old
Lausanne2008 parcellation", introduced "to provide (1) symmetry of labels between hemispheres, and
(2) a more optimal generation of the volumetric parcellation images".

## Files

- `tpl-fsaverage_hemi-{L,R}_atlas-Lausanne2018_scale-{1,2,3,4,5}_den-164k_dseg.label.gii` (10
  files): the five scales on the 163,842 vertices of each hemisphere of fsaverage, as GIFTI label
  files (int32, one data array) with 35, 58, 109, 224 and 502 keys: key 0 "unknown" and the regions.
  Every region of scales 2 to 5 lies within one region of scale 1 and carries its name with a
  number (`lateralorbitofrontal` at scale 1; `lateralorbitofrontal_1`, `lateralorbitofrontal_2` and
  so on at the finer scales; checked 2026-12-11).
- `tpl-fsaverage_atlas-Lausanne2018_scale-{1,2,3,4,5}_dseg.tsv` (5 files): index, name and colour of
  the keys, one table per scale for both hemispheres.
- `tpl-fsaverage_atlas-Lausanne2018_dseg.json` (the sidecar: "Symmetric version of the original
  parcellation by (Cammoun et al., 2012)"), `atlas-Lausanne2018_description.json` and the row
  `atlas-Lausanne2018` of `tpl-fsaverage_atlases.tsv`: name, license, authors (Aleman-Gomez Y,
  Cammoun L, Hagmann P) and references.

TemplateFlow added the files in March 2024: the left hemisphere on 2024-03-13 (commit 42d355d of
templateflow/tpl-fsaverage), the right hemisphere on 2024-03-14 (82b8a83); the commit messages
credit Yasser Aleman-Gomez's annotations. No record says how they were made. Key 0 labels no
vertex; the 13,889 left and 13,916 right vertices of the medial wall hold -1, a value that the label
table does not define, at every scale, as in `desc-curated` of `Desikan2006`.

The Connectome Mapper distributes its own annotations of fsaverage for the five scales,
`cmtklib/data/parcellation/lausanne2018/{lh,rh}.lausanne2018.scale{1,2,3,4,5}.annot` (at commit
2fde422; until 2022-01-24 named `lausanne2008`), equal to those of its data record CMTKLIB-data
v1.1 (Tourbier et al., 2021; https://doi.org/10.5281/zenodo.4593058; `parcellation/lausanne2018/`,
content hosted at https://osf.io/5hy42/). Compared by label name on 2026-12-11, TemplateFlow's files
differ from them at 14,845 to 14,913 vertices per hemisphere and scale:

- at the medial wall, the Connectome Mapper labels "unknown" 14,705 to 14,714 left and 14,580 to
  14,588 right vertices, depending on the scale; of these, TemplateFlow gives cortical labels to 909
  to 918 left and 810 to 818 right vertices and -1 to the others, and it also holds -1 at 93 left
  and 146 right vertices that the Connectome Mapper gives cortical labels (most of them in the
  insula);
- in the cortex, 106 left and 119 right vertices have other labels, the same vertices at every
  scale.

TemplateFlow's scale 1 equals `Desikan2006` `desc-curated` at every vertex by label name. The label
names of the two versions agree but for a trailing space in the Connectome Mapper's. The colours
agree except at scale 1: key 0 is transparent black in TemplateFlow and (250, 250, 250) in the
Connectome Mapper, and temporalpole is (70, 20, 170) in TemplateFlow, as in the 164k `Desikan2006`
files, and (70, 70, 70) in the Connectome Mapper. The files are therefore most likely the Connectome
Mapper's symmetric parcellation with the boundaries of scale 1 and the medial wall taken from
`Desikan2006` `desc-curated`, carried to the finer scales; the atlas description
(`atlas-Lausanne2018_description.json`) names the Connectome Mapper's version and that medial wall.

The tables are new in TemplateFlow 2.0, rebuilt from the label tables of the GIFTI files (the
migration's table source `fsaverage-GIFTI`), which agree between hemispheres. The tables of
TemplateFlow 1.x had one row per hemisphere and label, their `index` was the annotation value (the
colour coded as R + 256 G + 65536 B), the names of scales 2 to 5 kept the trailing space, and key 0
of scale 1 was #fafafa.

The Connectome Mapper also distributes GraphML and FreeSurfer colour tables for each scale, and
generates, in each subject, a volumetric version extended "with 7 thalamic nuclei, 12 hippocampal
subfields, and 4 brainstem sub-structure per hemisphere"; TemplateFlow holds none of these.

## License

Creative Commons Attribution 4.0 International (`CC-BY-4.0`), which is TemplateFlow's assertion: the
sidecar of TemplateFlow 1.x said "CC-BY-4", not an SPDX identifier, and CMTKLIB-data, which
distributes the Connectome Mapper's version, says "This dataset is licensed under CC BY 4.0."
(https://doi.org/10.5281/zenodo.4593058). The sidecar's "CC-BY-4" is the only license statement
attached to TemplateFlow's version. The text is in `tf::docs/licenses/CC-BY-4.0.txt`.

## References

- Cammoun L, Gigandet X, Meskaldji D, Thiran JP, Sporns O, Do KQ, Maeder P, Meuli R, Hagmann P
  (2012). Mapping the human connectome at multiple scales with diffusion spectrum MRI. J Neurosci
  Methods 203(2):386-397. https://doi.org/10.1016/j.jneumeth.2011.09.031
- Tourbier S, Aleman-Gomez Y, Mullier E, Griffa A, Bach Cuadra M, Hagmann P (2021).
  connectomicslab/CMTKLIB-data: CMTKLIB-data v1.1. Zenodo. https://doi.org/10.5281/zenodo.4593058
