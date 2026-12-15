# FreeSurfer's fsaverage template

The average cortical surface of FreeSurfer, onto which FreeSurfer registers the cortical surfaces of
individual brains by their folding pattern, following Fischl et al. (1999): "we have developed a
means for generating an average folding pattern across a large number of individual subjects as a
function on the unit sphere and of nonrigidly aligning each individual with the average." FreeSurfer
distributes it as the subject `fsaverage` and, on coarser icosahedral meshes, as `fsaverage3` to
`fsaverage6`. TemplateFlow holds its surfaces at four densities, curvature and sulcal depth, two
average T1-weighted volumes and a brain mask, eight atlases, and two files per hemisphere of the HCP
Pipelines for resampling data to fsLR.

## Participants

FreeSurfer's build logs record that fsaverage was built on 2007-08-14 from 40 subjects, and
fsaverage3 to fsaverage6 on 2009-09-22 from the same 40; the logs name them only by codes. No
source found gives their age, sex, health, scanner or sequences: FreeSurfer's wiki refers to a page
named Buckner40 for notes on building fsaverage, which is not public, and the README that it
announces in `$FREESURFER_HOME/subjects/fsaverage` is in neither FreeSurfer 6.0.1 nor 7.2.0. The
paper that the template cites, Fischl et al. (1999), describes the method; this build of fsaverage
came later.

## Methods

FreeSurfer's `make_average_surface` built the average surfaces of the 40 subjects on an icosahedral
mesh (`mris_make_average_surface`, of order 7 for fsaverage and 3 to 6 for fsaverage3 to
fsaverage6), and `make_average_volume` averaged their volumes (`mri_average` of their `orig`, `T1`
and `brain` volumes), as the build logs show.

FreeSurfer changed fsaverage afterwards. Its history records the Destrieux annotation `aparc.a2009s`
added on 2009-12-10, the annotations made to agree with `?h.cortex.label` on 2010-12-30, and Yeo's
network annotations added on 2011-05-31; in 2018, a fix for FreeSurfer 7 moved vertex 40969 of the
164k white and pial surfaces. Among the files TemplateFlow holds, FreeSurfer 6.0.1 and 7.2.0 differ
only in the 164k white and pial surfaces of fsaverage: its spheres, curvature and sulcal depth, the
files of fsaverage3 to fsaverage6 and the annotations are the same.

## Files

The densities are those of FreeSurfer's icosahedral meshes: `den-3k` is fsaverage4 (2,562 vertices
per hemisphere), `den-10k` fsaverage5 (10,242), `den-41k` fsaverage6 (40,962) and `den-164k`
fsaverage (163,842). TemplateFlow converted FreeSurfer's files to GIFTI and NIfTI; the surfaces come
from these FreeSurfer versions:

- `white`, `pial` and `sphere` at 3k, 10k and 41k, and the 164k `sphere` (2019-01-15,
  `mris_convert`): the same in FreeSurfer 6.0.1 and 7.2.0.
- The 164k `white` and `pial`: FreeSurfer 7.2.0's since December 2026 (`mris_convert`,
  `scripts/surfaces_fs7.py`). The files of 2019 were FreeSurfer 6's, which place vertex 40969 up to
  0.11 mm away.
- The 164k `midthickness` (2023-01-20, Chris Markiewicz): made with `mris_expand` from FreeSurfer
  7.3.2's fsaverage, and edited to mark it in its GIFTI metadata as a midthickness surface. It lies
  0.005 mm on average (at most 1.71 mm) from the mean of the white and pial surfaces.
- `curv` and `sulc` at 10k, 41k and 164k (2021-08-26, `mri_convert`, `scripts/to_gii.py`): the
  same values in both versions.

| Files | Content |
|---|---|
| `hemi-{L,R}` `den-{3k,10k,41k,164k}` `white`, `pial`, `sphere` | White and pial surfaces and spheres of each density |
| `hemi-{L,R}` `den-164k` `midthickness` | Midthickness surface (above) |
| `hemi-{L,R}` `den-{10k,41k,164k}` `curv`, `sulc` | Curvature and sulcal depth |
| `hemi-{L,R}` `den-164k` `desc-std_sphere` | The HCP Pipelines' GIFTI version of the 164k sphere |
| `hemi-{L,R}` `den-164k` `desc-vaavg_midthickness.shape.gii` | The HCP Pipelines' mean vertex areas of the midthickness |
| `res-1` `T1w` | fsaverage's average T1 (2007; 256 x 256 x 256 voxels of 1 mm, uint8) |
| `res-1` `desc-fsaverage6_T1w` | fsaverage6's average T1 (2009, float32) |
| `res-1` `desc-brain_mask` | fsaverage's brain mask |
| `atlas-*` | Eight atlases (below) |

The HCP Pipelines distribute the two `desc-` surface files in
`global/templates/standard_mesh_atlases/resample_fsaverage/`, and TemplateFlow holds them byte for
byte (added on 2020-03-10 by Mathias Goncalves). `desc-std_sphere` is
`fsaverage_std_sphere.{L,R}.164k_fsavg_{L,R}.surf.gii`, FreeSurfer's 164k sphere converted by the
HCP (same triangles, vertices within 0.0065 mm). `desc-vaavg_midthickness` is
`fsaverage.{L,R}.midthickness_va_avg.164k_fsavg_{L,R}.shape.gii`: in the HCP's words, "made by
computing the per-vertex surface area of each HCP900 subject’s native-space midthickness surface,
after resampling it to the specified mesh. These files were then averaged across subjects." Both
serve to resample data between fsaverage and fsLR.

The volumes come from fsaverage's and fsaverage6's `mri/` folders, reoriented to RAS with
`mri_convert --out_orientation RAS` (2019-01-15). They hold FreeSurfer's values at the same world
coordinates, on a grid shifted by one voxel in x and z (its first voxel is at (-128, -128, -128) mm,
FreeSurfer's at (-127, -128, -127) mm). `res-1_T1w` is `T1.mgz` of fsaverage.
`res-1_desc-fsaverage6_T1w`, added in 2019 as `desc-41k` and named `res-01_den-41k_T1w` until
TemplateFlow 2.0, is `T1.mgz` of fsaverage6, the average T1 of the 2009 build, whose values are
multiples of 1/40; it is not a resampling of `res-1_T1w`. `res-1_desc-brain_mask` is `brainmask.mgz`
of fsaverage above 0 (2,465,242 voxels), stored as uint8 since December 2026 (it was int32).

## Atlases

Each atlas has a page in `docs/atlases/`; Schaefer2018, which other templates hold too, has a shared
description in the TemplateFlow Archive, which its page points to:
`tf::docs/atlases/Schaefer2018.md`.

| Atlas | Content | Files | Page |
|---|---|---|---|
| Desikan2006 | FreeSurfer's `aparc`, 35 gyral-based labels per hemisphere after the 34 regions of Desikan et al. (2006), and a version of the 164k files corrected by Yasser Aleman-Gomez | `seg-aparc`, `den-{3k,10k,41k}`; `den-164k` `desc-{original,curated}` | [docs/atlases/Desikan2006.md](docs/atlases/Desikan2006.md) |
| Destrieux2005 | FreeSurfer's `aparc.a2005s`, the earlier Destrieux atlas, superseded by Destrieux2009 | `den-164k` | [docs/atlases/Destrieux2005.md](docs/atlases/Destrieux2005.md) |
| Destrieux2009 | FreeSurfer's `aparc.a2009s`, 74 gyral and sulcal units per hemisphere (Destrieux et al., 2010) | `den-{3k,10k,41k,164k}` | [docs/atlases/Destrieux2009.md](docs/atlases/Destrieux2009.md) |
| Lausanne2018 | The Lausanne multi-scale parcellation (Cammoun et al., 2012), the Connectome Mapper's symmetric version with the medial wall of Desikan2006 `desc-curated`: 34 to 501 regions per hemisphere at five scales | `scale-{1,2,3,4,5}`, `den-164k` | [docs/atlases/Lausanne2018.md](docs/atlases/Lausanne2018.md) |
| Sabuncu2011 | FreeSurfer's `oasis.chubs`, the cortical hubs that thin in Alzheimer disease (Sabuncu et al., 2011): eight regions per hemisphere, of which the paper used seven | `den-164k` | [docs/atlases/Sabuncu2011.md](docs/atlases/Sabuncu2011.md) |
| Schaefer2018 | Cortical parcellations of 100 to 1000 parcels, matched with the 7 and 17 networks of Yeo et al. (2011) or with the 17 networks of Kong et al. (2021) (Schaefer et al., 2018) | `seg-{7n,17n,kong17n}`, ten scales, `den-164k` | [docs/atlases/Schaefer2018.md](docs/atlases/Schaefer2018.md) |
| Yeo2011 | The 7 and 17 resting-state networks of the cerebral cortex (Yeo et al., 2011) | `seg-{7n,17n}`, `den-{10k,41k,164k}` | [docs/atlases/Yeo2011.md](docs/atlases/Yeo2011.md) |
| brainnetome | The cortical part of the Human Brainnetome Atlas, 105 regions per hemisphere (Fan et al., 2016) | `den-164k` | [docs/atlases/brainnetome.md](docs/atlases/brainnetome.md) |

In the 164k files of Desikan2006 (both versions) and Lausanne2018, the vertices of the medial wall
(13,887 or 13,889 left and 13,916 right) hold -1, which no row of their tables defines: these
vertices have no label, and TemplateFlow keeps these values. The colours of the FreeSurfer atlases
are those of their annotations, except key 0 "unknown" of Desikan2006 and Sabuncu2011, (25, 5, 25)
in FreeSurfer and transparent black here. The annotations differ in one place: the temporal pole of
Desikan2006 is (70, 20, 170) at 164k and (70, 70, 70) at 3k, 10k and 41k. The one table of
Desikan2006 takes the 164k colour, #4614aa; its page gives the sources of both.

TemplateFlow 2.0 rebuilds the label tables from the label tables of the GIFTI files: one table per
atlas (per scale for Lausanne2018, per network set for Yeo2011) for both hemispheres, and one per
file for Schaefer2018, whose parcel names differ between hemispheres. The 30 tables of Schaefer2018
in 1.x, which 2.0 splits by hemisphere, keep serving their old content under their old names; the
other tables change in place. TemplateFlow 2.0 also removes `tpl-fsaverage_seg-aparc_dseg.tsv`, a
FreeSurfer colour table of 1,374 rows that labels no file of this template and matches neither the
lookup table of FreeSurfer 6.0.1 nor that of 7.2.0.

The Lausanne2018 files came to TemplateFlow from Yasser Aleman-Gomez, a co-author of the Connectome
Mapper's data record, in 2024, with no record of how they were made: they differ from the Connectome
Mapper's annotations at about 14,900 vertices per hemisphere: at the medial wall, which they share
with Desikan2006 `desc-curated`, and at 106 left and 119 right cortical vertices. In December
2026, TemplateFlow converted the right hemisphere's `seg-kong17n` `scale-1000` file of Schaefer2018
again from CBIG's current annotation, and gave the left hemisphere's brainnetome file the right
one's entry for key 0 ("unknown", transparent), so that both hemispheres share one table.

## License

fsaverage is part of FreeSurfer, and TemplateFlow distributes it under the FreeSurfer Software
License Agreement (`LicenseRef-FreeSurfer`, in `LICENSE`). TemplateFlow applies it also to the
FreeSurfer atlases (Desikan2006, Destrieux2005, Destrieux2009, Sabuncu2011 and Yeo2011) and to the
files made from FreeSurfer's, the midthickness surface included. The four files of the HCP Pipelines
are under the HCP Pipelines' license (`docs/licenses/LicenseRef-HCPpipelines.txt`). The other
atlases have their own licenses: Lausanne2018 CC BY 4.0 (`tf::docs/licenses/CC-BY-4.0.txt`;
TemplateFlow's assertion), Schaefer2018 MIT (`docs/licenses/MIT.txt`) and brainnetome the
Brainnetome Atlas terms, for non-commercial use (`docs/licenses/LicenseRef-Brainnetome.txt`). Their
pages quote each source.

## References

- Cammoun L, Gigandet X, Meskaldji D, Thiran JP, Sporns O, Do KQ, Maeder P, Meuli R, Hagmann P
  (2012). Mapping the human connectome at multiple scales with diffusion spectrum MRI. J Neurosci
  Methods 203(2):386-397. https://doi.org/10.1016/j.jneumeth.2011.09.031
- Desikan RS, Ségonne F, Fischl B, Quinn BT, Dickerson BC, Blacker D, Buckner RL, Dale AM, Maguire
  RP, Hyman BT, Albert MS, Killiany RJ (2006). An automated labeling system for subdividing the
  human cerebral cortex on MRI scans into gyral based regions of interest. NeuroImage 31(3):968-980.
  https://doi.org/10.1016/j.neuroimage.2006.01.021
- Destrieux C, Fischl B, Dale AM, Halgren E (2010). Automatic parcellation of human cortical gyri
  and sulci using standard anatomical nomenclature. NeuroImage 53(1):1-15.
  https://doi.org/10.1016/j.neuroimage.2010.06.010
- Fan L, Li H, Zhuo J, Zhang Y, Wang J, Chen L, Yang Z, Chu C, Xie S, Laird AR, Fox PT, Eickhoff SB,
  Yu C, Jiang T (2016). The Human Brainnetome Atlas: A New Brain Atlas Based on Connectional
  Architecture. Cereb Cortex 26(8):3508-3526. https://doi.org/10.1093/cercor/bhw157
- Fischl B, Sereno MI, Tootell RBH, Dale AM (1999). High-resolution intersubject averaging and a
  coordinate system for the cortical surface. Hum Brain Mapp 8(4):272-284.
  https://doi.org/10.1002/(sici)1097-0193(1999)8:4%3C272::aid-hbm10%3E3.0.co;2-4
- Kong R, Yang Q, Gordon E, Xue A, Yan X, Orban C, Zuo XN, Spreng N, Ge T, Holmes A, Eickhoff S,
  Yeo BTT (2021). Individual-specific areal-level parcellations improve functional connectivity
  prediction of behavior. Cereb Cortex 31(10):4477-4500. https://doi.org/10.1093/cercor/bhab101
- Sabuncu MR, Desikan RS, Sepulcre J, Yeo BT, Liu H, Schmansky NJ, Reuter M, Weiner MW, Buckner RL,
  Sperling RA, Fischl B, Alzheimer's Disease Neuroimaging Initiative (2011). The Dynamics of
  Cortical and Hippocampal Atrophy in Alzheimer Disease. Arch Neurol 68(8):1040-1048.
  https://doi.org/10.1001/archneurol.2011.167
- Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo XN, Holmes AJ, Eickhoff SB, Yeo BTT (2018).
  Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI.
  Cereb Cortex 28(9):3095-3114. https://doi.org/10.1093/cercor/bhx179
- Yeo BTT, Krienen FM, Sepulcre J, Sabuncu MR, Lashkari D, Hollinshead M, Roffman JL, Smoller JW,
  Zöllei L, Polimeni JR, Fischl B, Liu H, Buckner RL (2011). The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity. J Neurophysiol 106(3):1125-1165.
  https://doi.org/10.1152/jn.00338.2011
