# Automatic segmentation

One section of the viewer, one command-line tool and one MCP tool run
**93 automatic segmentation models** from nine published sources, plus any
nnU-Net v2 model of your own, all re-implemented in Rust: no Python, ONNX
Runtime or vendor toolkit at build or run time, the same results on the CPU
or on any GPU through wgpu.

| Source | Models | Network | Licence of the weights |
|---|---|---|---|
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (Wasserthal et al., *Radiology: AI* 2023; *MRI*, *Radiology* 2025) | `total` v2 and v3 (CT, 117 structures), `total_mr` (MR, 50), `body` / `body_mr`, and 28 task models (lung vessels and nodules, liver segments and vessels, head and neck, vertebrae, teeth...) | nnU-Net v2 (`PlainConvUNet`, `ResidualEncoderUNet`) | Apache-2.0 (`brain_aneurysm`: CC BY-NC 4.0) |
| TotalSegmentator's licensed models | 18 tasks: heart chambers at 1.5 mm, coronary arteries (and the earlier model), aortic sinuses, annulus and dissection, pulmonary artery landmarks, renal arteries, tissue types, appendicular bones, thigh and shoulder muscles, face, brain structures (CT and MR) | nnU-Net v2 | served by its licence server for your licence number (free for non-commercial use) |
| [nnU-Net v1 pretrained models](https://zenodo.org/records/4003545) (Isensee et al., *Nature Methods* 2021) | the Medical Segmentation Decathlon's CT tasks (liver and liver tumour, lung tumour, pancreas and tumour, hepatic vessels and tumour, spleen, colon cancer), BTCV's 13 abdominal organs, KiTS19 kidney and tumour, SegTHOR's thoracic organs at risk | nnU-Net v1 `Generic_UNet` | CC BY-NC 4.0 |
| [MRSegmentator](https://github.com/hhaentze/MRSegmentator) (Häntze et al., *Radiology* 2025) | 40 structures on MR and CT, five folds | nnU-Net v2 | Apache-2.0 repository, weights in its GitHub release |
| [lungmask](https://github.com/JoHof/lungmask) (Hofmanninger et al., *Eur Radiol Exp* 2020) | R231 (left / right lung), LTRCLobes (five lobes), their fusion `LTRCLobes_R231`, R231CovidWeb | 2-D U-Net, slice by slice | Apache-2.0 |
| [MONAI model zoo](https://github.com/Project-MONAI/model-zoo/tree/dev/models/wholeBody_ct_segmentation) `wholeBody_ct_segmentation` | 104 structures (the TotalSegmentator v1 table), 1.5 and 3 mm | `SegResNet` | Apache-2.0 |
| [CT-FM](https://huggingface.co/project-lighter/whole_body_segmentation) (Pai et al., 2025) | 117 structures (the TotalSegmentator v2 table), a foundation model fine-tuned | `SegResNetDS` | Apache-2.0 |
| [VISTA-3D](https://huggingface.co/nvidia/NV-Segment-CT) (He et al., CVPR 2025), automatic mode | 117 classes (`everything`), or its seven lesion classes | `SegResNetDS2` + class head | NVIDIA Open Model License |
| [NV-Segment-CTMR](https://huggingface.co/nvidia/NV-Segment-CTMR) | VISTA-3D trained on CT and MR: 117 CT classes, 50 MR body classes, a 132-structure brain parcellation (skull-stripped T1) | the same network | NVIDIA non-commercial licence |
| [FennecSeg](https://github.com/pycadd/FennecSeg) (Mokhtari & Mokhtari, arXiv:2611.38223) | nine compact models, one small network per group of structures: abdomen (14), thorax (7), spine (26), ribs (26), skeleton (11), muscles (10), vessels (14), organs (9), limbs (28) | nnU-Net's `ResidualEncoderUNet` (24 to 320 features), run by FennecSeg's own pipeline | Apache-2.0 |
| Your own | any nnU-Net v2 model folder added in the model manager | nnU-Net v2 | whatever its authors set |

Six of the FennecSeg models also feed FennecLens, the estimate of a
patient's age, sex, weight and height from the CT
([body-estimates.md](body-estimates.md)).

The same registry also feeds the body contour tool ([body-contour.md](body-contour.md));
VISTA-3D's *point* mode and nnInteractive are the interactive tools of
[interactive-segmentation.md](interactive-segmentation.md).

## The models

`seg_cli --list` prints the table below, with what is still to download
for the model folder given.

| Key | Modality | Classes | Download | What |
|---|---|---|---|---|
| `total_fast` | CT | 117 | 135 MB | TotalSegmentator v2, 3 mm - the default |
| `total` | CT | 117 | 1.17 GB | v2, 1.5 mm: five sub-models (organs, vertebrae, cardiac, muscles, ribs) |
| `total_fastest` | CT | 117 | 135 MB | v2, 6 mm preview |
| `total_v3_fast`, `total_v3`, `total_v3_fastest` | CT | 117 | 242 MB, 1.77 GB, 132 MB | v3 (organs, cardiac and muscles retrained on 1830 subjects) |
| `total_v3_small_fast`, `total_v3_small` | CT | 117 | 242 MB, 1.77 GB | v3's residual-encoder `small` networks |
| `total_mr_fast`, `total_mr`, `total_mr_fastest` | MR | 50 | 126 MB, 464 MB, 45 MB | TotalSegmentator MRI, any sequence |
| `mrsegmentator`, `mrsegmentator_fold0` | CT, MR | 40 | 1.15 GB | five folds averaged, or the first alone |
| `body_fast`, `body`, `body_mr_fast`, `body_mr` | CT / MR | 2 (CT: + `body`, `skin`) | 43-233 MB | body and trunk; the body contour tool's guides; on CT also TotalSegmentator's derived `body` and `skin` |
| `lung_vessels` | CT | 4 | 365 MB | airways, lung arteries and veins (cropped to the lungs) |
| `lung_vessels_LEGACY` | CT | 2 | 231 MB | the `lung_vessels` task before TotalSegmentator 2.13: lung vessels, trachea and bronchi (cropped to the lungs) |
| `lung_nodules` | CT | 2 | 900 MB | lung nodules (residual encoder, cropped to the lungs) |
| `pleural_pericard_effusion` | CT | 3 | 369 MB | pleural and pericardial effusion, five folds |
| `trunk_cavities` | CT | 4 | 233 MB | thoracic, abdominal, pelvic cavities, mediastinum |
| `breasts` | CT | 1 | 234 MB | |
| `liver_vessels`, `liver_segments`, `liver_lesions` | CT | 2, 8, 1 | 365 MB each | cropped to the liver; segments in Couinaud numbering |
| `kidney_cysts` | CT | 2 | 365 MB | |
| `abdominal_muscles` | CT | 22 | 249 MB | |
| `head_glands_cavities`, `headneck_bones_vessels`, `head_muscles`, `headneck_muscles`, `oculomotor_muscles`, `craniofacial_structures` | CT | 7-23 | 365-595 MB | the head and neck set; `headneck_muscles` is two sub-models |
| `teeth` | CT | 77 | 597 MB | every tooth (FDI), jaws, canals, pulp (ToothFairy3, CBCT-trained); cropped to the teeth `craniofacial_structures` finds |
| `cerebral_bleed`, `ventricle_parts` | CT | 1, 12 | 460, 368 MB | |
| `hip_implant` | CT | 1 | 368 MB | |
| `vertebrae_body`, `vertebrae_pp` | CT | 2, 24 | 234 MB | vertebral bodies and discs; `vertebrae_pp` numbers them with the `total` vertebrae |
| `vertebrae_pp_refined` | CT | 24 | 468 MB | `vertebrae_pp` grown by 2 mm and cut to the bodies `vertebrae_body` finds: sharper borders, both models' time |
| `vertebrae_mr`, `liver_segments_mr`, `liver_lesions_mr` | MR | 25, 8, 1 | 231-358 MB | |
| `brain_aneurysm` | MR (TOF) | 1 | 1.17 GB | five folds; **CC BY-NC 4.0, non-commercial** |
| `lungmask_r231`, `lungmask_lobes`, `lungmask_r231covid` | CT | 2, 5, 2 | 124 MB each | robust to dense pathology and low dose |
| `lungmask_lobes_r231` | CT | 5 | 249 MB | upstream's `LTRCLobes_R231`: the lobes inside R231's lungs, lung the lobe model leaves out handed to the lobe it borders most; runs both networks |
| `monai_wholebody`, `monai_wholebody_lowres` | CT | 104 | 75 MB each | 1.5 mm and 3 mm; includes heart chambers, myocardium, pulmonary artery |
| `ctfm_wholebody` | CT | 117 | 349 MB | |
| `vista3d`, `vista3d_lesions` | CT | 132 | 872 MB | VISTA-3D asked for 117 classes, or for its lesion classes; one download for both |
| `nv_ctmr_ct`, `nv_ctmr_mr`, `nv_ctmr_brain` | CT, MR, MR (T1, skull-stripped) | 117, 50, 132 | 872 MB | NV-Segment-CTMR's three label sets; one download for all three; **non-commercial** |
| `msd_liver`, `msd_lung`, `msd_pancreas`, `msd_hepatic_vessel`, `msd_spleen`, `msd_colon` | CT | 1-2 | ≈250 MB each | nnU-Net v1, Medical Segmentation Decathlon: liver + tumour, lung tumour, pancreas + tumour, hepatic vessels + tumour, spleen, colon cancer; **CC BY-NC 4.0** |
| `btcv_abdomen`, `kits19`, `segthor` | CT | 13, 2, 4 | ≈250 MB each | nnU-Net v1: BTCV abdominal organs, KiTS19 kidney + tumour, SegTHOR oesophagus, heart, trachea, aorta; **CC BY-NC 4.0** |
| `heartchambers_highres` | CT | 7 | ≈235 MB | licensed: myocardium, atria, ventricles, aorta, pulmonary artery at 1.5 mm, cropped to the heart and cleared outside heart, aorta and IVC (dilated 10 mm), as upstream |
| `coronary_arteries`, `aortic_sinuses` | CT | 1, 4 | ≈235 MB each | licensed, 0.7 mm, cropped to the heart |
| `coronary_arteries_LEGACY` | CT | 1 | ≈235 MB | licensed: the coronary model before TotalSegmentator 2.13 |
| `aorta_annulus`, `aortic_dissection`, `pulmonary_artery_landmarks` | CT | 2, 2, 7 | ≈1.2 GB each | licensed, five folds |
| `renal_arteries`, `tissue_types`, `tissue_4_types`, `appendicular_bones`, `thigh_shoulder_muscles`, `face` | CT | 1-18 | ≈235 MB each | licensed |
| `brain_structures` | CT | 16 | ≈235 MB | licensed, cropped to the brain |
| `tissue_types_mr`, `appendicular_bones_mr`, `thigh_shoulder_muscles_mr`, `face_mr` | MR | 1-18 | ≈235 MB each | licensed |
| `fennec_abdomen14` | CT | 14 | 72 MB | FennecSeg 0.3.0: spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenals, oesophagus, duodenum, aorta, IVC, portal and splenic veins; pieces under 337.5 mm³ removed |
| `fennec_thorax7`, `fennec_spine26`, `fennec_ribs26`, `fennec_skeleton11` | CT | 7, 26, 26, 11 | 72 MB each | FennecSeg 0.1.0: lung lobes, trachea and heart; C1 to L6 and the sacrum; ribs, sternum and costal cartilages; skull, humeri, scapulae, clavicles, femurs, hip bones |
| `fennec_muscles10`, `fennec_vessels14`, `fennec_organs9`, `fennec_limbs28` | CT | 10, 14, 9, 28 | 72 MB each | FennecSeg 0.1.0: glutei, deep back muscles, iliopsoas; the thoracic and iliac vessels; brain, spinal cord, thyroid, bowel, bladder, prostate, kidney cysts; arm, hand, leg and foot bones |
| `custom_<name>` | CT or MR | from `dataset.json` | converted, not downloaded | an nnU-Net v2 folder you added |

The **licensed TotalSegmentator models** download from TotalSegmentator's
licence server with your licence number (a licence is free for
non-commercial use, see the TotalSegmentator page). Enter it once in the
model manager (or in the Windows setup); it is kept in your own
`viewer_settings.txt` as `totalsegmentator_licence` and nowhere else, never
logged, never part of an error message. Their sizes are estimates: the
server publishes none. Without a number they are listed but cannot be
downloaded.

The **nnU-Net v1 models** are published one archive per task, about 5 GB
each (every configuration, five folds, optimizer states). The engine takes
one network out of it, `3d_fullres` fold 0 with its plans and
post-processing, by HTTP range requests; a server that does not answer them
gets the whole archive downloaded once and unpacked the same way.

## Using it in the viewer

The **🔬 Auto-segmentation** section of the *Structure auto tools* module
(*Modules ▶ Structure auto tools*, right panel, F10; the workspace is the
module's **Workspace A / B** row; the sections share one layout, see
[architecture.md](architecture.md#the-tool-windows-and-the-modules)):

* **Model** - one list. The first entry, *TotalSegmentator CT, 117
  structures*, opens its own three choices below it: **Weights** v2 or v3,
  the resolution (3 mm, 1.5 mm, 6 mm, each with what it still has to
  download) and, for v3, the **small network**. Every other model is an
  entry of its own under its group (*MR whole body*, *Body outline*,
  *Thorax*, *Abdomen*, *Head and neck*, *Bones*, *Brain*, *MR* (the MR
  task models: vertebrae, liver segments), *Licensed
  (TotalSegmentator)*, *Tumours and organs (nnU-Net v1)*, *Lungs
  (lungmask)*, *Whole body (SegResNet)*, *VISTA-3D*, *NV-Segment-CTMR
  (VISTA-3D, CT and MR)*, *Your nnU-Net models*), with its modality and
  class count;
  the line under the list says what it does, its family, its licence and
  its download.
* **Sub-models** - for a model made of several networks (the 1.5 mm
  `total` models, `total_mr`, `headneck_muscles`): each can be left out;
  *organs* + *cardiac* alone takes a fifth of the full set's time.
* A **⚠** line when the model was trained on another modality than the
  displayed series (an MR model on a CT, say: it runs, the answer is
  rarely useful), and when the weights are for non-commercial use.
* **Run on** - shown only when the displayed series is a phase of a 4D
  group: *the displayed series*, or *every phase of <group> (n)*; see
  below.
* **TotalSegmentator options** - the options of its command line that
  apply to the model chosen ([below](#totalsegmentators-options-and-tools)):
  *Only these structures* (a `total` model: `--roi_subset`, names typed,
  checked as typed), *Robust crop (3 mm model)*, *Run on the body's region
  only*, *Remove pieces up to … mm³*, and for the CT body models *Add the
  body and skin masks*.
* **Options ▸ Compute** - *Auto* (GPU when available, else CPU), *GPU*, or
  *CPU*. **Options ▸ Model folder** - the root every engine downloads into
  (`%LOCALAPPDATA%\RustDICOMStation\models` on Windows,
  `~/.local/share/RustDICOMStation/models` on Linux, by default; persisted
  as `models_dir` in `viewer_settings.txt`).

The section opens on the model for the displayed series' modality:
TotalSegmentator CT 3 mm for a CT, `total_mr` 3 mm for an MR.

**▶ Segment** runs in the background; the buttons become a progress row
(device, bar, message, **Cancel** - effective during download, conversion
and between inference tiles), mirrored in the sidebar. When the run lands,
the module is switched on, the panel opened, and the section unfolds on its
**Results** fold, at its end: the facts of the run and any notes from it (a
crop model that found nothing, a modality mismatch), every structure found
as a tick list with its volume and the mean value inside it (`*` where it
reaches within three voxels of the image's edge and may be cut off;
*All* / *None*), and what the checked ones become. A **Statistics** row
saves TotalSegmentator's `statistics.json` of the run (mean or median, the
edge structures included or not, the extra figures, the values scaled to 0-1
or as they are) for a run on one series; a run of *Only these structures*
gives those it was run with, whatever is typed since. While the fold waits,
the ticked classes are drawn over the views of the workspace the run was on,
in their colours (for a run over a 4D group, the phase on screen), so what
*Add* will keep is seen before it is kept; ticking and unticking redraws
them at once, and nothing is in the study until *Add*:

* **Output ▸ segments** - ordinary editable segmentations in the
  segmentation series bound to the displayed image series: brush/erase/grow
  correction, live 3D view, per-structure colours from a curated
  anatomical palette; exports as DICOM SEG.
* **Output ▸ RT structures** - contours in an RT structure set, and **no
  segments**: what a planning system reads. A second row picks the set -
  any set of the workspace, or **➕ new structure set** with a name of its
  own (blank means *Auto-segmentation*). The structures get the RT ROI
  Interpreted Type `ORGAN`; a name already in the set gets a `(2)` suffix.
* **Output ▸ both** - the segments, and contours made from them.
* **Name structures by AAPM TG-263** - each structure that has a TG-263
  name ([below](#tg-263-names)) lands under it (`Lung_L`, `Kidney_R`,
  `VB_T07`); the list shows both names. A structure set built from two
  models then reads as one.

**Add …** files the checked structures that way and **Discard** drops the
run; either way the fold goes, until the next run brings it back. The
masks are extracted and their contours traced in the background (one scan
of each label map fills every checked structure's mask), under the same
progress row with its **Cancel**, which files nothing; the interface stays
live meanwhile, and the result is filed when that work lands. With
*RT structures* only, the masks are dropped as soon as they are traced -
on a 4D group one phase at a time - so only the contours are held.

Materialize only what you need: every mask is a full-volume voxel map
(≈ 35 MB at 512 × 512 × 133). If the workspace is switched or modified
during a run, or between the run and *Add* landing, the result is
discarded with a message rather than applied to the wrong volume - checked
by the series it was made on, its lattice and its frame of reference, so a
phase of the same size stepped to meanwhile (the 4D player, the tree) is
not taken for it; a structure set picked for the contours is found again
by its identity, and a locked one is not written into.

### Running on every phase of a 4D group

With *Run on ▸ every phase of <group>*, the run visits the phases in
temporal order - the displayed one from memory, so too every phase the 4D
player holds (a group just played is segmented with no series read
again), the others loaded from their files - and runs the same model on
each; the progress row reads
`Phase 30% (4/10): ...` and the bar covers the whole group. One *Results*
fold then lists **every class any phase found**, with its mean volume
over the phases that have it, and the checked classes are filed **on each
phase under the same names**:

* as segments, in the segmentation series already bound to that phase, or
  in a new one called `<group> <phase>`;
* as contours, in the structure set drawn on that phase, or in a new set
  called `<group> <phase>` when the phase has none - which is the layout a
  planning system expects of a 4DCT, one set per phase.

A class a phase did not find lands nowhere on that phase. The phases stay
linked to their series by UID, so the tree files each result under its
phase, the 4D player steps through them, and the motion pipeline
([motion-4d.md](motion-4d.md)) can take the per-phase structures from
there. Cancelling stops at the current phase and files nothing: a 4D
result with phases missing is not one result.

The same *Run on* row is on **Body contour** and **Prompt segmentation**;
**Slice propagation** and **Interactive segmentation** stay single-series
tools, their prompts being drawn on one series.

### The model manager

*Tools ▶ 📦 Downloaded models* lists every download of every engine under
its engine's folder, grouped as the section groups them, with its modality,
its licence (non-open licences in the warning colour), its size and its
state: *ready*, *partial*, or not there. Rows can be downloaded, removed,
or stripped of the source checkpoint once the converted cache exists.
**⬇ Download open-licence only** fetches the Apache-2.0 and MIT models and
skips the rest; **⬇ Download all missing** fetches everything (the licensed
TotalSegmentator models only once a licence number is set; see
[export-and-tools.md](export-and-tools.md#model-manager)).

Two rows above the list:

* **TotalSegmentator licence number** - a masked field (*Show* reveals it)
  and **Keep**, which stores it in your settings file; the licensed models'
  ⬇ buttons are greyed out until there is one.
* **Your nnU-Net v2 models** - **➕ Add a model folder** takes a trained
  nnU-Net v2 model: a training folder as nnU-Net writes it
  (`<trainer>__<plans>__<configuration>/` with `plans.json`,
  `dataset.json` and `fold_<k>/checkpoint_final.pth`, or
  `checkpoint_final.safetensors` from nnU-Net 2.9.0 on), or the dataset
  folder above it when it holds one training. It joins the model list
  under *Your nnU-Net models* as `custom_<dataset name>`, with the classes
  of its `dataset.json`, every fold it has ensembled, CT or MR by its
  channel name. The network has to be one this engine builds (a 3-D plain
  or residual-encoder U-Net, one input channel, labels rather than
  regions); a folder that is not is listed with *not usable* and the
  reason. The folder is only read: its weights are converted into
  `custom/<key>/` of the model folder on first use. The image is fed in
  the `[S, A, R]` orientation TotalSegmentator's models are trained in,
  which is also the array nnU-Net 2.9.0 reads a new dataset into (its
  default reader, `SimpleITKIOWithReorient`, turns every image to RAS);
  a model trained before 2.9.0 on images stored in other orientations
  relies on its mirroring augmentation.

## Weights and where they come from

Every model is downloaded on first use (or from the model manager) from the
place its authors publish it, over TLS with the **operating-system
certificate store** (a clinical TLS-inspection proxy's CA installed
system-wide is honoured), and converted once:

| Engine folder | Source | What is kept |
|---|---|---|
| `totalsegmentator/<model>/` | TotalSegmentator's GitHub releases (`v2.0.0-weights` ... `v3.0.0-weights`), one zip per nnU-Net dataset | `plans.json`, `fold_k.safetensors` per fold |
| `mrsegmentator/<model>/` | MRSegmentator's GitHub release `v1.2.0` (`weights.zip`, five folds) | the same |
| `lungmask/` | lungmask's GitHub release `v0.0` (`.pth` in PyTorch's pre-1.6 format) | `unet_*.safetensors` |
| `monai_wholebody/` | `MONAI/wholeBody_ct_segmentation` on Hugging Face (`model.pt`, `model_lowres.pt`) | `*.safetensors` |
| `ctfm/` | `project-lighter/whole_body_segmentation` on Hugging Face | its `model.safetensors`, read as it is |
| `vista3d/` | `nvidia/NV-Segment-CT` on Hugging Face | its `model.safetensors`, read as it is |
| `vista3d/ctmr/` | `nvidia/NV-Segment-CTMR` on Hugging Face | the same |
| `totalsegmentator/<model>/` (licensed) | TotalSegmentator's licence server, a zip per model for your licence number | `plans.json`, `fold_k.safetensors` |
| `nnunet_v1/<model>/` | Zenodo record 4003545, one network taken out of each task's archive | `plans.json` (rewritten from `plans.pkl`), `postprocessing.json`, `model.safetensors` |
| `custom/<key>/` | a model folder of yours | `plans.json`, `fold_k.safetensors` |

The conversion is native: `nn/pickle.rs` reads PyTorch's zip checkpoints and
its older pickle-stream format (a minimal pickle machine: persistent storage
ids, `_rebuild_tensor_v2`, `_rebuild_from_type_v2`, `_rebuild_parameter`,
shapes, strides, offsets), `nn/cache.rs` the `safetensors` checkpoints of
nnU-Net 2.9.0 (the checkpoint dict as JSON in the tensor
`__nnunet_checkpoint_state__`, each tensor a reference to a stored one,
aliases stored once), the format being told by the file's first bytes, and
the state dict is written as `safetensors`.
`nn/pyobj.rs` reads plain pickles with numpy values (nnU-Net v1's
`plans.pkl`) as JSON, and `nn/remote_zip.rs` reads single members of a
remote zip through range requests. A TotalSegmentator v3 zip holds two trainings side
by side; the folder the model names is taken. Later runs read only the
cache. For **air-gapped machines**, run (or download in the model manager)
on a connected machine and copy the engine folder.

## How each family runs

### nnU-Net (TotalSegmentator, MRSegmentator)

A model is data: a task (`autoseg/total.rs`, and `autoseg/tasks.rs`
generated from TotalSegmentator's `map_tasks_config.py` and
`map_to_binary.py` at the upstream commit named in its header) lists its
sub-models with the label table each maps into, its folds, its tile step,
its crop rule and its post-processing. The network itself is rebuilt from
each model's `plans.json` - the nnU-Net 2.0/2.1 format and the
`architecture` format of 2.2 and later, any configuration, `inherits_from`
resolved - as a `PlainConvUNet` or a `ResidualEncoderUNet`.

1. **Crop cascade.** A task with crop classes first runs a coarse model on
   the whole scan - the 6 mm `total` model, the 3 mm one where upstream asks
   for a robust crop, the 3 mm `total_mr` model for MR tasks, the 6 mm body
   model for `body_trunc`, `craniofacial_structures` for `teeth` - and
   keeps the bounding box of the named classes, widened by 20 mm (in whole
   voxels, clamped to the scan). The task then runs on that box only and
   its labels are pasted back. A crop model that finds none of its classes
   ends the run with an empty result and a note, as upstream does.
2. **Canonical orientation.** Axes permuted and flipped to the order the
   model was trained in: `[S, A, R]` for TotalSegmentator, `[S, P, L]` for
   MRSegmentator.
3. **Resampling** to the model's spacing, trilinear, with
   `scipy.ndimage.zoom`'s endpoint-aligned coordinates (TotalSegmentator's
   resampler), including its int32 truncation. Where upstream resamples
   twice (a task with its own `resample` value, `lung_nodules`), this
   engine goes to the plans' spacing in one step.
4. **Normalization** per model: CT models clip to the training set's
   [0.5, 99.5] HU percentiles and z-score with its mean and standard
   deviation; MR models z-score against the image itself.
5. **Sliding windows** with nnU-Net's tiling - step 0.8 of the patch for
   `total` and `total_mr`, 0.5 for every other task, as upstream - and
   Gaussian importance weighting (σ = patch/8). Several folds are an
   ensemble: their logits are summed in the accumulator. The accumulator is
   a ring buffer along the leading axis, one row taller than the patch, and
   for models with many classes at fine resolution also split into strips
   across the second axis, so its memory stays under 3 GB whatever the
   scan - or under a quarter of the memory the system has free, when that
   is less (read on Linux, Android and Windows; a tablet, or a busy
   workstation: the 3 mm `total` model then runs in two or three strips, a
   little slower, with the same labels). Where the folds' features are
   fewer than the classes (one 117-class network at 32 features; not a
   part of `total` with two dozen classes), the ring holds the features
   the network's last 1×1×1 layer reads and that layer runs once per
   finished row: 3.7 times less memory and readback for the same sums, in
   another order (the *feature ring* of nnU-Net 2.9.0's streaming
   predictor; `RDS_LOGIT_RING=1` keeps the logits, for comparing).
6. **Exact export** onto the scan's grid, row by row as the ring finishes
   them (`autoseg/export.rs`): each scan voxel's class scores are the
   trilinear interpolation of the eight model voxels around it (the
   Gaussian-weighted mean of the windows' logits there, at the inverse of
   the resampling's map), and its label the largest - the argmax of the
   scores resampled to the scan as a whole, which is what nnU-Net's own
   predictor does, computed from two rows at a time. Voxels whose eight
   neighbours agree on their best class by a margin no weighting can
   overturn skip the per-class sums. This is the export of Isensee et al.,
   *Segment Everything, Materialize Nothing* (arXiv:2611.27630), as
   nnU-Net 2.9.0's `nnUNetv2_predict_streaming` and TotalSegmentator's
   streaming release run it; their paper measures 0.5 to 0.9 Dice points
   gained over the nearest-neighbour map. `seg_cli --export nearest` keeps
   the older path: the argmax on the model grid, each scan voxel given the
   nearest model voxel's label, as TotalSegmentator up to 2.18 does (and
   the labelling rules of step 8 on the model grid, before that map).
7. **Label merging** of sub-models into the task's table, later sub-models
   winning at overlaps (TotalSegmentator's order).
8. **Post-processing** where the task has it, on the scan's grid:
   `body` keeps the largest trunk piece and drops small extremity islands;
   `vertebrae_pp` renumbers the vertebral bodies from the `total`
   vertebrae they touch.
9. **On the scan's grid**, for the tasks that have it: upstream's
   `remove_outside` (`heartchambers_highres`: labels outside heart, aorta
   and inferior vena cava of the crop model, dilated by 10 mm in whole
   voxels of the mean spacing with the 6-neighbourhood, are cleared), and
   an nnU-Net v1 model's own `postprocessing.json` (below).

**nnU-Net v1 models** (`autoseg/v1.rs`) run through the same steps. v1's
`Generic_UNet` is v2's `PlainConvUNet` under other names, with one
difference: each decoder stage convolves with the kernel of the encoder
stage one level deeper than v2 takes (they differ when the first stage's
kernel is anisotropic, `1 × 3 × 3`), which the rewritten plans carry. The
checkpoint's tensors are renamed, and the bias-free transposed
convolutions and heads get zero biases. Its `plans.pkl` (a Python pickle with numpy values) is
rewritten as a v2 `plans.json` with an explicit architecture: the last
stage of `plans_per_stage` (what v1's `3d_fullres` trains on), features
doubling from `base_num_features` up to 320, `conv_per_stage` convolutions
per stage, the CT normalization constants. The 0.5 window step and the
training's `postprocessing.json` are v1's (the largest 6-connected piece of
the listed classes kept, or only pieces under the minimum volume dropped,
on the scan's grid as v1 does it). Three things are this engine's rather
than v1's, and documented as such: the scan is reoriented to `[S, A, R]`
(v1 does not reorient; its mirroring augmentation makes the networks
indifferent to flips), resampling is trilinear (v1: third-order in-plane,
nearest across thick slices), and the patches are not mirrored (v1
averages eight mirrored predictions by default). One fold runs where v1
ensembles five.

### lungmask

Every axial slice (the scan in `[S, P, L]` axes, as SimpleITK hands it to
lungmask after `DICOMOrient("LPS")`) is clipped to [-1024, 600] HU, cropped
to the body (a threshold, binary morphology and the largest components, all
with scipy's and skimage's conventions), resized to 256 × 256 and
segmented. The stack is then cleaned in 3-D - stray pieces handed to the
neighbour they touch most, each label kept as its largest 26-connected
piece with its voids filled - and every slice's answer is resized back into
its body box.

`lungmask_lobes_r231` is upstream's `LTRCLobes_R231`: LTRCLobes and R231
both run; lung R231 finds and the lobe model leaves unlabelled becomes a
spare label, everything outside R231's lungs is cleared, and the same
clean-up runs once more on the scan's own grid with every spare piece
handed to the lobe it borders most. Upstream skips a neighbour whose
*piece number* (not its label) equals the spare label; the port keeps that
quirk, since the point is the reference's answer.

### MONAI whole body and CT-FM

`segresnet/`: the bundle's or the model card's pipeline. MONAI whole body:
RAS orientation, 1.5 or 3 mm spacing (MONAI's `Spacing`, first-voxel
aligned), z-score over nonzero voxels then [-1, 1], 96-cubed windows with
overlap 0.25 and edge-replicated padding, Gaussian weights centred as MONAI
centres them, nearest back. CT-FM: `[S, P, L]` axes, HU -1024..2048 to
[0, 1], cropped to the foreground, 96 × 160 × 160 windows with overlap
0.625, the largest component of each label kept.

### VISTA-3D automatic

`vista3d.rs`: resampled to 1.5 mm in the scan's own axis order, cropped to
the voxels above 0 HU with a 10-voxel margin, HU -963.8..1053.7 to [0, 1],
reoriented to RAS; 128-cubed windows with uniform weights, overlap 0.25,
edge-replicated padding. For every class asked for, its learned embedding
(through the class head's MLP) is dotted with the features of every voxel;
a voxel takes the class with the largest positive logit.

NV-Segment-CTMR runs the same network with its own weights and the three
differences of its pipeline (`vista3d_pipeline.py` of the repository):
intensities scaled between the cropped image's 1st and 99th percentiles
(numpy's linear interpolation) instead of the HU window, 192 × 192 × 128
windows, and the label set by modality - `CT_BODY` (the 117 classes),
`MRI_BODY` (50) or `MRI_BRAIN` (classes 214-345, for a skull-stripped T1).
Its class ids reach 345, so its output labels are numbered in the order the
classes are asked for, and the class table says which is which.

Both compute the logits 16 classes at a time and read each piece back before
the next: over a 192 × 192 × 128 window the logits of 117 classes are 2.2 GB,
more than a graphics card gives one buffer, a piece 302 MB, and the 48
feature maps they come from 906 MB. `nv_ctmr_ct` on the bundled 70 % phase
(24 windows) takes 2.1 minutes on an RTX 4070, in 8.1 GB of its memory (4.1
minutes in a run that began with 7.8 of the card's 12 GB in use), and 26 to
30 minutes on an i9-14900K; 4 of 34.9 million voxels differ between the two.

### FennecSeg

`crates/rds-engines/src/fennec/`, after `fennecseg/inference.py` of the
`fennecseg` library 0.4.0. The network is nnU-Net's residual-encoder U-Net,
assembled by `autoseg::net` from the package's `weights.safetensors` (whose
tensor names `fennec::manifest` maps back onto nnU-Net's) and run on the CPU
or the GPU like any nnU-Net model; everything around it is FennecSeg's own:

* the scan in nibabel's closest canonical orientation, `[R][A][S]` (not
  TotalSegmentator's `[S][A][R]`), its spacing read as the NIfTI header
  stores it (`float32`);
* used as it is when every axis is within 1% of 1.5 mm, otherwise resampled
  by PyTorch's trilinear interpolation (`align_corners=False`) to
  `round(n · s / 1.5)` voxels;
* cropped to the voxels above -500 HU with an 8-voxel margin; the window
  and z-score of the model's `model.json`; a crop shorter than the patch
  padded at its end with its smallest value;
* windows of 160 voxels at a step of 0.8 (starts rounded half to even, as
  Python rounds), and the **softmax probabilities** of each window, not its
  logits, summed under a Gaussian (sigma = patch / 8, centred at
  (p - 1) / 2);
* at the model's spacing, the argmax of the sums; resampled, the mean
  probabilities sampled at every scan voxel's place on the model grid
  (`grid_sample`, bilinear, border padding; `(j + 0.5) · L / N - 0.5`), the
  argmax there, through the streaming export of the nnU-Net models
  (`autoseg::export`, fed this map), so the probabilities of the whole scan
  are never held;
* pieces smaller than the model's `min_component_mm3` removed, by 26-connected
  component (`fennec_abdomen14`: 337.5 mm³; `fennec_organs9`: the brain,
  bladder and prostate only).

The models are downloaded once from the official Hugging Face repository
(`amine0110/fennecseg`), each at the immutable tag of its release, into
`<models>/fennecseg/fennecseg-<name>-v<version>/`, the layout the reference
library itself uses for a local model folder. `tests/data/fennec-ops.*`
holds the reference library's own labels of two synthetic CTs (one at the
model's spacing, one resampled) for a small network of the same
architecture; the engine's tests hold its pipeline to them (at most one
voxel in a thousand may differ, where two classes tie to the rounding; none
does today).

## Compute engines

**CPU.** The nnU-Net family runs on hand-written kernels
(`autoseg/cpu.rs`): convolution as per-output-slice im2col + pure-Rust SIMD
GEMM (the `gemm` crate), parallel over slices with rayon, tiled so the
im2col block stays in cache; transposed convolutions, instance norm and
LeakyReLU fused or hand-rolled. The other families are written against
`burn` and run on its pure-Rust `ndarray` backend, but their convolutions
go through the same GEMM kernels (`nn/fastconv.rs`: any kernel, stride and
padding, and SegResNetDS's 3 × 3 × 3 stride-2 transposed convolution as
eight sub-pixel convolutions), and lungmask's whole network has a CPU path
of its own (`unet2d/cpu.rs`) - burn's backend spent seconds per batch in
its bilinear upsampling alone. lungmask segments the bundled 133-slice
CT in 7.4 minutes on two throttled cores (LTRCLobes; PyTorch: 4.2 minutes on
one core with oneDNN).

**GPU.** The same networks through
[burn](https://github.com/tracel-ai/burn)'s **wgpu** backend: Vulkan / DX12 /
Metal, so NVIDIA, AMD, Intel and Apple GPUs, with **no CUDA toolkit or
vendor SDK**. *Auto* probes for a usable adapter with a self-test and falls
back to the CPU. The GPU path is optional at build time (`gpu` cargo
feature, on by default).
Through the WGSL compiler burn has only its direct convolution (its
implicit-GEMM kernels need cooperative-matrix instructions WGSL lacks), at
about 0.9 TFLOPS on an RTX 4070, so the nnU-Net networks do not use it:
every convolution wider than a voxel runs as im2col and burn's tiled matmul,
a few output slices at a time so its extra memory stays at a few hundred
megabytes whatever the patch (a GPU without that room runs out of memory,
and under *Auto* the run goes on on the CPU), and
every transposed convolution as one matmul and a permutation
(`autoseg/gpu.rs`). The products are the direct kernel's, summed in another
order; the bundled CT's labels are unchanged voxel for voxel at 3 and 1.5 mm.
`RDS_GPU_CONV=direct` brings burn's kernels back, for comparing. The first
run of a model on a new GPU, or at a new patch size, autotunes its kernels
(10 to 15 s more); the choice is cached in the user's cache folder (`cubecl/autotune`
there: `%LOCALAPPDATA%\cubecl` on Windows; `target/autotune` when run
through cargo) and later runs start tuned.

The SegResNet family (MONAI whole body, CT-FM, VISTA-3D, NV-Segment-CTMR)
convolves through the same matmul (`nn/fastconv.rs`, where it lives), and its
3 × 3 × 3 stride-2 transposed convolution as one 2 × 2 × 2 convolution with
eight times the channels and a permutation. A layer whose input is over
640 MB is padded a few slices at a time and its output written in place, so
that no copies of either are held. A 192 × 192 × 128 window of
NV-Segment-CTMR takes 5 s on an RTX 4070 where burn's kernels took 18 s, and
the labels of the bundled CT are the same, voxel for voxel. What stays with
burn's direct kernel (the 1 × 1 × 1 convolutions, and all of them under
`RDS_GPU_CONV=direct`) ends its submission when it is over 4 billion
multiply-adds, instead of waiting for the 32 kernels burn would put into one:
Windows resets a graphics card that a single submission keeps busy for two
seconds, and at that window one such 3 × 3 × 3 convolution takes 0.65 s, the
last transposed one 1.3 s.

### Run times

The bundled phase-0 CT (512 × 512 × 133, 0.98 × 0.98 × 3 mm) on an Intel
i9-14900K (32 threads) and an NVIDIA RTX 4070 (Vulkan), the model's kernels
already autotuned, timed with `RDS_AUTOSEG_TIMES` (release 0.12.12 against
0.12.11; the labels of both are the same, voxel for voxel, on either device):

| model | windows | CPU 0.12.11 | CPU 0.12.12 | GPU 0.12.11 | GPU 0.12.12 |
|---|---|---|---|---|---|
| `total_fast` (3 mm, the default) | 8 | 9.6 s | 8.6 s | 11.5 s | 5.5 s |
| `total_v3_fast` (3 mm) | 8 | 13.0 s | 12.0 s | 11.7 s | 5.5 s |
| `total` (1.5 mm, five parts) | 240 | 316 s | 298 s | 393 s | 145 s |

The network is over 90 % of every run, its 3 × 3 × 3 convolutions most of
that (on the CPU 254 of the 298 s at 1.5 mm). Everything around it is small:
downloading and converting the 135 MB of `total_fast` once 3.5 s (on a
fast line), loading the series 0.06 s, resampling and mapping back 0.02 s, reading the
weights from the cache 0.03 to 1.2 s, the weighted accumulation 0.35 s at
3 mm and 3 s at 1.5 mm, the argmax 0.1 and 0.6 s, the masks 0.05 s. On the
GPU, reading the logits back (16 classes at a time) was what was left
beside the convolutions: 1.6 s of the 3 mm run. Since 0.12.17 the 117-class
models sum the network's 32 features instead (the feature ring): 0.36 s of
readback, 0.10 s of accumulation instead of 0.37 s, 0.10 s for the head
on the finished rows, the run 4.9 to 5.6 s instead of 6.0 to 6.2 s with the
same labels (one voxel of 35 million differs, at a tie). The exact export
onto the scan's grid takes 0.22 s of the 3 mm run, where the argmax and the
nearest map took 0.1 s.

What was made faster without changing a label: the convolutions on the GPU
(above); on the CPU the upsampling, written straight into the concatenation
it feeds and reading its input in place, the skip connections copied on
every core, the 1 × 1 × 1 head reading its input in place rather than
through an im2col copy, and the accumulator's finished rows cleared in
parallel. The window overlap is a trade, not a free gain: TotalSegmentator's
step of 0.8 patch at 1.5 mm is 48 windows per part on this CT, a step of 1.0
(no overlap) 27, which takes the GPU run from 145 to 83 s but moves 0.3 % of
the voxels (mean Dice 0.964 against the default, small vessels and bowel
0.82 to 0.87), so the step stays upstream's.

## Validation

Every port is checked against its reference implementation:

* **TotalSegmentator `total`, v2** - on the bundled phase-0 CT the full
  pipeline agrees with the official Python TotalSegmentator at **mean Dice
  0.9995 across 90 structures** (worst 0.992); a single preprocessed patch
  reproduces the 3 mm checkpoint's logits to 1 × 10⁻⁴ with 100 % argmax
  agreement; CPU and GPU engines gave bit-identical labels over a full run.
  Those comparisons are of the nearest-neighbour export, TotalSegmentator
  2.18's (`--export nearest`).
* **The exact export** - its unit tests hold it to the argmax of the scores
  of a whole volume interpolated without streaming, voxel for voxel, in one
  strip and in many, and on a scan whose grid is the model's to the plain
  argmax; the feature ring labels as the logit ring does but for ties
  closer than the rounding. On the bundled CT (0.98 × 0.98 × 3 mm) with the
  3 mm `total` model, it and the nearest export find the same 90
  structures and differ on 6.7 % of the labelled voxels, all at borders:
  mean Dice 0.916 between the two over the 87 structures of 1000 voxels or
  more, the thin ones lowest (`rib_right_12` 0.80), the large ones' centres
  within 0.1 voxel of each other and their volumes within 3 % (6 % for a
  few). That is the border a 3 mm model draws at the scan's own resolution
  instead of in 3 mm steps; the paper's measurement of what it gains
  against manual labels is at 1.5 mm, 0.5 to 0.9 Dice points.
* **v3** - the plain and the residual-encoder 3 mm checkpoints reproduce
  PyTorch's logits to 1.4 × 10⁻⁴ and 1.3 × 10⁻³ (5 × 10⁻⁶ of the logit
  range), argmax identical. v2 and v3 agree at mean Dice 0.95 over the 90
  structures both find, v3 big and small at 0.92: two trainings, not a port.
* **Task models and the crop cascade** - against TotalSegmentator 2.18 on
  the same CT (Python run with the same weights): see the table below.
* **TotalSegmentator's options and tools** - their pieces are held to
  upstream's own functions, run verbatim out of its sources on small grids
  (`tests/data/totalseg-ops.json`): `remove_small_blobs_multilabel`,
  `refine_vertebrae_pp_with_body_mask` (an anisotropic grid, where the
  ellipsoid is uneven), `extract_skin` and `get_basic_statistics` in six
  variants agree voxel for voxel and number for number, and fold 0 of each
  modality classifier set, read from TotalSegmentator's own files, gives the
  margins an independent evaluation of the same files gives. On the bundled
  phase-0 CT (RTX 4070): upstream's refinement applied in Python to this
  engine's `vertebrae_pp` and `vertebrae_body` labels reproduces its
  `vertebrae_pp_refined` with no voxel different, and only in the LAS
  orientation (every other flip of the axes differs by 6 000 to 12 000
  voxels). The ROI subset `liver, spleen, heart` at 1.5 mm ran in 12.5 s
  against 65.6 s for the organs and cardiac sub-models on the whole scan,
  at Dice 0.994, 0.988 and 0.985 against that run; at 3 mm in 3.0 s against
  5.5 s, the heart at 0.947 - it reaches the top of the box the 6 mm model
  gives it plus 20 mm, and the slices there differ (0.98 well inside the
  box, 0.58 in the last six), the edge effect upstream's robust crop
  addresses. The body crop at 3 mm leaves the organs' centroids within half
  a voxel of a whole-scan run. `--remove_small_blobs` (200 mm³) cleared 334
  voxels of the 3 mm `total` result; the body model's derived `body` is its
  two classes' union to the voxel. The modality of the CT: CT, all five
  classifiers, in 1.3 s with the download.
* **lungmask** - R231, LTRCLobes and their `LTRCLobes_R231` fusion on the
  same CT, against lungmask 0.2.21 in Python: **every voxel identical**
  (34.9 million, all three).
* **MONAI whole body, CT-FM, VISTA-3D** - with their published weights,
  against the same pipelines written with MONAI 1.6's own transforms and
  sliding-window inferer and PyTorch, on a 288 × 288 × 70 block of the
  bundled CT (200 × 200 × 70 where the Python run of the whole block did
  not fit 8 GB): see the table. Networks of the exact architectures with
  random weights reproduce MONAI to 1 × 10⁻⁴ as well
  (`tests/data/zoo-nets.safetensors`), and MONAI's `Spacing`,
  `ScaleIntensityRange`, `CropForeground`, `KeepLargestConnectedComponent`
  and sliding-window placement are unit tested against values MONAI
  produced.
* **MONAI whole body, the bundle's order.** The bundle inverts the softmax
  probabilities to the scan's grid (bilinear) and takes the argmax there;
  the port takes the argmax on the 1.5 mm grid and maps labels back by
  nearest neighbour, because 105 channels of probabilities on a scan's grid
  would need more than 10 GB. Against the bundle's own order the 46
  structures over 1000 voxels agree at mean Dice 0.971 (worst 0.942, a rib):
  the difference is at boundaries, between 3 mm slices.

| Model | Classes found | Mean Dice | Worst | Notes |
|---|---|---|---|---|
| `liver_segments` | 8 | 0.9999 | 0.9998 | cropped to the liver the 6 mm `total` finds, the same crop as upstream's (264 × 233 × 48) |
| `vertebrae_pp` | 18 | 1.0000 | 0.9997 | with the upstream relabelling of touching vertebrae; on a 256 × 256 in-plane crop of the CT around the spine (the Python run of the whole image did not fit the 8 GB machine) |
| `trunk_cavities` | 4 | 0.9975 | 0.9943 | new-format plans; every differing voxel lies within two voxels of a cavity's border, where the network is least certain |
| `total_mr_fast` | 32 | 0.9995 | 0.9986 | the MR model run on the CT, to compare the ports, not the anatomy |
| `monai_wholebody` | 52 | 1.0000 | 0.9993 | published `model.pt`; MONAI's transforms and inferer, argmax then nearest back as the port does; 99.997 % of the labelled voxels identical |
| `vista3d` | 63 | 1.0000 | 1.0000 | published NV-Segment-CT weights; the bundle's transforms and `SlidingWindowInfererAdapt` settings; every voxel identical |
| `ctfm_wholebody` | 53 | 0.9969 | 0.9091 | published weights; the 34 structures over 1000 voxels at mean 0.9994, worst 0.9963 (the worst row is a rib of 6 voxels); the Python run kept its logits in float16 to fit 8 GB |
| VISTA-3D point mode | 1 | 1.0000 | 1.0000 | one click in the pulmonary artery, `point_based_window_inferer` and `keep_components_with_positive_points`: the same 122 063 voxels |

**nnInteractive** with its published weights: the network on a 96-cubed
patch of the same CT with a point prompt, against PyTorch through
nninteractive 2.6.0's own loader, agrees to 0.011 on logits of range 640
(1.7 × 10⁻⁵), the argmax differing at one voxel of 884 736 (the `#[ignore]`d
test `nninteractive::tests::published_weights_match_pytorch`, with
`RDS_NNINTERACTIVE_ROOT` and `RDS_NNINTERACTIVE_PROBE`). The session around
it is the one checked voxel for voxel against nninteractive's own; a full
192-cubed session on the CPU needs more memory than the 8 GB validation
machine, in Python as in Rust.

**nnU-Net v1**: a `Generic_UNet` built by nnunet 1.7.1 the way its
`nnUNetTrainerV2` builds one (anisotropic first stage), saved as a `.model`
with a protocol-4 `plans.pkl`, runs through the conversion and the plans
rewrite to the same logits (`autoseg::v1::tests`). That test found the one
architectural difference between v1 and v2 (the decoder's kernels, above).
No published v1 archive was reachable from the validation machine.

`lung_nodules` (the residual-encoder L network at a 192-cubed patch) has no
row: on the same CT the Rust run takes upstream's lung crop and the same 36
windows and stays within 2.5 GB, but PyTorch's CPU run needed more memory
than the 8 GB validation machine had, so there is no reference to compare
with. Its network is the one validated on v3's residual-encoder
checkpoints. The remaining differences in the table are voxels on
structure boundaries, where last-bit differences in the arithmetic decide
between two nearly equal logits.

Unit tests pin the window positions (nnU-Net's and MONAI's), the
resampling conventions, the crop box and the post-processing to reference
values; `tests/autoseg.rs` assembles miniature plain and residual-encoder
networks from synthetic tensors with the checkpoint key naming; an
`#[ignore]`d end-to-end test runs the real 3 mm model against the bundled
example data:

```
RDS_AUTOSEG_MODELS=path/to/models/totalsegmentator \
  cargo test --release --test autoseg -- --ignored
```

## TotalSegmentator's options and tools

What TotalSegmentator 2.18's command line and its helper commands offer
beyond the model itself, and where this port has each. The engine side is
`autoseg::task::TaskOptions` (the run), `autoseg::stats` (statistics),
`autoseg::modality` (the modality classifiers) and `autoseg::post` (the
label rules); the front ends share `workflow::totalseg`.

| TotalSegmentator | Here |
|---|---|
| `--roi_subset a b ...` | viewer *Only these structures*; `seg_cli --roi-subset a,b`; MCP `segment_organs` `roi_subset`; workflow *Find the organs' region first* |
| `--roi_subset_robust`, `--robust_crop` | *Robust crop (3 mm model)*; `--roi-subset-robust`, `--robust-crop`; `robust_crop` |
| `--body_seg` | *Run on the body's region only*; `--body-seg`; `body_seg` |
| `--remove_small_blobs [mm3]` | *Remove pieces up to*; `--remove-small-blobs [MM3]`; `remove_small_blobs_mm3` |
| `body.nii.gz`, `skin.nii.gz` (`--no_derived_masks`) | the CT body models' classes 3 and 4; `--no-derived-masks`; `derived_masks` |
| `--statistics`, `--stats_aggregation`, `--stats_include_incomplete`, `--statistics_extra`; the Python API's `statistics_normalized_intensities` | Results fold *Statistics*; `--statistics FILE` ..., `--stats-normalized`; MCP `statistics` ..., `stats_normalized` |
| `totalseg_get_modality [-n]` | *Image information ▸ Modality by the image*; `seg_cli --modality [--normalized]`; MCP `estimate_modality` |
| `totalseg_info`, `--list-tasks`, `--list-classes`; MCP `get_class_options` | `seg_cli --list`, `--classes KEY`, `--find NAME`; MCP `list_models`, `model_classes` |
| `--report` | `seg_cli --report FILE` |
| tasks `vertebrae_pp_refined`, `lung_vessels_LEGACY`, `coronary_arteries_LEGACY` | model keys of the same names |
| `--fast`, `--fastest`, `--model_size small`, `--device`, `-l`, `--higher_order_resampling` | the model keys, *Compute*, the model manager's licence number, the exact export |

**The ROI subset** (`--roi_subset`, the `total` models only, CT and MR, v2
and v3): the structures are named by the model's class names or their
TG-263 names, and a name that is neither is refused before anything is
downloaded, with the closest class (`'livr' (did you mean 'liver'?)`, as
upstream's `difflib` suggestion). A coarse model runs first on the whole
scan - the 6 mm `total` of the task's generation, the 3 mm one with a robust
crop, the 3 mm MR model for MR always - the scan is cut to the bounding box
of the structures there, widened by 20 mm, and the model runs on that box;
of the five 1.5 mm sub-models only those that predict one of the
structures run (liver and heart: organs and cardiac), and every other
label is cleared. On the bundled CT, `liver, spleen, heart` at 1.5 mm runs
two sub-models on a fifth of the scan (see *Validation* below). As
upstream, the crop applies at 3 and 6 mm too, and the borders near the box
can differ slightly from a run on the whole scan.

**The crops.** `--robust_crop` swaps the 6 mm crop model of every task
cropped by it (and of a ROI subset) for the 3 mm one; a task cropped by
another task (`teeth`) or by the body model keeps its own. `--body_seg`
runs a CT task with no crop of its own (the `total` models, the body-free
tasks) on the box of the body the 6 mm body model finds, widened by 3 mm;
it is ignored for MR, as upstream ignores it.

**Small pieces** (`--remove_small_blobs`): every six-connected piece of
any class with at most `mm3 / voxel volume` voxels goes (200 mm³ when no
volume is given), after the task's own rules and on the same grid - the
scan's after the exact export, the model's with `--export nearest`, as
2.18 does it; for the other families on the scan's grid.

**Derived masks.** The CT body models (`body`, `body_fast`) add upstream's
`body` (trunk and extremities together) and `skin` (`extract_skin`: the body
grown by one voxel, less that eroded three times, between -200 and 250 HU,
pieces of five voxels or fewer removed). They overlap the label map's two
classes, so they ride beside it (`AutosegResult::extra`) and land like any
structure.

**`vertebrae_pp_refined`** runs `vertebrae_pp` and `vertebrae_body`, grows
each vertebra by 2 mm into the background through upstream's ellipsoid and
cuts it to the vertebral bodies (`refine_vertebrae_pp_with_body_mask`). That
ellipsoid is not symmetric when 2 mm is not a whole number of voxels
(`np.ogrid[-r:r+1]`), so the result depends on the direction of the axes;
it runs in the LAS orientation `dicom2nifti` gives TotalSegmentator's NIfTI
of a DICOM series, as 2.18 does.

**Statistics** (`autoseg/stats.rs`, `get_basic_statistics`): for every class
of the task (or of its ROI subset), in its order, the volume in mm³ (voxels
times the product of the spacings in `float32`, a NIfTI header's) and the
mean value inside (or the median), to five decimals; a class within three
voxels of any face of the image gets zeros as possibly incomplete unless
the edge ones are asked for; the extra figures are the voxel count, the
standard deviation, minimum and maximum, the centroid and the inclusive
bounding box. Normalised, the whole image is scaled to 0..1 by its own
minimum and maximum before any value is taken, for images whose values have
no fixed scale, such as MR. Two documented differences: they are computed on
the scan's own grid whatever the model's resolution (2.18 computes them on
the 3 mm grid for `--fast`; its streaming release on the input's grid, as
here), and the centroid and box are indices of the series' own grid
`[i, j, k]` (column, row, slice), not of TotalSegmentator's reoriented NIfTI.

**Modality by the image** (`autoseg/modality.rs`, `totalseg_get_modality`):
five XGBoost classifiers, one per fold, vote CT or MR on the image's mean,
standard deviation, minimum and maximum; with *by the structures* (`-n`,
for rescaled images) on the medians of the image scaled to 0..1 inside 16
structures the 3 mm MR model finds (taken on the scan's grid here, on the
3 mm grid upstream). The classifiers are TotalSegmentator's own files
(Apache-2.0, XGBoost UBJSON read by `nn/ubjson.rs`, under 1 MB), downloaded
once from its repository at a fixed commit into
`totalsegmentator/modality_classifiers/`. The answer comes with the share of
folds that give it and whether the header's Modality agrees.

**Not ported**, and why:

* the reports (`totalseg_spine_report`, `totalseg_aorta_report`,
  `totalseg_pulmonary_report`) and `totalseg_evans_index`: measurement
  pipelines of their own (vertebral heights and fracture grading;
  centrelines, diameters and curved planar reformations; an ANTs
  registration to a brain atlas), the aorta report on licensed models - each
  a project of its own, left for a decision;
* `totalseg_get_body_stats`: its CNN is served by the licence server only
  (and needs a licence); FennecLens's open estimates of age, sex, weight and
  height are in the same module ([body-estimates.md](body-estimates.md));
* `totalseg_get_phase` (contrast phase): marked legacy upstream in favour
  of the body statistics; its regressors are pickled XGBoost models;
* `--radiomics`: PyRadiomics' shape and first-order features after its own
  B-spline resampling to 3 mm; matching it is a project of its own;
* `--preview`, `--save_lowres`, `--save_probabilities`, `--force_split`,
  `--nr_thr_*`, `--v1_order`, `--crop_path`, NIfTI output and the usage
  statistics: tied to upstream's Python pipeline and files, or to memory
  limits the streamed accumulator does not have; the viewer shows the
  result live, on the scan's grid;
* the models of the unreleased `totalseg_v3` branch (the single 117-class
  `total`, new `total_mr`, body and tissue models, open `renal_arteries` /
  `aortic_dissection`), whose weights are public on the `v3.0.0-weights`
  release but whose tasks are not in a release yet.

## Command-line tools

```
# list the models (and what each still has to download)
cargo run --release --example seg_cli -- --list [--models ROOT]

# segment: labels .bin + class table and organ list .json
cargo run --release --example seg_cli -- <dicom_dir> <out_prefix> \
    [--model KEY] [--models ROOT] [--device auto|gpu|cpu] [--parts organs,cardiac,...]
    [--export exact|nearest]
    [--roi-subset a,b,...] [--roi-subset-robust a,b,...] [--robust-crop] [--body-seg]
    [--remove-small-blobs [MM3]] [--no-derived-masks]
    [--statistics FILE] [--stats-aggregation mean|median] [--stats-include-incomplete]
    [--statistics-extra] [--report FILE]

# a model's classes (label, name, TG-263 name, sub-model); the models that segment a structure
cargo run --release --example seg_cli -- --classes total
cargo run --release --example seg_cli -- --find liver,Kidney_L

# CT or MR, by the image (TotalSegmentator's totalseg_get_modality)
cargo run --release --example seg_cli -- --modality <dicom_dir> [--normalized]

# dump one preprocessed patch + its logits (for numerical comparison)
cargo run --release --example autoseg_probe -- <dicom_dir> <models_dir> \
    total_3mm <out_prefix>
```

With `RDS_AUTOSEG_TIMES=1` set, every nnU-Net run prints where its time
went to stderr when it ends (`autoseg/timing.rs`): the download check, the
device, the resampling, the weights, the normalization, and inside the
sliding window the patch extraction, the network (split into its
convolutions, norms, upsampling and head on the CPU, its encoder and
decoder and its head with the readback on the GPU), the accumulation, the
head of a feature ring, the argmax or the export onto the scan's grid and
the wait for the GPU, then the merge, the post-processing and (for the
nearest export) the map back; `seg_cli` adds the series' loading and the masks built from the
labels. The table under [Run times](#run-times) was measured that way.

`autoseg_cli` is the older name of `seg_cli` and takes the same arguments
(and the older `--variant fast3|highres|...` names). The MCP server's
`segment_organs` takes `model` (any key above, default `total_fast`) and
TotalSegmentator's options, `list_models` returns the table,
`model_classes` the class tables and the models of a structure, and
`estimate_modality` the modality by the image ([mcp.md](mcp.md)); the
workflow node *Auto segmentation* has a `model` parameter and the options
([workflows.md](workflows.md)).

## TG-263 names

`zoo/tg263.rs` maps every model's class names to the AAPM TG-263 standard
nomenclature where one exists: organs (`Liver`, `Kidney_L`, `Lung_LUL`,
`Bowel_Small`), vessels (`A_Aorta`, `V_Venacava_I`), bones and muscles,
vertebrae (`VB_C1` ... `VB_L5`, `VB_S1`) and ribs (`Rib01_L` ... `Rib12_R`). The
different spellings of the models meet in one name: TotalSegmentator's
`lung_upper_lobe_left`, MRSegmentator's `left_lung` (a whole lung) and
VISTA-3D's `left lung upper lobe` land as `Lung_LUL`, `Lung_L` and
`Lung_LUL`. Classes with no TG-263 equivalent (`costal_cartilages`,
`autochthon_left`) keep their model name.

## The 117 classes of `total`

Global label ids follow TotalSegmentator v2's `class_map["total"]`:

| Ids | Group (1.5 mm sub-model) | Structures |
|---|---|---|
| 1-24 | organs | spleen, kidney R/L, gallbladder, liver, stomach, pancreas, adrenal gland R/L, lung upper/lower lobe L, lung upper/middle/lower lobe R, esophagus, trachea, thyroid, small bowel, duodenum, colon, urinary bladder, prostate, kidney cyst L/R |
| 25-50 | vertebrae | sacrum, S1 (v3: L6), L5-L1, T12-T1, C7-C1 |
| 51-68 | cardiac | heart, aorta, pulmonary vein, brachiocephalic trunk, subclavian artery R/L, common carotid artery R/L, brachiocephalic vein L/R, left atrial appendage, superior/inferior vena cava, portal + splenic vein, iliac artery L/R, iliac vena L/R |
| 69-91 | muscles | humerus L/R, scapula L/R, clavicula L/R, femur L/R, hip L/R, spinal cord, gluteus maximus/medius/minimus L+R, autochthon L/R, iliopsoas L/R, brain, skull |
| 92-117 | ribs | ribs left 1-12, ribs right 1-12, sternum, costal cartilages |

The other models' tables are in the engine sources (`autoseg/tasks.rs`,
`autoseg/total.rs`, `unet2d/mod.rs`, `segresnet/mod.rs`, `vista3d.rs`), each
with its upstream reference.

## Licensing and citation

The weights keep their publishers' licences; the viewer downloads them at
the user's request and never redistributes them. TotalSegmentator's open
tasks, MRSegmentator, lungmask, MONAI and CT-FM are Apache-2.0
(`brain_aneurysm` is CC BY-NC 4.0, non-commercial); VISTA-3D is under the
NVIDIA Open Model License (commercial use allowed, with attribution and its
conditions). For non-commercial use only: the nnU-Net v1 models (CC BY-NC
4.0, and the licences of the challenge data they were trained on),
NV-Segment-CTMR (NVIDIA's non-commercial licence), and TotalSegmentator's
licensed models without a commercial licence. FennecSeg's code and weights
are Apache-2.0 (trained on the TotalSegmentator dataset, CC BY 4.0, and
`fennec_limbs28` also on ENHANCE.PET, CC BY 4.0). The section and the model
manager say which applies, in the warning colour when it is not an open
licence.

Cite the model you use: Wasserthal et al., *TotalSegmentator: Robust
Segmentation of 104 Anatomic Structures in CT Images*, Radiology: AI 2023
(<https://doi.org/10.1148/ryai.230024>); D'Antonoli et al.,
*TotalSegmentator MRI*, Radiology 2025; Häntze et al., *MRSegmentator*,
Radiology 2025; Hofmanninger et al., Eur Radiol Exp 4, 50 (2020); Pai et al.,
*CT-FM*, 2025; He et al., *VISTA3D*, CVPR 2025; Mokhtari & Mokhtari,
*FennecSeg: Compact CT Segmentation Models that Match TotalSegmentator at a
Fraction of the Compute*, arXiv:2611.38223; and Isensee et al., *nnU-Net*,
Nature Methods 2021 (<https://doi.org/10.1038/s41592-020-01323-z>).

## Troubleshooting

* **"no usable GPU (...)"** - no graphics adapter could run the networks.
  The inference device is opened by the program itself
  (`crates/rds-engines/src/nn/device.rs`), not left to `burn`: every
  adapter of every backend the platform has is tried in turn (the backend
  of *Settings > Graphics backend* first, then Vulkan and DirectX 12 on
  Windows, Vulkan on Linux and Android, Metal on macOS and iOS), each is
  proved with a small convolution and matrix product, and the message
  names every adapter tried and what stopped it (no adapter, a refused
  device request, the panic text of the driver, the shader compiler or
  burn's kernels). OpenGL, when it is the backend chosen, fails that test:
  burn's reductions need float atomics it does not have. *Auto*
  silently uses the CPU; forcing *GPU* reports the message. If the whole
  program will not start, that is the related and more common failure - a
  Windows machine advertising a Vulkan driver that cannot create a device;
  see [viewer.md](viewer.md#graphics-backend).
* **"GPU inference failed (backend panic: ...)"** - the device opened but a
  network did not run on it; the text after the colon is what the backend
  said (often a buffer larger than the GPU allows: a phone or tablet GPU
  binds far less memory at once than a desktop one). The CPU runs the same
  networks. When an nnU-Net model (TotalSegmentator and the like), a
  FennecSeg model, VISTA-3D or NV-Segment-CTMR runs out of GPU memory under
  *Auto*, the run goes on on the CPU by itself and the device it names says
  so. *"Parent device is lost"* is the driver having reset the card, on
  Windows after two seconds in one submission ([above](#compute-engines));
  the GPU then stays unusable until the program is started again.
* **A second run ran out of GPU memory where the first did not** (before
  0.12.9) - every run left the memory of the threads it ran on held on the
  GPU; the memory of a thread that ended is now given back by the next one
  to use the device (`nn::device::memory`). `seg_cli --repeat N` runs a
  model N times in one process and prints what the GPU still holds after
  each run.
* **Download fails behind a proxy** - the downloader uses the OS trust
  store, so an inspection proxy's CA installed system-wide is honoured;
  Hugging Face also rate-limits anonymous downloads now and then: retry, or
  fill the engine folder by hand.
* **A task found nothing** - its crop model did not find the organ it
  crops to (no liver in a head CT); the results dialog says so.
* **Memory** - the 3 mm `total` model peaks around 2-3 GB for a thorax CT;
  the 1.5 mm models, VISTA-3D and the 1.5 mm MONAI model need several GB
  more, and each materialized mask ≈ volume-size bytes.
* As with everything in this viewer: research and QA use - not a medical
  device, not for clinical decision-making.
