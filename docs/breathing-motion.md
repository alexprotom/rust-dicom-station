# Breathing motion from one CT

A 4DCT predicted from a single chest CT: ten breathing phases, written as CT
series of the study in a 4D group, with the CT's structures on every phase.
The motion comes from MONAI-Physio's lung motion model, re-implemented here
in Rust.

**It is predicted, not acquired.** The model has learned the *average*
breathing of eleven patients, given the shape of the lungs. It knows
nothing about how deep or how regularly this patient breathes, nor whether a
tumour is fixed to the chest wall. Use it to try a 4D workflow on a patient
who has no 4DCT, for teaching, for figures, for testing software. Do not
take margins from it. Every series, structure set and report made this way
says so.

## Using it

*Modules ▶ Image generation ▶ Breathing motion* (right panel, F10), on the
displayed series of the module's workspace, a chest CT in Hounsfield units
that shows all five lobes.

* **Phase of this CT** - 0 % is full inhale, 50 % about full exhale. Filled
  in when the series is a phase of a 4D group; otherwise 70 %, near the end
  of exhale, which is where the model starts from and the best guess for a
  free-breathing CT.
* **Lobes from** - TotalSegmentator at 1.5 mm (the default) or 3 mm, or the
  CT's own structures: the five lobes by TotalSegmentator's names
  (`lung_upper_lobe_left` ...), TG-263's (`Lung_LUL` ...) or those of
  VISTA-3D and NV-Segment-CTMR (`left lung upper lobe` ...), so lobes
  corrected by hand are used as they were corrected.
* **Carry the CT's structures onto every phase** and **The lobes as
  structures of every phase** - one new structure set per phase. A lobe that
  is among the CT's structures already is not filed twice.
* **Moves with the lungs** - tick a lung tumour here. The lobes leave a
  tumour out; one the lung encloses moves in any case, but one that lies
  against the chest wall or the mediastinum counts as part of it and stands
  still unless it is named.
* **The lungs slide along the chest wall** - on, the ribs and the spine stay
  where they are. Off, they are dragged along with the lungs, as in the
  reference's plain pipeline.

**▶ Predict breathing** takes a minute or two. The result:

* ten CT series under `<data folder>/derived/<study UID>/<series UID>/`, on
  the source's frame of reference, named `Predicted breathing 30% from
  <source description>`, Image Type `DERIVED\SECONDARY`, with a
  DerivationDescription that says how they were made and that they are not a
  measurement;
* a structure set per phase, *Predicted 30%*;
* one 4D group, *Predicted breathing (10 phases)*, kept apart from a real
  4DCT of the same patient, in the workspace and when the files are loaded
  again.

The CT stays on screen; click a phase in the data tree to show it. From then
on the group is a 4D group like any other: *Image playback* plays it,
*Structure motion* measures it, propagation runs onto its phases, *Export
DICOM* writes it, and *Save ▶ Structures as surfaces* offers its ten phases as
one animated OpenUSD file ([export-and-tools.md](export-and-tools.md)).

The section then shows the run's **cautions**, if any: lungs cut off by the
scan, a lung shape unlike the training patients', a model that follows the
lobes poorly. Below them is how far each structure travels; one at 0.0 mm
lies outside the lobes and was not named as moving.

Elsewhere:

* **MCP**: `predict_breathing` ([mcp.md](mcp.md)).
* **Workflows**: the *Predicted breathing* step
  ([workflows.md](workflows.md)), whose group feeds *Motion and ITV* and
  *Propagate to 4D group*.
* **Command line**: `cargo run --release --example breathing_cli`; the
  arguments, among them `--out`, `--validate` and `--register`, are in its
  header.

## How it works

1. **Lobes.** The five lobes are segmented on the CT.
2. **Shape.** A statistical lung model (194,010 vertices, six modes) is laid
   on the lobes: an affine registration of the surfaces, then the six shape
   coefficients, each held within 3.5 standard deviations. The model's
   surface is then drawn onto the patient's lobes, so that the motion starts
   from the patient's own lung surface.
3. **Motion.** A graph network (PhysicsNeMo's MeshGraphNet: three message
   passing steps, 128 features) takes the coefficients and the phase and
   gives a displacement for every vertex, relative to the 70 % phase. For a
   CT of another phase the motion is the difference of two predictions.
4. **Field.** The displacements are spread into the volume by a normalised
   Gaussian (σ 10 mm). With sliding on, the part that runs along the chest
   wall stops at it.
5. **Images.** The CT is warped through the field, linearly, -1000 HU where
   nothing was scanned. Structures are carried through the same field.

The code is `crates/rds-engines/src/lungmotion/` (the shape model and the
network) and `crates/rds-domain/src/breathing/` (the fit, the field, the
series). It follows MONAI-Physio at commit `506e41b`.

**Where it differs from the reference.**

* The lobes come from TotalSegmentator; the reference uses NV-Segment-CTMR,
  whose licence is non-commercial. On P102 its lobes gave no better motion
  ([below](#validation)). To use them, segment the CT with that model first
  and choose the CT's own structures.
* The affine step pairs the surfaces' points both ways, the reference one
  way. One-way pairing with an exact least-squares step shrank the model
  (10.2 mm mean distance to the lobes instead of 5.6), so it was not taken.
* The model's surface is drawn onto the lobes at the end. The reference has
  a deformable stage for that (uniGradICON), and calls the surface without
  it no substitute; this is a simpler replacement for the same purpose.
* Sliding is on by default here and optional there.

## Validation

**The network.** The Rust network reproduces, to under 0.001 mm on the real
weights, a PyTorch version written from PhysicsNeMo's layer definitions. That
version is a transcription; PhysicsNeMo itself was not run.

**The fit.** The reference's own registration and shape code, run on the same
lobes with small stand-ins for its mesh library, ends at 5.36 mm mean and
15.5 mm at the 95th percentile between model and lobes; this one at 5.60 and
16.0. The coefficients differ (the shape modes and the affine step can stand
in for each other); the predicted motion between the two starting points
differs by 0.6 mm on average at full inhale and 0.4 mm at exhale.

**A real 4DCT.** P102 of TCIA's 4D-Lung ([example-data.md](example-data.md)),
which is not one of the eleven training patients. Only its 70 % phase was
given to the model; the other nine phases were predicted and compared with
the ones that were acquired. In brackets, the same measure when nothing
moves, that is, when the 70 % CT is taken for every phase. The field error is
against RDS's own deformable registration of the acquired phases, inside the
lungs.

| Phase | Field error, median (mm) | Field error, 95th percentile (mm) | Lobe surfaces apart (mm) | Error inside the lungs (HU) | Lung volume, predicted / acquired (cm³; the CT: 4186) |
|---|---|---|---|---|---|
| 0 % | 2.0 (2.6) | 4.6 (6.9) | 2.1 (2.6) | 88 (114) | 4360 / 4409 |
| 10 % | 1.4 (1.6) | 3.8 (4.8) | 1.9 (2.1) | 73 (85) | 4303 / 4339 |
| 20 % | 1.1 (1.3) | 2.8 (3.5) | 1.8 (1.7) | 60 (70) | 4258 / 4270 |
| 30 % | 1.0 (1.4) | 2.9 (3.5) | 1.6 (1.6) | 55 (69) | 4195 / 4199 |
| 40 % | 1.1 (1.5) | 3.3 (4.0) | 1.6 (1.7) | 56 (70) | 4142 / 4149 |
| 50 % | 1.3 (1.6) | 3.4 (4.7) | 1.6 (1.7) | 61 (74) | 4112 / 4106 |
| 60 % | 1.0 (1.1) | 2.3 (3.4) | 1.6 (1.7) | 51 (61) | 4125 / 4096 |
| 80 % | 1.0 (1.1) | 2.3 (3.4) | 1.5 (1.7) | 54 (67) | 4252 / 4279 |
| 90 % | 1.9 (2.3) | 4.1 (6.7) | 1.9 (2.4) | 81 (106) | 4340 / 4374 |

So by the field and by the image the lungs as a whole are nearer the acquired
phase than an unmoved CT in every phase, most of all near full inhale, and
their volume follows the acquired one to about 1 %.

**Single structures are another matter.** The mean distance between a
structure's predicted and its contoured centroid, over the phases:

| Structure | Peak to peak, acquired | Peak to peak, predicted | Mean error | Mean error, standing still |
|---|---|---|---|---|
| Tumour, named as moving | 2.5 mm | 3.5 mm | 1.4 mm | 0.8 mm |
| Markers A to D, named as moving | 3.7 to 4.0 mm | 1.2 to 2.9 mm | 1.1 to 1.5 mm | 1.3 to 1.5 mm |
| Left lung | 2.6 mm | 4.1 mm | 1.7 mm | 1.1 mm |
| Right lung | 4.0 mm | 6.4 mm | 1.2 mm | 1.6 mm |
| Carina, heart, oesophagus | 5.0 to 11.1 mm | 0 | 2.4 to 5.0 mm | the same |

**For this patient's tumour the prediction is worse than assuming that it
stands still.** The amplitude is right to 1 mm, but the tumour moves little
and not in step with the average patient. The mediastinum is held still by
the sliding and is not predicted at all; heart motion is out of scope.

These are the numbers of one patient who breathes shallowly. They say that
the implementation works and what size of error to expect; they do not say
how it does on another patient. Repeat it on your own 4DCT:

```bash
cargo run --release --example breathing_cli -- data-test/TCIA_4D-LUNG/P102/4DFBCT+RTS \
    --validate --register --moves Tumor_c70
```

(`--moves` takes the names on the CT it starts from; the markers' rows were
made with `MarkerA_c70` to `MarkerD_c70` named too.)

**Starting from another phase, and from the reference's lobes.** The same
comparison with the 0 % phase (full inhale) as the only CT, and both with
the lobes of NV-Segment-CTMR in place of TotalSegmentator's
(`--fit-lobes nv_ctmr_ct`; the scoring stays inside TotalSegmentator's
lungs). Means over the nine predicted phases:

| | Field error, median (mm) | Field error, 95th percentile (mm) | The worst phase's (mm) | Error inside the lungs (HU) |
|---|---|---|---|---|
| From 70 %, TotalSegmentator | 1.30 | 3.3 | 4.6 | 64 |
| From 70 %, NV-Segment-CTMR | 1.30 | 3.3 | 4.5 | 64 |
| From 70 %, nothing moves | 1.60 | 4.5 | 6.9 | 80 |
| From 0 %, TotalSegmentator | 2.01 | 4.6 | 6.6 | 77 |
| From 0 %, NV-Segment-CTMR | 2.06 | 4.5 | 6.4 | 79 |
| From 0 %, nothing moves | 2.33 | 7.1 | 11.2 | 87 |

*From full inhale the prediction is weaker*: the 95th percentile passes 5 mm
from 30 % to 60 %, and at 90 %, next to the CT, it is no better than an
unmoved CT. *The choice of lobes hardly matters*, although the two models'
lobe surfaces lie 2.6 to 2.8 mm apart. NV-Segment-CTMR took half an hour a
scan on the CPU for this comparison and takes 2.1 minutes on an RTX 4070,
TotalSegmentator 8 s there, so TotalSegmentator stays.

The variants tried on P102: without sliding the lungs come out the same and
the ribs move; without drawing the surface onto the lobes the 95th
percentiles are slightly worse; the 3 mm lobes are slightly worse at full
inhale (91 HU against 88).

## Limits

* Give it a CT near the end of exhale (70 %, where the model starts) if there
  is a choice: on P102 the errors from a full-inhale CT were larger.
* All five lobes must be on the scan: a patient after a lobectomy cannot be
  done. Lungs cut off at the scan's end are done, with a caution.
* The training set is eleven lung cancer patients of one hospital. A lung
  shape far from theirs is reported as a caution, and the motion is then
  extrapolated.
* At the largest motion a few places at the sliding surface fold over
  themselves (some 170 nodes of the field at P102's 0 % phase, none with sliding
  off), and a narrow groove in the lungs' outline can fill in.
* Only the lungs' motion is predicted: not the heart's, and the abdomen
  below the diaphragm moves only as far as the field reaches from the lungs.

## Weights and licensing

The model is one asset of MONAI-Physio's release 2026.07.1,
`physicsnemo_mgn_lung_motion.zip`. Only the four members needed are read from
it, 53 MB of 97, on first use or from *Tools ▶ Downloaded models*, into
`<models>/monai_physio/`; nothing is redistributed with RDS.

MONAI-Physio's code is Apache-2.0. **The release states no licence for the
weights**, so the model manager lists them as undeclared, beside SegVol's:
ask the authors before using them beyond research. The Windows installer does
not offer them. They were trained on
TCIA's 4D-Lung collection (Hugo et al., 2016; CC BY 3.0). The lobes come from
TotalSegmentator (Apache-2.0), to be cited as in
[auto-segmentation.md](auto-segmentation.md).
