# DICOM export, structures as surfaces, pictures of the views, model manager, anonymizer and test data

The segmentation engines ([auto-segmentation.md](auto-segmentation.md),
[segvol.md](segvol.md), [medsam2.md](medsam2.md)), structure
[propagation](propagation.md) and [DRR generation](drr.md) are modules
(sections of the right panel); the *Tools* menu holds the local
[patient archive](pacs.md), the posture model and the tools below. Each has
its own document. Export writes a folder; the archive writes into the
application's own store, with the same DICOM writer underneath - see
[pacs.md](pacs.md) for when to reach for which.

## Where saving lives

Everything that writes something out is in the **Save** menu of the menu bar
(*File* keeps opening data, clearing a workspace and *Quit*):

| Entry | What it writes |
|---|---|
| 💾 Export DICOM | the window below: any patients, studies, series and objects as DICOM |
| 📤 Save to the PACS ▸ | a workspace's new structure sets and segmentations into this station's PACS ([pacs.md](pacs.md)) |
| 💾 Save image | a picture of the screen: a row, all rows, or one pane ([below](#saving-a-picture-of-the-views)) |
| ⛶ Image of one pane ▸ | the same dialog, on the pane picked |
| ◎ Structures as surfaces ▸ | the structures and segments on show as STL, OBJ or OpenUSD, and a 4D group's phases as one animated OpenUSD layer ([below](#structures-as-surfaces)) |
| ◌ 2D contours as presentation state ▸ | a planar structure set as a GSPS ([planar-2d.md](planar-2d.md)) |
| 🖊 Planar image with contours burned in ▸ | a planar image with its 2D contours drawn into its pixels ([below](#2d-contours-burned-in)) |

The last two are there only when the workspaces hold 2D contours. The data
tree saves one object the same ways: every series, study, structure set,
segmentation series, dose, plan, planar image and planar structure set has
**💾 Save as DICOM...** in its right-click menu, which opens *Export DICOM*
with only that one ticked (`ExportPlan::select_only`), so its names and UIDs
are on screen before anything is written. A planar image takes the planar
structure sets drawn on it along, and a planar structure set the images it
is drawn on. A planar image's menu has **💾 Save ▸** with *As DICOM*, *With
contours burned in (DICOM)* and *As PNG* (its own resolution, as the pane
shows it, with the contours drawn in).

## DICOM export

*Save ▶ 💾 Export DICOM* opens one window for everything that is loaded. What
goes out is chosen inside it, not by which menu entry was clicked: the tree
lists **workspace ▸ patient ▸ study ▸ series and RT objects** for both A and B
at once, every row has a tick box, and a tick on a study or a patient takes
everything under it. One run can therefore write two patients, or three
series out of forty, or the structure sets alone.

```
[x] Workspace A
   [x] 👤 STAR_Rambam_2  (STAR_Rambam_2)         2 study(ies)
      [x] 📁 20250728  CCT                        1 series, 1 object(s)
           StudyInstanceUID  [1.2.840.113619.…]  ↺ ⟳
      [x] 📈 4DCT (10 phases)                     10 series, 10 phase(s)
           [x] CT 4DCT 0%   [0%]                  318 file(s)
                SeriesInstanceUID   [1.3.12.2.1107.…]  ↺ ⟳
                FrameOfReferenceUID [1.3.12.2.1107.…]  ↺ ⟳
      [x] ▣ CCT RTSTRUCT   12 ROI(s)     (•) RTSTRUCT ( ) SEG
```

### Identifiers

Every identifier is on screen and every one of them is editable - an export
whose UIDs you cannot read is one you cannot file. Study, series, frame of
reference and SOP instance UIDs each get a row with `↺` (back to what the
data says) and `⟳` (a newly generated one).

**Identifiers ▸ keep the original UIDs** (the default) writes the UIDs the
data already has - study, series, frame of reference, and the SOP instance of
every slice, each back in the series it came from: the export *is* the same
study, so re-importing it where it came from updates that study instead of
duplicating it, and references from objects outside the export still
resolve. **Generate new UIDs** re-fills every row with a fresh `2.25.…` UID,
for the edited copy that has to live beside its source. Either way the
cross-references are rewritten to match, so the export is internally
consistent - and single rows can still be overridden by hand.

RT objects are the exception, whichever mode is chosen. A slice is copied
byte for byte, so it is the same instance; a structure set, plan, dose or
segmentation is written anew from what the station read and changed (a subset
of the ROIs, edited contours, the elements its reader knows, another format),
and a changed object under its source's UID is two objects an archive takes
for one - a 1-ROI set filed over the 92-ROI set it was cut from. So every RT
object gets a new SOP Instance UID and Series Instance UID, names the object
it was written from in Source Instance Sequence (0042,0013) and Derivation
Description, and the plan ▶ structure set and dose ▶ plan references inside
the export follow the new UIDs. A UID typed into its row by hand is written
as typed.

A rendered image series is the other place slice-level identity cannot be
kept: the reconstructed volume no longer knows which file each slice came
from, so its slices get new SOP Instance UIDs. Copied series - the default -
keep theirs.

### What keeps the objects together

An RT Structure Set that names nothing but a frame of reference is what
"losing the link to the CT" looks like; a planning system follows
*ReferencedFrameOfReference ▶ RTReferencedStudy ▶ RTReferencedSeries* and the
*ContourImage* of each contour before it will draw contours on a scan. Every
export now writes that chain in full: the study, the image series, every
slice of it, and per contour the image it lies on. So do the other links -
SEG ▸ image series and its frames, RTPLAN ▸ RTSTRUCT, RTDOSE ▸ RTPLAN, and one
frame of reference across all of them.

If a structure set goes out without its images, that is not silently
degraded: the object is still written and the run reports what it could not
link.

### Structures as RTSTRUCT or SEG

Each set of structures carries its own radio. Contours are rasterised onto
the image lattice for SEG, masks are contoured for RTSTRUCT (along the voxel
edges, so the contours enclose exactly the voxels; see
[segmentation.md](segmentation.md)), so anything can go out as either;
*Structures ▸ all RTSTRUCT / all SEG* sets the whole run at once. An ROI with
no contour inside the image volume is reported rather than written empty.

### 4D acquisitions

A recognised 4D group is one node of the tree and one tick takes every phase.
Its phases go out into one study, keep their own series identity, their
descriptions and their Temporal Position Identifier, so the export regroups as
the same acquisition when it is read back. Selecting only part of a group is
allowed but reported - half a 4DCT is not a 4DCT.

### Images are copied, not re-encoded

A series that still has its source files is copied file by file with only the
identifying attributes patched. Private tags, acquisition parameters, the
padding value, the transfer syntax and every bit of pixel data pass through
untouched, which is what keeps 4D acquisitions, dual-energy series and vendor
extensions intact. Only a series the application invented - a simulation, a
resampled volume - is rendered from its voxels; *Rewrite images from the
voxels* forces that for everything, and is needed only when the voxels
themselves were changed.

On a copied series the **Common tags** table applies only the rows you
actually change, so the scanner's own equipment tags are not overwritten by
this application's defaults.

### The rest of the window

*Folders* chooses `patient / study / series` subfolders (the default), one
folder per study, or everything flat. The **Common tags** section holds the
attributes the tree does not own - birth date, sex, accession number,
referring physician, institution, station, manufacturer - each with the same
`↺` and a tick box that leaves the tag out of the files altogether. Export
runs on a background thread with progress, and finishes with the file count
and any notes.

A single segmentation series can still be written on its own: right-click it
in the data tree and choose *💾 Export as DICOM SEG…*. To write only what was
*drawn* - the structure sets and segmentation series, with the images left
where they are - use *📤 Send workspace* in the [patient archive](pacs.md)
window instead. The exports round-trip through this viewer and pydicom; they
are QA/research objects, not guaranteed-complete clinical IODs.

### Planar structures

The export tree lists a study's planar images (⬚: a file of its own copied
with its identity patched, a DRR or a moved copy written as an RT Image)
and its planar structure sets (◌: a DICOM Grayscale Softcopy Presentation
State per set, referencing the images under the UIDs they are written
with; the planar images follow the UID mode as the series do). A set is
also saved on its own from its menu in the data tree (*💾 Save as
presentation state*), with every referenced image that has no file of its
own written beside it.
See [planar-2d.md](planar-2d.md).

### 2D contours burned in

Many viewers never draw a presentation state's graphics, so a planar image
whose contours went out only as a GSPS opens there as the bare image. With
**2D contours also burned in** ticked (on in the window; the tick box is
there when the plan holds a planar structure set), every planar image that
goes out with contours of a ticked planar set on it gets a copy beside it,
`SC_7nn.dcm`, with the contours drawn into its pixels
([`burn_in`](../crates/rds-domain/src/burn_in.rs)):

* a **Secondary Capture** (`1.2.840.10008.5.1.4.1.1.7`, modality `OT`),
  `RGB` at 8 bits, Image Type `DERIVED\SECONDARY`, **Burned In Annotation
  `YES`**, and the image it was made from in the Source Image Sequence; one
  series per study for all of them. The image's spacing is millimetres at
  the imager, so it goes out as **Imager Pixel Spacing**; Pixel Spacing
  (the patient) only when the image's geometry gives SID and SAD, scaled to
  the isocentre plane (`spacing · SAD / SID`) with Pixel Spacing Calibration
  Type `GEOMETRY`;
* the grey is the image through the window its pane shows it with when
  *Export* is pressed (the export takes the panes' windows along, image by
  image of each workspace), mapped as the panes map it; each
  structure's rings are drawn in its colour with an antialiased stroke a
  four-hundredth of the image's longer side (1.5 to 6 pixels), and a point
  of interest is an × of the same stroke.

It is a picture, not data: the contours cannot be read back out of it, which
is why it goes beside the image and its presentation state, never instead of
them. Read back here, it lands under *Additional*. The plans the MCP server
and the workflows build leave it off, so what they write is unchanged.

## Structures as surfaces

*Save ▸ ◎ Structures as surfaces* writes a workspace's structures as
triangle surfaces for programs that read meshes rather than DICOM: a 3D
printer's slicer, a mesh editor, 3D Slicer, or an OpenUSD scene in NVIDIA
Omniverse (where MONAI-Physio puts its anatomy). What goes out is what the
3D pane would show: the structures ticked in the data tree, of the active
structure set, and the visible segments with something in them. Each is
meshed the way the scene meshes it (surface nets over the filled contours
or the segment's voxels, three passes of smoothing), on a worker; the files
written are reported when it is done.

| Entry | What it writes |
|---|---|
| STL, one file per structure | binary STL into a folder, `<structure>.stl` each |
| OBJ with colours | one `.obj`, an object per structure, its colour in the `.mtl` beside it |
| OpenUSD (.usda) | one text layer, a `Mesh` per structure under `/Structures` |
| OpenUSD, the *n* phases of *group*, animated | one layer, a time sample per phase (the phases' own structure sets, the same structures by name) |

The last entry is there when the workspace shows a 4D group with a
structure set on two or more phases: the structures breathe through the
layer's time codes, one phase each, a whole cycle in four seconds; a
structure missing from a phase is hidden there. Each phase is meshed on its
own, so the triangles differ from phase to phase, which USD allows.

The conventions, the same in all three formats
(`crates/rds-domain/src/surface_export.rs`):

* **Coordinates** are patient coordinates, DICOM LPS, in millimetres - the
  ones every DICOM object of the study uses, so a surface lands on its CT
  in any program that places both the same way. The STL header and the OBJ
  begin with `SPACE=LPS`, the tag 3D Slicer writes into its own files and
  reads back: Slicer places them correctly, where a file without it would
  be taken as RAS and mirrored front to back and left to right. The USD
  layer says `metersPerUnit = 0.001` and `upAxis = "Z"` (superior up).
* **Winding**: every surface is closed and its triangles turn
  counter-clockwise seen from outside, with outward normals, so a program
  that culls back faces or computes a volume gets them right (the mesher
  winds them so; the writer checks each surface's enclosed volume and turns
  a mirrored one round).
* **Names**: files and USD prims are named after the structures, with
  anything but letters, digits, `-` and `_` made `_` (a prim's leading
  digit prefixed with `_`), a repeat numbered `_2`; the USD prim keeps the
  structure's own name in `customData` as `dicomName`.

The MCP tool `export_surfaces` does the same for a dataset of a session:
`format` `stl`, `obj` or `usd`, `structures` by name or a whole `set`
([mcp.md](mcp.md)).

## Saving a picture of the views

*Save ▸ 💾 Save image* writes what the central area shows as a **PNG** or a
**JPEG**: one workspace's row on its own, **All** - every row on screen,
one above the other - or one **pane** (the panes on screen are listed by
name, a planar pane with the image it shows; *Save ▸ ⛶ Image of one pane*
opens the dialog on one). The picture is the row's (or the pane's)
own pixels - the panes as laid out, with their contours, dose wash,
crosshair, orientation labels, slice counters and 3D surfaces - so what the
figure shows is what was on the screen. The dialog closes itself before the
picture is taken, so it is never in its own figure.

**Resolution.** egui draws into the window's framebuffer and nothing else, so
a pane cannot be re-rendered larger for one frame; the capture is at screen
resolution whatever is asked for. The **DPI** field therefore does two things,
and the dialog says as much:

* it is written into the file - the `pHYs` chunk of a PNG, the JFIF density of
  a JPEG - so Word, LaTeX or InDesign place the figure at its intended
  physical size instead of guessing at 96 DPI;
* the image is resampled to match (Lanczos), so the placed figure is not a
  handful of pixels stretched by the layout program's own filter.

The reference is 96 pixels to the inch on the display's own scale: a row 600
points wide is 6.25 inches of figure, which is 1875 pixels at 300 DPI. A
window already drawing two pixels to the point has half of that in hand
before anything is resampled, and the factor accounts for it. The dialog
shows the pixel size and the printed size before anything is written, and
says by how much it is enlarging - resampling makes a figure the right size,
it does not add detail that was never rendered. 150, 300 and 600 are one
click each; 300 is the default because that is what a journal asks for.

**PNG or JPEG.** PNG is lossless and is what a figure of an image with
contour lines and text on it should be. JPEG is smaller and lossy, and its
compression rings exactly the high-contrast edges a contour and a slice
counter are made of; its quality is adjustable, and it is there for a quick
look rather than for publication.

## Model manager

Each segmentation engine downloads its weights on first use; *Tools ▶ 📦
Downloaded models…* is the one inventory of what is on this machine, what it
costs in disk, and where to re-fetch a checkpoint after a bad download.

Every model of every engine gets a row, under its engine (TotalSegmentator,
MRSegmentator, nnU-Net v1, your nnU-Net models, lungmask, MONAI, CT-FM,
VISTA-3D with NV-Segment-CTMR, SegVol, MedSAM2, nnInteractive, TotalSynth
and your TotalSynth checkpoints, FennecSeg and FennecLens, MONAI-Physio's
lung motion) and its
group within it: its state (ready / partly
downloaded / missing), what it segments and on which modality, its licence
(in the warning colour when it is not an open one), its size on disk or to
fetch, and the buttons that act on it.

| | |
|---|---|
| ⬇ | download and convert this model |
| ⟳ | remove it and fetch it again - the published files carry no version, so an update *is* a fresh download |
| ♻ | delete the source checkpoint the converted cache was made from; the model keeps running |
| 🗑 | delete every file of this model |

and, over the whole inventory, **⬇ Download all missing**, **⬇ Download
open-licence only** (the Apache-2.0 and MIT models: everything a
non-commercial or conditional licence does not cover), **⟳ Update all** and
**♻ Free …**, which reports what the redundant source checkpoints cost
before you drop them. The model folder is editable here (the setting the
tool sections show); the header counts ready models and total size.

Above the list, the **TotalSegmentator licence number** (a masked field
and **Keep**; the licensed TotalSegmentator models download with it, and
it is kept in your own settings file only), **Your nnU-Net v2 models**
(**➕ Add a model folder**: a trained nnU-Net v2 model joins the model
list; see [auto-segmentation.md](auto-segmentation.md#the-model-manager))
and **Your TotalSynth checkpoints** (**➕ Add a checkpoint folder**: fine-tuned
synthetic-CT checkpoints join the Image synthesis models; see
[synthetic-ct.md](synthetic-ct.md#your-own-checkpoints)).

Two details worth knowing:

* Preparing a model runs the **engine's own first-use path** - the same
  download, checkpoint conversion and cache - so a model fetched here is bit
  for bit the one a run would have fetched.
* Removal deletes only the file names the inventory lists, never a whole
  folder, so anything else kept in the model folder survives; the model's own
  sub-folder is removed afterwards if it came out empty.

Each engine's weight licence is stated above its rows: TotalSegmentator's
open tasks, MRSegmentator, lungmask, MONAI and CT-FM are Apache-2.0
(TotalSegmentator's `brain_aneurysm` CC BY-NC 4.0); its licensed models
come from its licence server for your licence number; the nnU-Net v1 models
are CC BY-NC 4.0; VISTA-3D's are under the NVIDIA Open Model License and
NV-Segment-CTMR's under NVIDIA's non-commercial licence; SegVol's and
MONAI-Physio's carry no licence declaration; MedSAM2's are CC-BY-SA-4.0 with a research-only model
card; nnInteractive's are CC BY-NC-SA 4.0; FennecSeg's and FennecLens's are
Apache-2.0. None is redistributed with the program.

## DICOM anonymizer

*Tools ▶ 🔏 Anonymize DICOM folder…* is an interactive anonymizer for folders
on disk (independent of what is loaded):

1. **Scan** (recursive, background thread): the dialog lists every
   identifying tag present - patient identity, birth date/sex, dates and
   times, accession number, physicians, institution, station, device - with
   its current value(s) and a proposed replacement: a deterministic
   `anon_xxxxxx` patient alias derived from the original PatientID, the fixed
   date `20000101` / time `000000`, or a cleared value. Every proposal is
   editable, each row can be unchecked, and Study/Series descriptions are
   offered opt-in.
2. **Apply** (parallel, background thread) with three switches:
   * **regenerate UIDs** - every non-standard UID (study, series, SOP
     instances, frame of reference, and every reference to them inside
     sequences) is replaced with a fresh `2.25.` UID, consistently across all
     files, so the reference chains stay intact;
   * **remove private elements** - drops all odd-group vendor tags, including
     inside sequences;
   * **mark as de-identified** - writes `PatientIdentityRemoved=YES` and
     `DeidentificationMethod`.

Output goes to a separate folder (relative paths kept; default `<input>_anon`)
or in place; files are written via a temp file so an interrupted run never
corrupts an original, and pixel data is copied through byte-identical.
`tests/anonymize.rs` verifies the pipeline end-to-end: identity gone,
reference chains resolve, volume unchanged. Known limitation: value
replacements apply to top-level elements; identifying strings nested inside
sequences (e.g. operator names in beam session sequences) are not yet
rewritten (UID remapping and private-tag removal do recurse).

## Synthetic test-data generator

*Tools ▶ 📐 Generate test data* (also offered on the empty start screen) writes
a complete, analytically known RT study into `test_data/` next to the
executable and loads it straight away - no Python, no external tooling:

* CT - 40 slices, 96 × 96, 2 mm isotropic; water cylinder (r = 70 mm),
  spherical target (r = 25 mm, HU 100), cord (r = 8 mm, HU 40);
* RTSTRUCT - BODY (EXTERNAL), TARGET (PTV), CORD (ORGAN);
* RTDOSE - 3D Gaussian, 60 Gy at isocenter, σ = 20 mm, 32-bit, 4 mm grid;
* RTPLAN - ion (proton) plan, 2 beams, 60 Gy / 30 fx;
* optionally DX, RTIMAGE (DRR), REG and an RT Ion Beams Treatment Record.

The dialog exposes the dose peak, a target Y shift, a whole-phantom X/Y shift,
the plan label and the REG translation, so a deliberately misaligned second
study for comparison-mode and registration testing is one more generation into
another folder:

```
# rigid scenario: whole phantom translated (12, −9) mm
cargo run --release -- test_data test_data_shifted
```

a rigid run in the *Image registration* module should then recover the
(12, −9, 0) mm shift to within a fraction of a millimeter. The phantom is
analytically known, which is what the integration tests assert against - see
[architecture.md](architecture.md#testing).

## Real test data from GitHub

*Tools ▶ 📥 Download test data* (also on the start screen, below the
generator) fetches the repository's bundled patient - TCIA 4D-Lung P102, a
ten-phase 4DFBCT with an RT Structure Set per phase plus the matching
ten-phase 4DCBCT, about 980 MB in 1840 files, described in
[example-data.md](example-data.md) - so an installed copy of the program has
clinical data to open without a clone of the source tree. The destination
defaults to `data-test/` in the application's data folder (beside the models
and the generated study) and can be any folder; the two studies land in
`TCIA_4D-LUNG/P102/4DFBCT+RTS/` and `TCIA_4D-LUNG/P102/4DCBCT/` under it,
and the first is loaded into workspace A when the download ends, unless the
box is unticked.

It is a large download: nearly a gigabyte, and the better part of an hour on
a slow line. Nothing is lost to an interruption - see the paragraph below -
and the folder can equally be copied from a clone of the source tree.

The listing comes from GitHub's git API (one call, no token; when that
call is refused for the API's rate limit of 60 an hour per address, the
built-in list of the folder's 1840 files is used instead) and the files
from `raw.githubusercontent.com`, through the same downloader the model
weights use (`crates/rds-domain/src/testdata.rs`). A file already in the folder with the
listed size is not fetched again, so *Cancel* or a dropped connection costs
nothing but the file in flight, which is removed; running the tool again
continues where it stopped, and a run that finds everything present says so
and touches nothing. The two studies side by side is then *right-click one
▶ Copy series to workspace B*, or from the command line:

```
rust-dicom-station <data folder>/data-test/TCIA_4D-LUNG/P102/4DFBCT+RTS <data folder>/data-test/TCIA_4D-LUNG/P102/4DCBCT
```
