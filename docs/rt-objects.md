# RT DICOM objects

Alongside the image series the viewer parses the RT objects below and
resolves the DICOM reference chains between them.

## RTSTRUCT - structure sets

Parsed per file: ROI names, display colors, interpreted types (PTV, CTV, GTV,
ORGAN, EXTERNAL, …) and all planar contours in patient coordinates. ROIs are
ordered EXTERNAL → PTV → CTV → GTV → alphabetical, and a fallback 12-color
palette fills in for structure sets without stored colors.

**Points of interest** arrive the same way: an ROI whose geometry is one
`POINT` contour is a marker, and one typed `ISOCENTER` is the structure
set's localization point. Both are drawn as markers, listed with their
coordinates and editable - see [contours.md](contours.md#points-of-interest).

**Approval Status (300E,0002)** is read as a lock: a set that arrives
`APPROVED` opens read-only and one locked here is written back approved. It
is a guard against a slip of the hand, not an electronic signature.

**ROI Description (3006,0028)** carries the recipe of a derived structure,
behind a prefix of this program's own, so that it survives export and
re-import - see
[structure-algebra.md](structure-algebra.md#derived-structures-the-recipe-stays).
Anybody else's description is left untouched.

Axial views draw the **native closed contours**; sagittal and coronal views
show the **reconstructed cross-section silhouette** of each ROI (even-odd
crossing pairing of the contour stack). A ROI whose contours leave their
slices - a structure set carried through a deformation, as the posture
model carries the first state's - is drawn **linked** instead
(`render::PreparedRoi`): each crossing at its own height, joined to the
nearest crossing of the same side of the contours above and below it, a
cap only where a pair of crossings has none on that side; in the axial view
the parts of each contour within half a slice. Drawn as if each lay on its
mean slice, such a set came out as lines across the sagittal and coronal
views. Per-ROI visibility toggles live in the
sidebar, with All/None shortcuts. **Every** structure set in the folder is
loaded (e.g. one per 4DCT phase) and selectable; the set referencing the
active image series (RTReferencedSeriesSequence) is chosen automatically and
follows series switches. Structure sets also feed the 3D surface view - see
[segmentation.md](segmentation.md).

**Sets that are not quite conforming** still open with what they mean. Some
planning system exports (RayStation's "RS: Unapproved" among them) leave out
the Structure Set ROI Sequence, Type 1 as it is, keep the ROI names only as
the *ROI Observation Label* of the RT ROI Observations, and write the Frame
of Reference UID as a *Referenced SOP Instance UID* inside the Referenced
Frame of Reference Sequence. The names are then taken from the observation
labels before "ROI n", and the frame of reference from the first of: the
Referenced Frame of Reference Sequence, where the standard puts it; the
Structure Set ROI Sequence; a top-level Frame of Reference UID; and last the
misplaced UID, but only when it is the frame of reference of the series the
set references, never on its own. What had to be made good is one load
warning per file. The set is written back conforming: an export carries the
Structure Set ROI Sequence with the names and the frame of reference.

**Frame of reference checks** hold each set to the series it references, not
to the volume on display: every series may have a frame of reference of its
own (the phases of a 4DCT often do), so a set is reported only when its
frame of reference differs from that of its referenced series, or, when that
series is not loaded, when no loaded series shares it. SEG objects follow
the same rule and a dose (which names no series) the second half of it.
Repeats are one line per kind, naming the first files. A folder merged into
a workspace reports only what contradicts itself, since the series it
references may already be there. None of this weakens the transfer between
frames of reference, which still needs a registration - see
[motion-4d.md](motion-4d.md#transfer-by-relationship-srcapptransferrs).

## SEG - DICOM Segmentation objects

A Segmentation instance is a multi-frame image of binary masks, one frame per
(segment, slice) pair, placed in patient space by the per-frame functional
groups rather than a slice index. Reading one rebuilds a lattice from the
frame positions: frames are grouped into slice levels along the stack normal,
the slice spacing is the median level distance, and the in-plane geometry
comes from `PixelMeasuresSequence` / `PlaneOrientationSequence` (shared group
first, first per-frame group as a fallback).

Supported: `BINARY` (1 bit per pixel, packed across *all* frames as one
continuous stream) and `FRACTIONAL` (8 bit, thresholded at half
`MaximumFractionalValue`). Segment labels come from `SegmentSequence`, colors
from `RecommendedDisplayCIELabValue` via CIELab → XYZ (D65) → sRGB, with the
8-color segmentation palette as fallback. Compressed (encapsulated) Pixel Data
is reported as a load warning.

Each SEG file becomes one **segmentation series** in the data tree, linked to
the image series named in `ReferencedSeriesSequence`. The masks keep their own
lattice and are resampled onto the displayed volume only when their own image
series is shown, so a study can carry segmentations of several series at once.
Writing is the reverse: only the slices a segment occupies become frames, so a
ten-slice structure on a 200-slice CT costs ten frames. See
[export-and-tools.md](export-and-tools.md#dicom-export).

## RTDOSE - dose grids

16- and 32-bit dose grids with `DoseGridScaling` applied at load,
`GridFrameOffsetVector` handled in full generality (uniform or not, ascending
or descending - descending grids are re-ordered) and the frame offsets
re-based onto ImagePositionPatient. Multiple dose files (plan and/or per-beam)
are listed and selectable.

Sampling is trilinear in patient space (bilinear in-plane, linear across the
possibly non-uniform frame offsets), with an incremental affine fast path when
resampling a whole display plane. Display offers:

* a translucent **colorwash** with adjustable opacity and a lower threshold
  (in % of the reference dose), drawn with a colour map over a range of
  dose: continuous by default, or in bands (*Stepped bands*, one colour per
  step of the scale). The maps are the viewer's rainbow (blue, cyan, green,
  yellow, red), MATLAB's jet, Google's turbo, matplotlib's perceptually
  uniform viridis, and the isodose levels' own colours (each level's colour
  at its percentage, blended between levels, or banded at them). The range
  (*From* / *to*) is in % of each workspace's reference or in Gy; a dose
  beyond either end keeps the end's colour. The default is the rainbow,
  continuous, from 0 to 100 % in 5 steps, which is how the wash was always
  drawn;
* **isodose lines** at configurable percentages, extracted per level with
  marching squares (parallelized across levels). The ladder is edited in
  the section: each level's colour (its square), whether it is drawn, its
  percentage, a level removed (✖) or added (*Add level*, halfway under the
  lowest), *Sort* (highest first) and *Default levels* (107, 100, 95, 90,
  80, 70, 50, 30 %).

The level colours and the wash can be made to agree in one click, either
way round (*Sync colours*): **Levels from the map** colours every level as
the wash colours its dose (stepped bands included), **Map from the levels**
switches the wash to the isodose map. Both stay editable afterwards.

The legend in the corner of the views shows the wash as a colour bar with a
tick at every step of its scale, from the threshold (or the scale's lower
end, if higher) to its upper end, labelled in the scale's unit, and beside
it the isodose levels drawn, highest first. It is off on every view for a
fresh installation. It is switched per view by the 🎨 button on the view's
own bar (there while the workspace draws a dose, on a folded bar too) or
by the *Legend on* ticks in the section, and its two parts by *Colour
scale* and *Isodose levels* there: a legend of the isodose lines alone on
the coronal view is one click on that view and one tick. The colour map,
its range, its steps, banded or not, the isodose ladder and the legend's
switches are kept in the settings (`dose_colormap`, `dose_wash_range`,
`dose_wash_steps`, `dose_iso_levels`, `dose_legend`, `dose_legend_parts`
in `viewer_settings.txt`).

The **reference dose** defaults to the plan's `TargetPrescriptionDose` and can
be overridden; the status bar shows Gy and % of reference at the crosshair for
both workspaces.

## RTPLAN - photon and ion plans

Photon (`BeamSequence`) and ion/proton (`IonBeamSequence`) plans are
summarized: label, date, prescription and fractionation, and a per-beam table
with radiation type, delivery type, scan mode (for scanned ion beams),
gantry/couch angles, energy range, meterset and control-point count. Beam
isocenters are marked in all three views (toggleable).

## REG - spatial registration objects

Rigid Spatial Registration files are parsed into their 4×4 frame-of-reference
matrices, shown with the decomposed translation/rotation and
frame-of-reference hints (matched against the loaded studies' FoR UIDs). A
matrix can be **applied as the active registration** in either direction,
optionally inverted, so a TPS-exported registration drives the fusion overlay
and the cross-study crosshair link without running the optimizer; it is
validated (orthonormality, no reflection/scale) before being accepted.

**Deformable Spatial Registration** objects are read the same way, grid
included: the displacement lattice becomes a transform applicable in either
direction, and everything downstream - fusion, the crosshair link, the
analytics, the vector-field display, structure propagation - works on it
unchanged. The panel reports the lattice size, spacing and largest
displacement, and which loaded workspace the grid's frame of reference matches.

A registration recovered here can be written back out as a Deformable Spatial
Registration (*Image registration ▶ Vector field ▶ 💾 Save as DICOM…*); the
IOD's pre- and post-deformation matrices are written as the identity and the
grid carries the whole mapping. See [registration.md](registration.md).

A 2D/3D registration is written as a **rigid Spatial Registration**: the
object in the planning CT's frame of reference, the identity for that frame
and the correction (room to CT, row-major) for the radiographs' frame of
reference - or a new one, named in the object's description, when they share
the CT's. Read back, it is the same transform to a micrometre (tested). See
[registration-2d3d.md](registration-2d3d.md).

## RT Image - radiographs, portal images and DRRs

RT Images, DX, CR, XA and RF images are planar images: the pixels after the
Modality LUT (MONOCHROME1 inverted), the pixel spacing, a window, and the
first frame of a cine with the frame count. An RT Image that states its
geometry - *Radiation Machine SAD*, *RT Image SID*, *Gantry Angle*, *Patient
Support Angle*, *Table Top Pitch / Roll* and *Beam Limiting Device Angle*
(from the first *Exposure Sequence* item when present, which supersedes the
top level), *X-Ray Image Receptor Translation* (the receptor's absolute
position in gantry coordinates, `(0, 0, SAD − SID)` when absent) and
*Angle*, *RT Image Position* and *Orientation*, *Isocenter Position*,
*Patient Position* - is placed: its exact camera in patient coordinates
(`extras::rt_image_geometry`), which the DRR section renders and the 2D/3D
registration registers through. One missing an attribute says which.
*Primary Dosimeter Unit* `MU` marks a megavoltage image.

The DRRs of a 2D/3D registration are written back out as RT Images with
those attributes, 16 bits with the rescale that gives the values back
(`dicom_export::write_rt_image`); loaded again they place themselves to a
micrometre.

## RTRECORD - treatment records

RT (Ion) Beams Treatment Records are summarized per session: fraction number,
date, machine, and a per-beam table of specified vs delivered meterset with
percentage difference and termination status (non-NORMAL highlighted).

## Reference chains

The viewer parses and preserves the standard chain

```
CT series ◀ RTSTRUCT ◀ RTPLAN ◀ RTDOSE
```

and uses it to select the structure set matching the displayed series, pair
doses with their plans (and hence the prescription dose), define tree
copy/move semantics (a series carries exactly its dependent RT objects) and
drive DICOM export (the chain is written back out). Frame-of-Reference UIDs
associate objects spatially; RT objects with a different FoR still load and
display, but patient-space overlays are only meaningful within one frame of
reference (or through an explicit registration).
