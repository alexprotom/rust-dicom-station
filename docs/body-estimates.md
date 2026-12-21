# Body estimates: age, sex, weight and height from a CT

Many CT series arrive without the patient's weight or height in their
headers, or with values that were never measured. RDS estimates the age,
sex, weight and height of the adult in a CT from the image itself with
**FennecLens** (Mokhtari & Mokhtari, *FennecLens: Open Estimation of Age,
Sex, Height and Weight from CT*, arXiv:2612.31303), re-implemented in Rust
like every other engine: no Python, no PyTorch, the published weights read
as they are.

The estimates are statistical, for research and population studies: not
for diagnosis, not for one patient's care, and for adults (18 and over)
only.

## What it is

FennecLens is trained only on openly licensed CT: 7,646 adult scans of 12
public datasets. Its authors froze it and scored it once on 1,991 adult
PET/CT scans of four TCIA collections it had never seen:

| | Mean absolute error | With the "unknown" rule |
|---|---|---|
| Weight | 4.4 kg (r 0.93) | 4.4 kg on the 95% answered |
| Height | 4.0 cm (r 0.85) | always answered |
| Age | 5.3 years (r 0.88) | 5.1 years on the 94% answered |
| Sex | 99.2% correct | 99.7% on the 95% answered |

Its limits, as its authors state them: age is pulled toward the middle
(people under 40 came out about 10 years too old, people over 80 about 7
years too young); weight is about 10 kg too low above 100 kg; a partial scan
(chest only, abdomen only) cannot show the whole body, which is what the
flags are for; the weight and height labels it learned from came from scan
headers, some of them rounded or wrong.

## How it works

1. **The grid.** The CT is put in the closest canonical orientation (the
   array's axes toward the patient's right, front and head) on a 1.5 mm
   grid: used as it is when its spacing is within 1% of 1.5 mm, resampled
   otherwise by PyTorch's trilinear interpolation, then cast to whole HU.
2. **Six segmentations.** Six FennecSeg models segment it on that grid:
   abdomen14 0.3.0, thorax7, spine26, skeleton11, muscles10 and limbs28
   0.1.0 (the last only tells whether the legs are in the scan). These are
   the same models the automatic segmentation offers as `fennec_*`
   ([auto-segmentation.md](auto-segmentation.md#fennecseg)).
3. **About 400 measurements.** Per structure: its volume, mean, spread and
   eroded-core density, its extent along the body axis, whether its box
   touches the edge of the scan, and for the long bones (femur, humerus,
   tibia, fibula, radius, ulna, clavicle) the length along the main axis of
   their voxels. For the body (the largest piece above -500 HU, holes
   filled): its volume, fat (-190 to -30 HU), soft tissue (-30 to 150 HU),
   the scan's length and the body's greatest width.
4. **The image model.** Two X-ray-like projections of the CT, front and
   side, from each voxel's attenuation (0.019 / mm × (1 + HU / 1000)), with
   everything outside the patient (the table) set to zero, brought to 2.5 mm
   per pixel on a 768 × 512 canvas with a mask of the scanned area, read by
   a ConvNeXt-Tiny (initialised from ImageNet, trained on CT projections).
5. **Fusion.** Gradient-boosted trees, a ridge model, a robust linear model
   of weight on the body's cross-section, fat, width, liver and heart, and a
   "hybrid" (that linear model plus trees on its residual), combined by
   stackers fitted on held-out datasets: weight is the mean of the hybrid
   and the image model, height of the measurement stack and the image
   model, age the measurement stack, sex the stack of the measurement
   models and the image model.
6. **"Unknown".** Weight needs the chest and the abdomen in the scan (both
   upper lung lobes of 400 ml or more, a liver of 500 ml or more and a
   kidney over 50 ml); age needs the chest or the pelvis (both hip bones of
   150 ml and the sacrum of 80 ml); age and sex need a confidence at or
   above the cut-off that left 80% of the training scans answered. An
   estimate that fails its rule is still given, flagged unknown, with the
   reason.

## Where it is

* **Viewer**: *Image information* ▸ *Body estimates (FennecLens)* on the
  workspace's displayed CT. *▶ Estimate* runs it in the background (the
  device and the model folder under *Options*); the table sets each
  estimate beside the header's PatientWeight, PatientSize, PatientAge and
  PatientSex, with ± the half-width of the estimator's 90% interval for
  weight, height and age (its `q` times a tree model of how hard the scan
  is, fixed on the training scans), and an answer it
  would rather not give in amber with the reason on its tooltip. *Copy*
  puts it on the clipboard.
* **MCP**: `estimate_body` (`dataset`, `series`) returns the four estimates
  with their flags and the body region; an age of 90 or over comes back as
  `"90 or over"`, and the header's own values are never part of the
  answer ([mcp.md](mcp.md)).
* **Workflows**: the *Body estimates* step (Measure), a CT in, a report out
  ([workflows.md](workflows.md)).
* **Command line**:

  ```
  cargo run --release --example lens_cli -- <DICOM_DIR>... [--device auto|gpu|cpu] \
      [--out estimates.csv] [--measurements] [--dump DIR] [--models DIR]
  ```

  One row per scan, as the reference's `fennecseg estimate` writes them;
  `--measurements` adds every measurement as a column; `--dump DIR` writes
  each step's arrays (`ct15.npy`, `lab_<model>.npy`, `front.npy`,
  `side.npy`, `canvas.npy`) and the measurements, for comparing with the
  reference library on the same scan.

The first run downloads about 500 MB once from the official Hugging Face
repository (`amine0110/fennecseg`, each model at its release tag): the six
segmentation models (72 MB each) and the estimator's package (71 MB:
`fusion.json`, `image.json`, `image.safetensors`) into
`<models>/fennecseg/fennecseg-<name>-v<version>/`, the folder names the
reference library itself uses. The model manager lists them under
*FennecSeg and FennecLens*.

## The implementation

`crates/rds-engines/src/fennec/` follows `fennecseg` 0.4.0
(`inference.py`, `estimate.py`, `lensfusion.py`, `lensimage.py`):

| File | What |
|---|---|
| `mod.rs` | the nine models: keys, label tables, release tags, the folder layout |
| `manifest.rs` | `model.json`, and the checkpoint's tensor names put back as nnU-Net's |
| `pipeline.rs` | FennecSeg's inference around `autoseg`'s residual-encoder U-Net (CPU or GPU) |
| `lens/measure.rs` | the 1.5 mm grid, `measure`, `body_measures` |
| `lens/ndimage.rs` | the few `scipy.ndimage` operations, with scipy's border and connectivity conventions |
| `lens/fusion.rs` | `fusion.json`: trees, ridge, physical and hybrid models, stackers, release and "unknown" rules |
| `lens/image.rs` | the patient mask, projections and canvas |
| `lens/convnext.rs` | ConvNeXt-Tiny on the CPU, channels last, GEMM-backed |
| `reference.rs` | the tests against the reference library's own outputs |

`crates/rds-domain/src/workflow/body.rs` is the entry every caller shares
(the modality check, the header's values, the rows, the MCP answer).

Points where exactness took care:

* `fusion.json` is written by Python's `json`, which spells an infinite
  tree threshold `Infinity`; it is read as such.
* The trees compare `float32` features with `float64` thresholds, as in
  training (`34.099998474121094` is a threshold of the released file): a
  feature is cast to `float32` first.
* Python's `round` is half to even (window starts, resampled sizes); NumPy's
  `round(x, d)` scales, rounds half to even, scales back.
* scipy's binary erosion treats the outside of the array as unset, so a
  closing clears the array's border; `binary_fill_holes` fills what the
  outside cannot reach through face neighbours; labels are numbered in
  raster order and the largest is the first on a tie.
* FennecSeg sums the **softmax** of each window, not its logits, and pads a
  crop shorter than the patch at its end with the crop's smallest value.
* PyTorch's own trilinear result depends on its build: the Linux build
  fuses each `a · wa + b · wb` into one multiply-add (which RDS reproduces
  to the bit), the Windows build does not; after the cast to whole HU the
  two differ by one HU on a handful of voxels.

## Validation

**Against the reference's outputs** (`tests/data/fennec-ops.*`, written by
`fennecseg` 0.4.0 under PyTorch 2.16; `cargo test -p rds-engines fennec`):
a small network of the same architecture with random weights segments two
synthetic CTs, one at 1.5 mm and one resampled, as the reference does;
`resample_15` agrees to one HU (the multiply-add above); the measurements,
the projections, the canvas (shrunk and enlarged), a small ConvNeXt with
`float16` weights and a small `fusion.json` with every member, stacker and
rule kind (an infinite threshold and a feature exactly at a `float32`
threshold among them) agree to the last rounding.

**On a real scan** (TCIA 4D-Lung P102, the 0% phase of its 4DFBCT, a chest
CT that reaches into the upper abdomen), the reference library on the CPU
and RDS on the same series:

| | Reference (`fennecseg` 0.4.0, PyTorch 2.16, CPU) | RDS, CPU | RDS, GPU (wgpu, Vulkan) |
|---|---|---|---|
| 1.5 mm grid (333 × 333 × 266) | | 273 voxels differ, by 1 HU | the same |
| Labels, six models (29.5 M voxels each) | | at most 1 voxel differs per model | at most 1 voxel per model |
| Projections, canvas | | one 1/2000 step on a few pixels; canvas within 1e-5 | the same |
| Measurements (389) | | 388 equal, one 0.01 ml apart | 387 equal, one 0.01 ml, one 0.1 HU apart |
| Image model: age, weight, height, P(male) | 67.853, 69.707, 177.337, 0.998 | 67.853, 69.707, 177.338, 0.998 | the same |
| Weight | 68.9 kg | 68.9 kg | 68.9 kg |
| Height | 175.0 cm | 175.0 cm | 175.0 cm |
| Age | 65.3 years, unknown (low confidence) | 65.3, unknown (low confidence) | the same |
| Sex | M, P(male) 0.999 | M, 0.999 | M, 0.999 |
| Time | 248 s (about 40 s a model) | 132 s (22 s a model, 32 threads) | 95 s (about 12 s a model on an RTX 4070, the first model's 31 s with opening the device) |

This series' header carries no age, weight or height to hold the
estimates against (only the sex); what the table shows is that RDS gives
the reference's answer, to the rounding, on a real scan.

## Licensing and citation

FennecSeg's and FennecLens's code and weights are Apache-2.0 (© 2026
PYCAD); RDS downloads the weights at your request and never redistributes
them. The segmentation models are trained on the TotalSegmentator dataset
(CC BY 4.0, Wasserthal et al., *Radiology: AI* 2023), `limbs28` also on
ENHANCE.PET 1.6k (CC BY 4.0); the estimator also on the age, sex, weight and
height published with ENHANCE.PET and ten TCIA collections (CC BY 3.0 and
4.0); its image model starts from timm's ImageNet `convnext_tiny.fb_in1k`
(Apache-2.0).

Cite Mokhtari & Mokhtari, *FennecLens: Open Estimation of Age, Sex, Height
and Weight from CT*, arXiv:2612.31303 (2026), and for the segmentation
models *FennecSeg: Compact CT Segmentation Models that Match
TotalSegmentator at a Fraction of the Compute*, arXiv:2611.38223 (2026).
