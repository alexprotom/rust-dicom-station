//! Every kind of node a workflow can hold: its ports, its parameters and the
//! few lines it shows about itself on the canvas.
//!
//! A node's parameters are a plain struct per kind, gathered in the enum
//! [`Op`]; in the file the kind is `kind` and the struct is `params`
//! (serde's adjacent tagging). Every struct reads with `#[serde(default)]`,
//! so a parameter added later gets its default in an older file, and the
//! choices inside are string enums (`"structure_set"`, `"fast"`), so the
//! file reads as what it means.
//!
//! **Ports are typed.** What flows along a wire is one of six things
//! ([`PortType`]); an input lists what it accepts. Several inputs accept
//! either a 4D group or a set of structures: structures made on every phase
//! of a group carry that group with them, so a wire from the step that made
//! them both names the group and makes the next step wait for them.
//!
//! What each node *does* is in `nodes.rs`; this file only describes.

use serde::{Deserialize, Serialize};

use crate::autoseg::classes;
use crate::posture::Mode;
use crate::zoo::AutoModel;

// The parameters every caller of an engine shares - the workflow file, the
// MCP tools, the viewer's dialogs - are defined once, in `workflow::params`;
// the workflow file names them as it always did.
pub use crate::workflow::params::{
    AnchorBy, AutosegVariant, BodyMethod, DeformMethod, Device, Effort, FinishParams, Landing,
    NameClash, OutputKind, RegInit, RegMethodChoice, SetChoice, ShapeDofChoice, ShapeRefine,
    ShapeRegParams,
};

/// What travels along a wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PortType {
    /// Everything read from one folder: patients, studies, series, RT
    /// objects, 4D groups.
    Study,
    /// One image series of a study.
    Image,
    /// One 4D group of a study: its phases, in order.
    Group,
    /// Structures by name, on one image or on every phase of a group.
    Structures,
    /// A registration, or one per phase of a group.
    Registration,
    /// What a step measured: tables, notes, a motion report.
    Report,
}

impl PortType {
    pub fn label(self) -> &'static str {
        match self {
            PortType::Study => "a study",
            PortType::Image => "an image series",
            PortType::Group => "a 4D group",
            PortType::Structures => "structures",
            PortType::Registration => "a registration",
            PortType::Report => "a report",
        }
    }

    /// The pin colour on the canvas, one per type, so a wire's colour says
    /// what it carries.
    pub fn color(self) -> [u8; 3] {
        match self {
            PortType::Study => [165, 165, 175],
            PortType::Image => [170, 110, 235],
            PortType::Group => [235, 165, 55],
            PortType::Structures => [70, 200, 120],
            PortType::Registration => [80, 150, 245],
            PortType::Report => [235, 90, 90],
        }
    }
}

/// One input of a node.
#[derive(Clone, Copy, Debug)]
pub struct PortSpec {
    pub name: &'static str,
    pub accepts: &'static [PortType],
    /// The node runs without it.
    pub optional: bool,
    /// More than one wire may arrive.
    pub many: bool,
    pub hint: &'static str,
}

impl PortSpec {
    const fn one(name: &'static str, accepts: &'static [PortType], hint: &'static str) -> Self {
        PortSpec {
            name,
            accepts,
            optional: false,
            many: false,
            hint,
        }
    }

    const fn optional(self) -> Self {
        PortSpec {
            optional: true,
            ..self
        }
    }

    const fn many(self) -> Self {
        PortSpec { many: true, ..self }
    }

    /// `a study or an image series`.
    pub fn accepts_text(&self) -> String {
        let labels: Vec<&str> = self.accepts.iter().map(|t| t.label()).collect();
        match labels.len() {
            0 => String::new(),
            1 => labels[0].to_string(),
            n => format!("{} or {}", labels[..n - 1].join(", "), labels[n - 1]),
        }
    }
}

/// One output of a node.
#[derive(Clone, Copy, Debug)]
pub struct OutSpec {
    pub name: &'static str,
    pub ty: PortType,
    pub hint: &'static str,
}

const fn out(name: &'static str, ty: PortType, hint: &'static str) -> OutSpec {
    OutSpec { name, ty, hint }
}

use PortType as T;

/// The groups the node palette is arranged in, and the header colour of
/// their nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Input,
    Select,
    Segment,
    /// Steps that make an image series: a synthetic CT.
    Image,
    Edit,
    Register,
    FourD,
    Measure,
    Output,
}

impl Category {
    pub const ALL: [Category; 9] = [
        Category::Input,
        Category::Select,
        Category::Segment,
        Category::Image,
        Category::Edit,
        Category::Register,
        Category::FourD,
        Category::Measure,
        Category::Output,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Category::Input => "Input",
            Category::Select => "Find in the data",
            Category::Segment => "Segment",
            Category::Image => "Make images",
            Category::Edit => "Edit structures",
            Category::Register => "Register and propagate",
            Category::FourD => "4D",
            Category::Measure => "Measure the dose",
            Category::Output => "Output",
        }
    }

    /// Header fill of a node of this category.
    pub fn color(self) -> [u8; 3] {
        match self {
            Category::Input => [70, 85, 110],
            Category::Select => [40, 110, 115],
            Category::Segment => [55, 115, 60],
            Category::Image => [120, 60, 150],
            Category::Edit => [95, 110, 45],
            Category::Register => [50, 80, 140],
            Category::FourD => [140, 95, 35],
            Category::Measure => [120, 70, 130],
            Category::Output => [125, 45, 70],
        }
    }
}

/// What the palette and the canvas say about a kind.
pub struct KindInfo {
    pub name: &'static str,
    pub glyph: &'static str,
    pub category: Category,
    pub blurb: &'static str,
    /// The node is the end of a branch by nature: nothing is expected to
    /// read what it makes.
    pub ends_a_branch: bool,
    /// The node writes files.
    pub writes: bool,
}

/// Every kind of node, for the palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    LoadFolder,
    LoadFolders,
    LoadFromArchive,
    Anonymize,
    SelectImage,
    SelectGroup,
    SelectStructures,
    AutoSegment,
    BodyContour,
    SegVolText,
    Combine,
    Rename,
    Register,
    RegisterByStructures,
    Register2d3d,
    Register2d,
    ProjectStructures,
    PositionedCopy,
    Propagate,
    Transfer,
    PropagateToGroup,
    CopyToPhases,
    Motion,
    Dvh,
    DoseMetrics,
    ExportDicom,
    SaveReport,
    ArchiveImport,
    Drr,
    SynthesizeCt,
    EvaluateSct,
    PredictBreathing,
    BodyEstimate,
    Posture,
    PredictPosture,
    PostureSample,
}

impl Kind {
    pub const ALL: [Kind; 36] = [
        Kind::LoadFolder,
        Kind::LoadFolders,
        Kind::LoadFromArchive,
        Kind::Anonymize,
        Kind::SelectImage,
        Kind::SelectGroup,
        Kind::SelectStructures,
        Kind::AutoSegment,
        Kind::BodyContour,
        Kind::SegVolText,
        Kind::Combine,
        Kind::Rename,
        Kind::Register,
        Kind::RegisterByStructures,
        Kind::Register2d3d,
        Kind::Register2d,
        Kind::ProjectStructures,
        Kind::PositionedCopy,
        Kind::Propagate,
        Kind::Transfer,
        Kind::PropagateToGroup,
        Kind::CopyToPhases,
        Kind::Motion,
        Kind::Dvh,
        Kind::DoseMetrics,
        Kind::ExportDicom,
        Kind::SaveReport,
        Kind::ArchiveImport,
        Kind::Drr,
        Kind::SynthesizeCt,
        Kind::EvaluateSct,
        Kind::PredictBreathing,
        Kind::BodyEstimate,
        Kind::Posture,
        Kind::PredictPosture,
        Kind::PostureSample,
    ];

    pub fn info(self) -> &'static KindInfo {
        match self {
            Kind::LoadFolder => &KindInfo {
                name: "DICOM folder",
                glyph: "📂",
                category: Category::Input,
                blurb: "Read every DICOM file in a folder and its subfolders: patients, studies, \
                        series, RT structures, doses, plans, and the 4D groups among the series. \
                        The folder can be changed in the run dialog, so the same workflow runs \
                        on the next patient.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::LoadFolders => &KindInfo {
                name: "DICOM folders",
                glyph: "📁",
                category: Category::Input,
                blurb: "A batch: the workflow runs once for every subfolder of a folder (one \
                        patient each), every case in a folder of its own, and ends with one \
                        table across the cases for every table its reports make.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::LoadFromArchive => &KindInfo {
                name: "From the archive",
                glyph: "🏥",
                category: Category::Input,
                blurb: "Take a study out of the station's local archive (Tools > PACS): the \
                        patient by ID or name, the study by date or description, or the \
                        newest.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Anonymize => &KindInfo {
                name: "Anonymize",
                glyph: "🔏",
                category: Category::Input,
                blurb: "Write an anonymized copy of the study's folder into the run folder - \
                        identifiers replaced by an alias, dates fixed, private tags removed, \
                        UIDs remapped - and go on with the copy.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::SelectImage => &KindInfo {
                name: "Image series",
                glyph: "🔍",
                category: Category::Select,
                blurb: "Pick one image series of a study by modality, by words in its \
                        description and by size - the planning CT, the cardiac CT.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::SelectGroup => &KindInfo {
                name: "4D group",
                glyph: "🎞",
                category: Category::Select,
                blurb: "Pick the 4D group of a study - its phases in temporal order - by \
                        words in its name. When the loader recognised none, the image series \
                        of one modality can be grouped instead.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::SelectStructures => &KindInfo {
                name: "Find structures",
                glyph: "🎯",
                category: Category::Select,
                blurb: "Find structures by name in RT structure sets and segmentations: \
                        exact names or patterns with * (target*, GTV*), case does not \
                        matter. On an image series it looks at the structures drawn on \
                        that series; on a 4D group, at every phase.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::AutoSegment => &KindInfo {
                name: "Auto-segmentation",
                glyph: "🔬",
                category: Category::Segment,
                blurb: "TotalSegmentator (117 classes, pure Rust) on one image series or on \
                        every phase of a 4D group. Keeps the organs you list, under the names \
                        you give them, as RT structures in the image's own structure set, as \
                        segments, or both.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::BodyContour => &KindInfo {
                name: "Body contour",
                glyph: "👤",
                category: Category::Segment,
                blurb: "The patient outline (EXTERNAL) of one image series or of every phase \
                        of a 4D group: classical thresholding and morphology, or guided by \
                        TotalSegmentator's body network.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::SegVolText => &KindInfo {
                name: "Prompt by name",
                glyph: "💬",
                category: Category::Segment,
                blurb: "SegVol, prompted with structure names in plain text (liver, \
                        pancreas, aorta), on one image series or on every phase of a 4D \
                        group. For what TotalSegmentator's fixed classes do not name.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Combine => &KindInfo {
                name: "Combine structures",
                glyph: "⊕",
                category: Category::Edit,
                blurb: "Boolean algebra with margins: A alone with a margin (a PTV from an \
                        ITV), A ∪ B, A ∩ B or A minus B, each side grown or shrunk first, the \
                        result cleaned. On an image, or on every phase of a 4D group.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Rename => &KindInfo {
                name: "Rename or delete",
                glyph: "✏",
                category: Category::Edit,
                blurb: "Rename structures by name or pattern (GTV* to GTV), or delete them, \
                        where they are: on an image, on every phase of a 4D group, or in \
                        the whole study.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Register => &KindInfo {
                name: "Register",
                glyph: "⇄",
                category: Category::Register,
                blurb: "Register a moving image series onto a fixed one: rigid, or rigid \
                        plus B-spline (elastix or plastimatch style).",
                ends_a_branch: false,
                writes: false,
            },
            Kind::RegisterByStructures => &KindInfo {
                name: "Register by structures",
                glyph: "◎",
                category: Category::Register,
                blurb: "Register two image series by structures contoured on both, not by \
                        their intensities: each surface laid onto its partner's distance \
                        map (rigid or translation only), then optionally a local B-spline \
                        per structure. For images whose contours agree but whose \
                        intensities never will.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Register2d3d => &KindInfo {
                name: "2D/3D registration",
                glyph: "⌖",
                category: Category::Register,
                blurb: "The pose of an image series whose DRRs match the study's planar \
                        images (kV radiographs, MV portal images), by their intensities, by \
                        implanted markers, or both. The correction and the couch moves in \
                        the report, the setup filed with the study, and the registration \
                        objects in the folder.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::Register2d => &KindInfo {
                name: "2D/2D registration",
                glyph: "⇄",
                category: Category::Register,
                blurb: "Planar images of the study matched in pairs, one image onto \
                        another (the day's radiograph onto the reference or the DRR at the \
                        plan): shift, rotation, optionally scale, or deformably. Each match \
                        filed with the study with its moved copy; two matches of two placed \
                        views optionally read as one 3D correction, filed under Setups.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::ProjectStructures => &KindInfo {
                name: "Project structures",
                glyph: "⇩",
                category: Category::Register,
                blurb: "Structures of the image series projected onto the study's planar \
                        images as 2D contours: their silhouettes through each image's camera, \
                        at the plan or at the study's last setup. Filed as a planar structure \
                        set; Export DICOM writes it as a presentation state.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::PositionedCopy => &KindInfo {
                name: "Positioned copy",
                glyph: "⇥",
                category: Category::Register,
                blurb: "The study as the patient was found: the image series moved by the \
                        pose of a 2D/3D registration (or by a displacement typed here), with \
                        its structures and doses, as a new study registered to the first.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Propagate => &KindInfo {
                name: "Propagate",
                glyph: "➕",
                category: Category::Register,
                blurb: "Carry structures across a registration onto the other image series.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Transfer => &KindInfo {
                name: "Transfer by relationship",
                glyph: "📌",
                category: Category::Register,
                blurb: "Place a structure onto another image at the same offset from a \
                        reference structure both images have - a target placed by the heart \
                        when the two share no registration. Onto one image, or onto every \
                        phase of a 4D group.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::PropagateToGroup => &KindInfo {
                name: "Propagate to 4D group",
                glyph: "⏩",
                category: Category::FourD,
                blurb: "Carry structures from one image series onto every phase of a 4D \
                        group, one registration per phase. With an anchor - a structure \
                        contoured on the source and on every phase, the heart for a cardiac \
                        CT onto a 4DCT - the run is anchored on it and its Dice on every \
                        phase is the check.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::CopyToPhases => &KindInfo {
                name: "Copy to each phase",
                glyph: "🔁",
                category: Category::FourD,
                blurb: "Copy structures onto every phase of a 4D group as they are, in \
                        patient coordinates - no registration: the structure stays where it \
                        is while the anatomy under it moves (a fixed margin, a couch, an ITV).",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Motion => &KindInfo {
                name: "Motion and ITV",
                glyph: "📈",
                category: Category::FourD,
                blurb: "Measure the motion of targets through the phases of a 4D group - \
                        as contoured on every phase, rigidly and deformably - their \
                        correlation with a reference structure, and build the \
                        motion-encompassing ITV.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Dvh => &KindInfo {
                name: "DVH",
                glyph: "📊",
                category: Category::Measure,
                blurb: "Dose-volume histograms of structures against a dose of the study, \
                        the metrics you list (D95%, V20Gy, Dmean) and, with a protocol, \
                        which constraints hold.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::DoseMetrics => &KindInfo {
                name: "Dose estimation",
                glyph: "📐",
                category: Category::Measure,
                blurb: "One table of dose metrics per structure against the physical or the \
                        RBE-weighted dose - what the Dose analysis module shows.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::ExportDicom => &KindInfo {
                name: "Export DICOM",
                glyph: "💾",
                category: Category::Output,
                blurb: "Write the structures of the studies it is given - as RTSTRUCT or \
                        SEG, only what the run made or changed, or all of them - and \
                        optionally the images, into a folder of the run. Image series the \
                        run made (a synthetic CT) are always written.",
                ends_a_branch: true,
                writes: true,
            },
            Kind::SaveReport => &KindInfo {
                name: "Save report",
                glyph: "📋",
                category: Category::Output,
                blurb: "Write what the steps measured as CSV tables and one readable \
                        summary into a folder of the run.",
                ends_a_branch: true,
                writes: true,
            },
            Kind::ArchiveImport => &KindInfo {
                name: "File in the archive",
                glyph: "📥",
                category: Category::Output,
                blurb: "File the studies into the station's local archive: what the run \
                        exported of them, or the folders they were read from (an anonymized \
                        copy, say).",
                ends_a_branch: true,
                writes: true,
            },
            Kind::SynthesizeCt => &KindInfo {
                name: "Synthetic CT",
                glyph: "🔮",
                category: Category::Image,
                blurb: "A CT synthesized from an MR or a CBCT series with TotalSynth (the \
                        ImpactSynth apps, CC BY-NC weights), written as a new CT series of \
                        the same study and frame of reference, which every later step takes \
                        like any image: segment it, register to it, export it.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::PredictBreathing => &KindInfo {
                name: "Predicted breathing",
                glyph: "🎞",
                category: Category::Image,
                blurb: "Ten phases of a breath predicted from one chest CT (MONAI-Physio's \
                        lung motion model), written as CT series of the same study and \
                        grouped as a 4D group, the CT's structures carried onto each. The \
                        average breathing of other patients, not a measurement of this one.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::EvaluateSct => &KindInfo {
                name: "Evaluate synthetic CT",
                glyph: "⚖",
                category: Category::Measure,
                blurb: "Compare a synthetic CT with a CT of the same patient: MAE, mean \
                        error, PSNR and SSIM inside a mask, per class of tissue, optionally \
                        the water-equivalent thickness and the Dice of TotalSegmentator's \
                        structures; the difference as a series.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::BodyEstimate => &KindInfo {
                name: "Body estimates",
                glyph: "👤",
                category: Category::Measure,
                blurb: "The age, sex, weight and height of the adult in a CT, estimated from \
                        the image itself (FennecLens: six FennecSeg models, about 400 \
                        measurements and a network reading two projections), each with the \
                        estimator's 'unknown' when the scan does not show enough. For \
                        research and groups of patients, not for one patient's care.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::Posture => &KindInfo {
                name: "Posture model",
                glyph: "🎞",
                category: Category::Measure,
                blurb: "The way from one position of the patient to another: two or three \
                        image series of one patient (lying and seated, prone and supine) as \
                        the states of an invertible path, each bone moved on its own screw. \
                        The report: every bone's turn, the joints' angles, every structure's \
                        volume change and shift, the model's checks.",
                ends_a_branch: false,
                writes: false,
            },
            Kind::PredictPosture => &KindInfo {
                name: "Predict posture",
                glyph: "🎞",
                category: Category::Measure,
                blurb: "One scan moved as a posture template's cohort moved (lying to seated, \
                        say): its bones walked out from a root along the cohort's joints, the \
                        organs offset as theirs were, the rest blended into an invertible path. \
                        The report has the tables of a posture model and, given the same \
                        patient scanned in that posture, how close the prediction comes; the \
                        predicted image and structures optionally as DICOM.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::PostureSample => &KindInfo {
                name: "Posture sample",
                glyph: "🎞",
                category: Category::Measure,
                blurb: "A pair's posture model kept for a posture template: each bone's motion, \
                        the joints where bones touch, each organ's offset from where the bones \
                        carry it, written as sample.json under a label. On a batch of pairs \
                        (DICOM folders), one sample per case; posture_cli --make-template or \
                        the MCP's build_posture_template gather them into a template.",
                ends_a_branch: false,
                writes: true,
            },
            Kind::Drr => &KindInfo {
                name: "DRR",
                glyph: "☢",
                category: Category::Output,
                blurb: "Digitally reconstructed radiographs of an image series at the angles \
                        you list, or at the plan's beams: PNG files in the run folder, and \
                        planar images in the study.",
                ends_a_branch: false,
                writes: true,
            },
        }
    }

    pub fn inputs(self) -> &'static [PortSpec] {
        const STUDY: &[PortType] = &[T::Study];
        const IMAGE_OR_GROUP: &[PortType] = &[T::Image, T::Group];
        const ANYWHERE: &[PortType] = &[T::Study, T::Image, T::Group];
        const DATA: &[PortType] = &[T::Study, T::Image, T::Group, T::Structures];
        const GROUPISH: &[PortType] = &[T::Group, T::Structures];
        match self {
            Kind::LoadFolder | Kind::LoadFolders | Kind::LoadFromArchive => &[],
            Kind::Anonymize => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Study",
                    STUDY,
                    "the study whose folder is copied anonymized",
                )];
                P
            }
            Kind::SegVolText => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Images",
                    IMAGE_OR_GROUP,
                    "one image series, or a 4D group to run on every phase",
                )];
                P
            }
            Kind::Combine => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "A",
                        &[T::Structures],
                        "the first operand (several names are joined first)",
                    ),
                    PortSpec::one(
                        "B",
                        &[T::Structures],
                        "the second operand; leave it free to grow or shrink A alone",
                    )
                    .optional()
                    .many(),
                ];
                P
            }
            Kind::Rename => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Structures",
                    &[T::Structures],
                    "where to rename: the image, the phases or the study they were found on",
                )];
                P
            }
            Kind::Transfer => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Target",
                        &[T::Structures],
                        "what to place, on the source image",
                    ),
                    PortSpec::one(
                        "Reference",
                        &[T::Structures],
                        "the reference structure on the source image (the heart)",
                    ),
                    PortSpec::one(
                        "Onto",
                        &[T::Structures],
                        "the same reference structure on the destination: one image, or \
                         every phase of a 4D group",
                    ),
                ];
                P
            }
            Kind::CopyToPhases => {
                const P: &[PortSpec] = &[
                    PortSpec::one("Structures", &[T::Structures], "what to copy"),
                    PortSpec::one("Onto", GROUPISH, "the 4D group, or structures made on it"),
                ];
                P
            }
            Kind::Dvh | Kind::DoseMetrics => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Structures",
                    &[T::Structures],
                    "the structures, on the image the dose was planned on",
                )
                .many()];
                P
            }
            Kind::ArchiveImport => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Data",
                    DATA,
                    "the studies to file: a study, or anything made on one",
                )
                .many()];
                P
            }
            Kind::Drr => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "the image series to project",
                )];
                P
            }
            Kind::SynthesizeCt => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "the MR or CBCT series to synthesize a CT from",
                )];
                P
            }
            Kind::PredictBreathing => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "the chest CT, and the structures drawn on it",
                )];
                P
            }
            Kind::Posture => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Start",
                        &[T::Image],
                        "the first state: an image series and its structures",
                    ),
                    PortSpec::one(
                        "Next",
                        &[T::Image],
                        "the second state, of the same patient in another position",
                    ),
                    PortSpec::one(
                        "Then",
                        &[T::Image],
                        "a third state: the path becomes a chain",
                    )
                    .optional(),
                ];
                P
            }
            Kind::PredictPosture => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Scan",
                        &[T::Image],
                        "the scan to move: an image series with its bones contoured under the \
                         cohort's names",
                    ),
                    PortSpec::one(
                        "Truth",
                        &[T::Image],
                        "the same patient scanned in the predicted posture: the prediction is \
                         checked against it",
                    )
                    .optional(),
                ];
                P
            }
            Kind::PostureSample => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Start",
                        &[T::Image],
                        "the first posture (the template's from): an image series and its \
                         bones",
                    ),
                    PortSpec::one(
                        "Next",
                        &[T::Image],
                        "the second posture (the template's to), of the same patient",
                    ),
                ];
                P
            }
            Kind::BodyEstimate => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "CT",
                    &[T::Image],
                    "a CT of an adult, in Hounsfield units",
                )];
                P
            }
            Kind::EvaluateSct => {
                const P: &[PortSpec] = &[
                    PortSpec::one("sCT", &[T::Image], "the synthetic CT"),
                    PortSpec::one(
                        "Reference",
                        &[T::Image],
                        "a CT of the same patient: on the same frame of reference, or \
                         registered on the next input",
                    ),
                    PortSpec::one(
                        "Registration",
                        &[T::Registration],
                        "a registration of the two, either way round",
                    )
                    .optional(),
                    PortSpec::one(
                        "Mask",
                        &[T::Structures],
                        "where to compare, on the synthetic CT; the reference's body when \
                         left free",
                    )
                    .optional(),
                ];
                P
            }
            Kind::SelectImage => {
                const P: &[PortSpec] = &[PortSpec::one("Study", STUDY, "the study to look in")];
                P
            }
            Kind::SelectGroup => {
                const P: &[PortSpec] = &[PortSpec::one("Study", STUDY, "the study to look in")];
                P
            }
            Kind::SelectStructures => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "In",
                    ANYWHERE,
                    "a whole study, one image series, or every phase of a 4D group",
                )];
                P
            }
            Kind::AutoSegment | Kind::BodyContour => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Images",
                    IMAGE_OR_GROUP,
                    "one image series, or a 4D group to run on every phase",
                )];
                P
            }
            Kind::Register => {
                const P: &[PortSpec] = &[
                    PortSpec::one("Fixed", &[T::Image], "the image that stays put"),
                    PortSpec::one("Moving", &[T::Image], "the image that is moved onto it"),
                ];
                P
            }
            Kind::RegisterByStructures => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Fixed",
                        &[T::Structures],
                        "structures found on the image that stays put",
                    ),
                    PortSpec::one(
                        "Moving",
                        &[T::Structures],
                        "the same structures found on the image that is moved onto it",
                    ),
                ];
                P
            }
            Kind::Register2d3d => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "the CT the radiographs are registered to; its study holds them",
                )];
                P
            }
            Kind::Register2d => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "an image series of the study whose planar images are matched",
                )];
                P
            }
            Kind::ProjectStructures => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Image",
                    &[T::Image],
                    "the CT the structures are on; its study holds the planar images",
                )];
                P
            }
            Kind::PositionedCopy => {
                const P: &[PortSpec] = &[
                    PortSpec::one("Image", &[T::Image], "the image series to move"),
                    PortSpec::one(
                        "Pose",
                        &[T::Registration],
                        "a 2D/3D registration of that series; the displacement typed here when left free",
                    )
                    .optional(),
                ];
                P
            }
            Kind::Propagate => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Registration",
                        &[T::Registration],
                        "a registration of two images",
                    ),
                    PortSpec::one(
                        "Structures",
                        &[T::Structures],
                        "structures on one of its two images; they land on the other",
                    ),
                ];
                P
            }
            Kind::PropagateToGroup => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Structures",
                        &[T::Structures],
                        "what to carry, on the source image series",
                    ),
                    PortSpec::one(
                        "Anchor",
                        &[T::Structures],
                        "a structure on the source that every phase also has (the heart); \
                     leave it free for a plain deformable run",
                    )
                    .optional(),
                    PortSpec::one(
                        "Onto",
                        GROUPISH,
                        "the 4D group, or structures made on it (which then run first)",
                    ),
                ];
                P
            }
            Kind::Motion => {
                const P: &[PortSpec] = &[
                    PortSpec::one(
                        "Targets",
                        &[T::Structures],
                        "the targets, on the 4D group (or on its reference phase)",
                    ),
                    PortSpec::one(
                        "Reference",
                        &[T::Structures],
                        "a structure to compare the targets' motion with (the heart)",
                    )
                    .optional(),
                    PortSpec::one(
                        "Group",
                        GROUPISH,
                        "the 4D group; taken from the targets when left free",
                    )
                    .optional(),
                ];
                P
            }
            Kind::ExportDicom => {
                const P: &[PortSpec] = &[PortSpec::one(
                    "Data",
                    DATA,
                    "the studies to write: a study, or anything made on one",
                )
                .many()];
                P
            }
            Kind::SaveReport => {
                const P: &[PortSpec] =
                    &[PortSpec::one("Reports", &[T::Report], "what to write").many()];
                P
            }
        }
    }

    pub fn outputs(self) -> &'static [OutSpec] {
        match self {
            Kind::LoadFolder => {
                const P: &[OutSpec] = &[out("Study", T::Study, "everything in the folder")];
                P
            }
            Kind::LoadFolders => {
                const P: &[OutSpec] = &[out("Study", T::Study, "one subfolder per run")];
                P
            }
            Kind::LoadFromArchive => {
                const P: &[OutSpec] = &[out("Study", T::Study, "the study taken out")];
                P
            }
            Kind::Anonymize => {
                const P: &[OutSpec] = &[out("Study", T::Study, "the anonymized copy")];
                P
            }
            Kind::SegVolText => {
                const P: &[OutSpec] = &[
                    out("Structures", T::Structures, "what the prompts found"),
                    out("Report", T::Report, "volumes per image"),
                ];
                P
            }
            Kind::Combine => {
                const P: &[OutSpec] = &[
                    out("Result", T::Structures, "the combined structure"),
                    out("Report", T::Report, "its volume per image"),
                ];
                P
            }
            Kind::Rename => {
                const P: &[OutSpec] = &[out(
                    "Structures",
                    T::Structures,
                    "the structures under their new names (none after a delete)",
                )];
                P
            }
            Kind::Transfer => {
                const P: &[OutSpec] = &[
                    out("Placed", T::Structures, "the structure where it landed"),
                    out("Report", T::Report, "offsets and volumes"),
                ];
                P
            }
            Kind::CopyToPhases => {
                const P: &[OutSpec] = &[out(
                    "Copied",
                    T::Structures,
                    "the structures on every phase",
                )];
                P
            }
            Kind::Dvh => {
                const P: &[OutSpec] = &[out("Report", T::Report, "metrics and constraints")];
                P
            }
            Kind::DoseMetrics => {
                const P: &[OutSpec] = &[out("Report", T::Report, "one row per structure")];
                P
            }
            Kind::Drr => {
                const P: &[OutSpec] = &[out("Report", T::Report, "the images written")];
                P
            }
            Kind::SynthesizeCt => {
                const P: &[OutSpec] = &[
                    out(
                        "sCT",
                        T::Image,
                        "the synthetic CT, a new series of the study",
                    ),
                    out("Report", T::Report, "what was averaged, on what, how long"),
                ];
                P
            }
            Kind::PredictBreathing => {
                const P: &[OutSpec] = &[
                    out("Phases", T::Group, "the predicted phases, a new 4D group"),
                    out(
                        "Report",
                        T::Report,
                        "how far what moves, and how the model fits",
                    ),
                ];
                P
            }
            Kind::EvaluateSct => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "HU errors, PSNR, SSIM, WET and Dice",
                )];
                P
            }
            Kind::BodyEstimate => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "age, sex, weight and height, each answered or unknown",
                )];
                P
            }
            Kind::Posture => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "bones, joints, structures and the model's checks",
                )];
                P
            }
            Kind::PredictPosture => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "the predicted model's tables and, with a truth, the check",
                )];
                P
            }
            Kind::PostureSample => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "what the sample holds and where it was written",
                )];
                P
            }
            Kind::ArchiveImport => &[],
            Kind::SelectImage => {
                const P: &[OutSpec] = &[out("Image", T::Image, "the image series found")];
                P
            }
            Kind::SelectGroup => {
                const P: &[OutSpec] = &[out("Group", T::Group, "the 4D group found")];
                P
            }
            Kind::SelectStructures => {
                const P: &[OutSpec] = &[out("Structures", T::Structures, "the structures found")];
                P
            }
            Kind::AutoSegment => {
                const P: &[OutSpec] = &[
                    out(
                        "Organs",
                        T::Structures,
                        "the organs kept, under their new names",
                    ),
                    out("Report", T::Report, "organ volumes per image"),
                ];
                P
            }
            Kind::BodyContour => {
                const P: &[OutSpec] = &[
                    out("Body", T::Structures, "the body outline"),
                    out("Report", T::Report, "the outline's volume per image"),
                ];
                P
            }
            Kind::Register => {
                const P: &[OutSpec] = &[
                    out("Registration", T::Registration, "fixed onto moving"),
                    out("Report", T::Report, "what the registration did"),
                ];
                P
            }
            Kind::RegisterByStructures => {
                const P: &[OutSpec] = &[
                    out("Registration", T::Registration, "fixed onto moving"),
                    out(
                        "Report",
                        T::Report,
                        "what the registration did, per structure",
                    ),
                ];
                P
            }
            Kind::Register2d => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "each match's shift, rotation and measure, and the setup",
                )];
                P
            }
            Kind::ProjectStructures => {
                const P: &[OutSpec] = &[out(
                    "Report",
                    T::Report,
                    "per structure and image, the rings and the area",
                )];
                P
            }
            Kind::Register2d3d => {
                const P: &[OutSpec] = &[
                    out("Pose", T::Registration, "the room onto the CT"),
                    out(
                        "Report",
                        T::Report,
                        "the correction, couch moves and similarity",
                    ),
                ];
                P
            }
            Kind::PositionedCopy => {
                const P: &[OutSpec] = &[
                    out("Image", T::Image, "the moved series, in a study of its own"),
                    out(
                        "Registration",
                        T::Registration,
                        "the copy onto the original",
                    ),
                ];
                P
            }
            Kind::Propagate => {
                const P: &[OutSpec] = &[
                    out("Structures", T::Structures, "the structures as they landed"),
                    out("Report", T::Report, "volumes before and after"),
                ];
                P
            }
            Kind::PropagateToGroup => {
                const P: &[OutSpec] = &[
                    out("Landed", T::Structures, "the structures on every phase"),
                    out("Registrations", T::Registration, "one per phase"),
                    out(
                        "Report",
                        T::Report,
                        "registration, anchor check and volumes per phase",
                    ),
                ];
                P
            }
            Kind::Motion => {
                const P: &[OutSpec] = &[
                    out("ITV", T::Structures, "the ITVs, on the reference phase"),
                    out("Report", T::Report, "tracks, amplitudes, correlations, QA"),
                ];
                P
            }
            Kind::ExportDicom | Kind::SaveReport => &[],
        }
    }

    /// A node of this kind with its default parameters.
    pub fn default_op(self) -> Op {
        match self {
            Kind::LoadFolder => Op::LoadFolder(Default::default()),
            Kind::LoadFolders => Op::LoadFolders(Default::default()),
            Kind::LoadFromArchive => Op::LoadFromArchive(Default::default()),
            Kind::Anonymize => Op::Anonymize(Default::default()),
            Kind::SegVolText => Op::SegVolText(Default::default()),
            Kind::Combine => Op::Combine(Default::default()),
            Kind::Rename => Op::Rename(Default::default()),
            Kind::Transfer => Op::Transfer(Default::default()),
            Kind::CopyToPhases => Op::CopyToPhases(Default::default()),
            Kind::Dvh => Op::Dvh(Default::default()),
            Kind::DoseMetrics => Op::DoseMetrics(Default::default()),
            Kind::ArchiveImport => Op::ArchiveImport(Default::default()),
            Kind::Drr => Op::Drr(Default::default()),
            Kind::SynthesizeCt => Op::SynthesizeCt(Default::default()),
            Kind::EvaluateSct => Op::EvaluateSct(Default::default()),
            Kind::PredictBreathing => Op::PredictBreathing(Default::default()),
            Kind::BodyEstimate => Op::BodyEstimate(Default::default()),
            Kind::Posture => Op::Posture(Default::default()),
            Kind::PredictPosture => Op::PredictPosture(Default::default()),
            Kind::PostureSample => Op::PostureSample(Default::default()),
            Kind::SelectImage => Op::SelectImage(Default::default()),
            Kind::SelectGroup => Op::SelectGroup(Default::default()),
            Kind::SelectStructures => Op::SelectStructures(Default::default()),
            Kind::AutoSegment => Op::AutoSegment(Default::default()),
            Kind::BodyContour => Op::BodyContour(Default::default()),
            Kind::Register => Op::Register(Default::default()),
            Kind::RegisterByStructures => Op::RegisterByStructures(Default::default()),
            Kind::Register2d3d => Op::Register2d3d(Default::default()),
            Kind::Register2d => Op::Register2d(Default::default()),
            Kind::ProjectStructures => Op::ProjectStructures(Default::default()),
            Kind::PositionedCopy => Op::PositionedCopy(Default::default()),
            Kind::Propagate => Op::Propagate(Default::default()),
            Kind::PropagateToGroup => Op::PropagateToGroup(Default::default()),
            Kind::Motion => Op::Motion(Default::default()),
            Kind::ExportDicom => Op::ExportDicom(Default::default()),
            Kind::SaveReport => Op::SaveReport(Default::default()),
        }
    }

    /// The kinds of one palette group, in palette order.
    pub fn of(category: Category) -> impl Iterator<Item = Kind> {
        Kind::ALL
            .into_iter()
            .filter(move |k| k.info().category == category)
    }
}

/// A node's kind and parameters: `kind` + `params` in the file.
// A node's parameters are read and written, never moved in a loop: the size
// of the largest block does not matter, and a box around it would only make
// every `Op::Combine(p)` in the program read worse.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "params", rename_all = "snake_case")]
pub enum Op {
    LoadFolder(LoadFolder),
    LoadFolders(LoadFolders),
    LoadFromArchive(LoadFromArchive),
    Anonymize(Anonymize),
    SegVolText(SegVolText),
    Combine(Combine),
    Rename(Rename),
    Transfer(Transfer),
    CopyToPhases(CopyToPhases),
    Dvh(Dvh),
    DoseMetrics(DoseMetrics),
    ArchiveImport(ArchiveImport),
    Drr(Drr),
    SynthesizeCt(SynthesizeCt),
    EvaluateSct(EvaluateSct),
    PredictBreathing(PredictBreathing),
    BodyEstimate(BodyEstimate),
    Posture(Posture),
    PredictPosture(PredictPosture),
    PostureSample(PostureSample),
    SelectImage(SelectImage),
    SelectGroup(SelectGroup),
    SelectStructures(SelectStructures),
    AutoSegment(AutoSegment),
    BodyContour(BodyContour),
    Register(Register),
    RegisterByStructures(RegisterByStructures),
    Register2d3d(Register2d3d),
    Register2d(Register2d),
    ProjectStructures(ProjectStructures),
    PositionedCopy(PositionedCopy),
    Propagate(Propagate),
    PropagateToGroup(PropagateToGroup),
    Motion(Motion),
    ExportDicom(ExportDicom),
    SaveReport(SaveReport),
}

impl Op {
    pub fn kind(&self) -> Kind {
        match self {
            Op::LoadFolder(_) => Kind::LoadFolder,
            Op::LoadFolders(_) => Kind::LoadFolders,
            Op::LoadFromArchive(_) => Kind::LoadFromArchive,
            Op::Anonymize(_) => Kind::Anonymize,
            Op::SegVolText(_) => Kind::SegVolText,
            Op::Combine(_) => Kind::Combine,
            Op::Rename(_) => Kind::Rename,
            Op::Transfer(_) => Kind::Transfer,
            Op::CopyToPhases(_) => Kind::CopyToPhases,
            Op::Dvh(_) => Kind::Dvh,
            Op::DoseMetrics(_) => Kind::DoseMetrics,
            Op::ArchiveImport(_) => Kind::ArchiveImport,
            Op::Drr(_) => Kind::Drr,
            Op::SynthesizeCt(_) => Kind::SynthesizeCt,
            Op::EvaluateSct(_) => Kind::EvaluateSct,
            Op::PredictBreathing(_) => Kind::PredictBreathing,
            Op::BodyEstimate(_) => Kind::BodyEstimate,
            Op::Posture(_) => Kind::Posture,
            Op::PredictPosture(_) => Kind::PredictPosture,
            Op::PostureSample(_) => Kind::PostureSample,
            Op::SelectImage(_) => Kind::SelectImage,
            Op::SelectGroup(_) => Kind::SelectGroup,
            Op::SelectStructures(_) => Kind::SelectStructures,
            Op::AutoSegment(_) => Kind::AutoSegment,
            Op::BodyContour(_) => Kind::BodyContour,
            Op::Register(_) => Kind::Register,
            Op::RegisterByStructures(_) => Kind::RegisterByStructures,
            Op::Register2d3d(_) => Kind::Register2d3d,
            Op::Register2d(_) => Kind::Register2d,
            Op::ProjectStructures(_) => Kind::ProjectStructures,
            Op::PositionedCopy(_) => Kind::PositionedCopy,
            Op::Propagate(_) => Kind::Propagate,
            Op::PropagateToGroup(_) => Kind::PropagateToGroup,
            Op::Motion(_) => Kind::Motion,
            Op::ExportDicom(_) => Kind::ExportDicom,
            Op::SaveReport(_) => Kind::SaveReport,
        }
    }

    pub fn inputs(&self) -> &'static [PortSpec] {
        self.kind().inputs()
    }

    pub fn outputs(&self) -> &'static [OutSpec] {
        self.kind().outputs()
    }

    /// Up to three short lines for the node's body on the canvas: what it
    /// is set to do, so a workflow reads without opening every node.
    pub fn summary(&self) -> Vec<String> {
        let quoted = |s: &str| format!("'{}'", s.trim());
        match self {
            Op::Posture(p) => p.summary(),
            Op::PredictPosture(p) => vec![
                if p.template.trim().is_empty() {
                    "no template yet".to_string()
                } else {
                    format!("template {}", quoted(&p.template))
                },
                format!(
                    "{}{}",
                    if p.organs {
                        "bones and organs"
                    } else {
                        "bones only"
                    },
                    if p.whole_scan { ", whole scan" } else { "" }
                ),
                if p.folder.trim().is_empty() {
                    "tables only".to_string()
                } else {
                    "and the predicted image".to_string()
                },
            ],
            Op::PostureSample(p) => {
                let mut v = p.model.summary();
                v.truncate(2);
                v.push(format!(
                    "label {}",
                    if p.label.trim().is_empty() {
                        "{input}".to_string()
                    } else {
                        quoted(&p.label)
                    }
                ));
                v
            }
            Op::LoadFolder(p) => {
                let path = p.path.trim().replace('\\', "/");
                let tail: Vec<&str> = path.rsplit('/').filter(|s| !s.is_empty()).take(2).collect();
                let shown = if path.is_empty() {
                    "no folder yet".to_string()
                } else {
                    tail.into_iter().rev().collect::<Vec<_>>().join("/")
                };
                let mut v = vec![shown];
                if p.workspace != Workspace::Auto {
                    v.push(format!("shown in workspace {}", p.workspace.label()));
                }
                v
            }
            Op::SelectImage(p) => {
                let modality = if p.modality.trim().is_empty() {
                    "any modality".to_string()
                } else {
                    p.modality.trim().to_uppercase()
                };
                let mut v = vec![format!("{modality}, {}", p.pick.label())];
                if !p.description.trim().is_empty() {
                    v.push(format!("description has {}", quoted(&p.description)));
                }
                if p.outside_4d {
                    v.push("not a 4D phase".into());
                }
                v
            }
            Op::SelectGroup(p) => {
                let mut v = vec![if p.name.trim().is_empty() {
                    "the first 4D group".to_string()
                } else {
                    format!("name has {}", quoted(&p.name))
                }];
                if p.if_none == IfNoGroup::GroupAll {
                    v.push(format!("else group every {} series", p.modality.trim()));
                }
                v
            }
            Op::SelectStructures(p) => vec![
                if p.names.trim().is_empty() {
                    "no names yet".into()
                } else {
                    p.names.trim().to_string()
                },
                if p.first_only {
                    "the first match".into()
                } else {
                    "every match".into()
                },
            ],
            Op::AutoSegment(p) => {
                let organs = if p.organs.is_empty() {
                    "every organ found".to_string()
                } else {
                    p.organs
                        .iter()
                        .map(|o| {
                            if o.name.trim().is_empty() || o.name.trim() == o.organ.trim() {
                                o.organ.trim().to_string()
                            } else {
                                format!("{} as {}", o.organ.trim(), quoted(&o.name))
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let model = match p.auto_model() {
                    Some(m) if m.total_variant().is_some() => {
                        format!("TotalSegmentator {}", p.variant.label())
                    }
                    Some(m) => m.label().to_string(),
                    None => format!("unknown model '{}'", p.model.trim()),
                };
                vec![organs, format!("{model}, {}", p.output.label())]
            }
            Op::BodyContour(p) => vec![
                quoted(&p.name),
                format!("{}, {}", p.method.label(), p.output.label()),
            ],
            Op::Register(p) => vec![p.method.label().to_string(), p.init.label().to_string()],
            Op::RegisterByStructures(p) => {
                let mut v = vec![
                    format!("{}, {}", p.shape.dof.label(), p.shape.refine.label()),
                    p.init.label().to_string(),
                ];
                let (hand, _) = p.hand_pairs();
                if !hand.is_empty() {
                    v.push(
                        hand.iter()
                            .map(|(f, m)| format!("{f} = {m}"))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                }
                v
            }
            Op::Propagate(p) => vec![format!("into the {}", p.landing.label())],
            Op::PropagateToGroup(p) => vec![
                format!(
                    "{}{}",
                    if p.rigid_only {
                        "rigid"
                    } else {
                        "rigid + deformable"
                    },
                    format_args!(", anchored by {}", p.anchor_by.label())
                ),
                format!("into each phase's {}", p.landing.label()),
            ],
            Op::Motion(p) => {
                let mut models = Vec::new();
                if p.contoured {
                    models.push("as contoured");
                }
                if p.rigid {
                    models.push("rigid");
                }
                if p.deformable {
                    models.push("deformable");
                }
                let mut v = vec![models.join(", ")];
                if p.build_itv {
                    v.push(if p.itv_margin_mm > 0.0 {
                        format!("ITV + {:.1} mm", p.itv_margin_mm)
                    } else {
                        "ITV".into()
                    });
                }
                v
            }
            Op::ExportDicom(p) => vec![
                format!("to {}", quoted(&p.folder)),
                format!(
                    "{}, {}{}",
                    p.format.label(),
                    p.sets.label(),
                    if p.images { ", with images" } else { "" }
                ),
            ],
            Op::SaveReport(p) => vec![format!("to {}", quoted(&p.folder))],
            Op::LoadFolders(p) => {
                let path = p.path.trim().replace('\\', "/");
                let tail = path.rsplit('/').find(|s| !s.is_empty()).unwrap_or("");
                vec![
                    if path.is_empty() {
                        "no folder yet".to_string()
                    } else {
                        format!("every subfolder of {tail}")
                    },
                    if p.pattern.trim().is_empty() || p.pattern.trim() == "*" {
                        "one run per subfolder".to_string()
                    } else {
                        format!("named like {}", quoted(&p.pattern))
                    },
                ]
            }
            Op::LoadFromArchive(p) => vec![
                if p.patient.trim().is_empty() {
                    "no patient yet".to_string()
                } else {
                    format!("patient {}", quoted(&p.patient))
                },
                if p.study.trim().is_empty() {
                    "the newest study".to_string()
                } else {
                    format!("study like {}", quoted(&p.study))
                },
            ],
            Op::Anonymize(p) => vec![
                format!("to {}", quoted(&p.folder)),
                format!(
                    "{}{}",
                    if p.remap_uids {
                        "new UIDs"
                    } else {
                        "UIDs kept"
                    },
                    if p.remove_private {
                        ", private tags removed"
                    } else {
                        ""
                    }
                ),
            ],
            Op::SegVolText(p) => vec![
                if p.prompts.is_empty() {
                    "no prompt yet".to_string()
                } else {
                    p.prompts
                        .iter()
                        .map(|r| r.landed_name())
                        .collect::<Vec<_>>()
                        .join(", ")
                },
                p.output.label().to_string(),
            ],
            Op::Combine(p) => {
                let a = p.margin_a.describe();
                let r = p.margin.describe();
                let expr = match p.op {
                    CombineOp::Union => "A ∪ B",
                    CombineOp::Intersect => "A ∩ B",
                    CombineOp::Subtract => "A − B",
                };
                let mut v = vec![format!("{} = {expr}", quoted(&p.name))];
                if !a.is_empty() || !r.is_empty() {
                    v.push(
                        [
                            (!a.is_empty()).then(|| format!("A {a}")),
                            (!r.is_empty()).then(|| format!("result {r}")),
                        ]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join(", "),
                    );
                }
                v
            }
            Op::Rename(p) => {
                let rules: Vec<String> = p
                    .rules
                    .iter()
                    .map(|r| match p.action {
                        RenameAction::Rename => {
                            format!("{} to {}", r.from.trim(), quoted(&r.to))
                        }
                        RenameAction::Delete => r.from.trim().to_string(),
                    })
                    .collect();
                vec![
                    match p.action {
                        RenameAction::Rename => "rename".to_string(),
                        RenameAction::Delete => "delete".to_string(),
                    },
                    if rules.is_empty() {
                        "no names yet".into()
                    } else {
                        rules.join(", ")
                    },
                ]
            }
            Op::Transfer(p) => vec![
                "same offset from the reference".to_string(),
                format!("{}, {}", p.output.label(), p.names.label()),
            ],
            Op::CopyToPhases(p) => vec![format!("into each phase's {}", p.landing.label())],
            Op::Dvh(p) => {
                let mut v = vec![if p.metrics.trim().is_empty() {
                    "the default metrics".to_string()
                } else {
                    p.metrics.trim().to_string()
                }];
                let n = crate::dvh::parse_protocol(&p.protocol).len();
                if n > 0 {
                    v.push(format!("{n} constraints"));
                } else if !p.protocol_file.trim().is_empty() {
                    v.push("protocol from a file".into());
                }
                v
            }
            Op::DoseMetrics(p) => vec![
                p.dose_kind.label().to_string(),
                p.metrics.trim().to_string(),
            ],
            Op::ArchiveImport(p) => vec![
                p.source.label().to_string(),
                if p.archive.trim().is_empty() {
                    "the station's archive".to_string()
                } else {
                    quoted(&p.archive)
                },
            ],
            Op::SynthesizeCt(p) => vec![
                crate::synth::App::from_key(&p.app)
                    .map(|a| a.label().to_string())
                    .unwrap_or_else(|| format!("unknown model {}", quoted(&p.app))),
                format!(
                    "{}, {} mirror{}, air outside: {}",
                    if p.all_checkpoints {
                        "every checkpoint"
                    } else {
                        "CV_0"
                    },
                    p.tta,
                    if p.tta == 1 { "" } else { "s" },
                    p.mask.trim()
                ),
            ],
            Op::PredictBreathing(p) => {
                let mut v = vec![format!(
                    "from the {}% phase, lobes: {}",
                    p.source_phase,
                    p.lobes.trim()
                )];
                let moves = split_names(&p.moves_with_lungs);
                if !moves.is_empty() {
                    v.push(format!("moving with the lungs: {}", moves.join(", ")));
                }
                v
            }
            Op::EvaluateSct(p) => {
                let mut v = vec!["MAE, ME, PSNR, SSIM".to_string()];
                let extra: Vec<&str> = [
                    p.wet.then_some("WET"),
                    p.structures.then_some("organ Dice"),
                    p.difference.then_some("difference series"),
                ]
                .into_iter()
                .flatten()
                .collect();
                if !extra.is_empty() {
                    v.push(extra.join(", "));
                }
                v
            }
            Op::BodyEstimate(p) => vec![
                "age, sex, weight, height (FennecLens)".to_string(),
                format!("on {}", p.device.label()),
            ],
            Op::Register2d3d(p) => {
                let mut v = vec![format!(
                    "{} · {}",
                    crate::setup::SetupMethod::from_key(&p.method)
                        .unwrap_or_default()
                        .label(),
                    crate::registration::metric2d::Metric2d::from_key(&p.metric)
                        .unwrap_or_default()
                        .tag()
                )];
                v.push(if p.images.trim().is_empty() {
                    "every placed planar image".to_string()
                } else {
                    format!("images {}", p.images.trim())
                });
                if !p.folder.trim().is_empty() {
                    v.push(format!("to {}", quoted(&p.folder)));
                }
                v
            }
            Op::Register2d(p) => {
                let mut v = vec![format!(
                    "{} · {}",
                    crate::registration::planar::Method2d::from_key(&p.method)
                        .unwrap_or_default()
                        .label(),
                    crate::registration::metric2d::Metric2d::from_key(&p.metric)
                        .unwrap_or_default()
                        .tag()
                )];
                v.push(format!("pairs {}", p.pairs.trim()));
                if p.as_setup {
                    v.push("read as a setup".into());
                }
                v
            }
            Op::ProjectStructures(p) => vec![
                format!(
                    "{} onto {}",
                    p.structures.trim(),
                    if p.images.trim().is_empty() {
                        "every placed planar image".to_string()
                    } else {
                        format!("images {}", p.images.trim())
                    }
                ),
                if p.at_setup {
                    "at the last setup".to_string()
                } else {
                    "at the plan".to_string()
                },
            ],
            Op::PositionedCopy(p) => vec![format!(
                "or by {:.1}, {:.1}, {:.1} mm",
                p.translation_mm[0], p.translation_mm[1], p.translation_mm[2]
            )],
            Op::Drr(p) => vec![
                if p.plan_beams {
                    "at the plan's beams".to_string()
                } else {
                    format!("gantry {}", p.angles.trim())
                },
                format!("to {}", quoted(&p.folder)),
            ],
        }
    }

    /// What is wrong with the parameters on their own, before anything
    /// runs. The input folder is not checked for existence here: the run
    /// dialog may point it elsewhere.
    pub fn param_problems(&self) -> Vec<String> {
        let mut v = Vec::new();
        match self {
            Op::Posture(p) => p.problems(&mut v),
            Op::PostureSample(p) => {
                p.model.problems(&mut v);
                if p.folder.trim().is_empty() {
                    v.push("no folder is given".into());
                }
            }
            Op::PredictPosture(p) => {
                if p.template.trim().is_empty() {
                    v.push("no template is given".into());
                }
                if !(2.0..=30.0).contains(&p.lattice_mm) {
                    v.push("the lattice is 2 to 30 mm".into());
                }
            }
            Op::LoadFolder(p) if p.path.trim().is_empty() => {
                v.push("no folder is given (set one here or in the run dialog)".into());
            }
            Op::SelectStructures(p) if split_names(&p.names).is_empty() => {
                v.push("no structure names are given".into());
            }
            Op::RegisterByStructures(p) => v.extend(p.hand_pairs().1),
            Op::AutoSegment(p) => match p.auto_model() {
                None => v.push(format!(
                    "'{}' is not a model this program has",
                    p.model.trim()
                )),
                Some(m) => {
                    for o in &p.organs {
                        if p.label_of(&o.organ).is_none() {
                            v.push(format!(
                                "'{}' is not a class of {} ({}, say)",
                                o.organ.trim(),
                                m.label(),
                                m.classes().first().copied().unwrap_or("")
                            ));
                        }
                    }
                    if p.roi_crop && !m.takes_roi_subset() {
                        v.push(format!(
                            "cropping to the organs works with the TotalSegmentator `total` \
                             models, not {}",
                            m.label()
                        ));
                    }
                    if p.remove_small_blobs_mm3
                        .is_some_and(|x| x.is_nan() || x < 0.0)
                    {
                        v.push("small pieces are removed below a volume of 0 mm³ or more".into());
                    }
                }
            },
            Op::BodyContour(p) if p.name.trim().is_empty() => {
                v.push("the outline needs a name".into());
            }
            Op::ExportDicom(p) if p.folder.trim().is_empty() => {
                v.push("no folder is given".into());
            }
            Op::SaveReport(p) if p.folder.trim().is_empty() => {
                v.push("no folder is given".into());
            }
            Op::LoadFolders(p) if p.path.trim().is_empty() => {
                v.push("no folder is given (set one here or in the run dialog)".into());
            }
            Op::LoadFromArchive(p) if p.patient.trim().is_empty() => {
                v.push("no patient is given".into());
            }
            Op::Anonymize(p) if p.folder.trim().is_empty() => {
                v.push("no folder is given".into());
            }
            Op::SegVolText(p) if p.prompts.iter().all(|r| r.structure.trim().is_empty()) => {
                v.push("no structure name to prompt with".into());
            }
            Op::Combine(p) if p.name.trim().is_empty() => {
                v.push("the result needs a name".into());
            }
            Op::Rename(p) => {
                if p.rules.iter().all(|r| r.from.trim().is_empty()) {
                    v.push("no names are given".into());
                }
                if p.action == RenameAction::Rename
                    && p.rules
                        .iter()
                        .any(|r| !r.from.trim().is_empty() && r.to.trim().is_empty())
                {
                    v.push("a rename needs the new name".into());
                }
            }
            Op::Dvh(p) => {
                for m in split_names(&p.metrics) {
                    if crate::dvh::Metric::parse(&m).is_none() {
                        v.push(format!("'{m}' is not a metric (D95%, D2cc, V20Gy, Dmean)"));
                    }
                }
            }
            Op::DoseMetrics(p) => {
                for m in split_names(&p.metrics) {
                    if crate::dvh::Metric::parse(&m).is_none() {
                        v.push(format!("'{m}' is not a metric (D95%, D2cc, V20Gy, Dmean)"));
                    }
                }
            }
            Op::PredictBreathing(p) => {
                if crate::breathing::LobeModel::from_key(&p.lobes).is_none() {
                    v.push(format!(
                        "'{}' is no source of the lobes (total, fast, structures)",
                        p.lobes.trim()
                    ));
                }
                if !(0.0..=100.0).contains(&p.source_phase) {
                    v.push("the CT's phase is a percentage from 0 to 100".into());
                }
            }
            Op::SynthesizeCt(p) => {
                if crate::synth::App::from_key(&p.app).is_none() {
                    v.push(format!(
                        "'{}' is not a synthesis model (sct_mr, sct_cbct, sct_mr_cbct, \
                         sct_mr_dixon, or a checkpoint folder's)",
                        p.app.trim()
                    ));
                }
                if p.tta > crate::synth::TTA_MAX {
                    v.push("the mirrors are 0, 1 or 2".into());
                }
                if p.mask.trim().is_empty() {
                    v.push(
                        "say what sets the air outside: network, classical, none or a structure"
                            .into(),
                    );
                }
                if p.folder.trim().is_empty() {
                    v.push("no folder is given".into());
                }
            }
            Op::EvaluateSct(p) => {
                if p.wet {
                    if let Err(e) = crate::sct::eval::Hlut::parse(&p.hlut) {
                        v.push(format!("the HU to RSP table: {e}"));
                    }
                }
                if p.difference && p.folder.trim().is_empty() {
                    v.push("no folder is given".into());
                }
            }
            Op::Register2d(p) => {
                if crate::registration::planar::Method2d::from_key(&p.method).is_none() {
                    v.push(
                        "the method is intensity, points, points_then_intensity or deformable"
                            .into(),
                    );
                }
                if crate::registration::metric2d::Metric2d::from_key(&p.metric).is_none() {
                    v.push("the measure is ncc, gc, gd, pi, lncc or mi".into());
                }
                if parse_pairs(&p.pairs).is_none() {
                    v.push(
                        "the pairs are fixed:moving images by number or label, separated by \
                         commas"
                            .into(),
                    );
                }
            }
            Op::ProjectStructures(p) => {
                if p.structures.trim().is_empty() {
                    v.push("no structure is named".into());
                }
            }
            Op::Register2d3d(p) => {
                if crate::setup::SetupMethod::from_key(&p.method).is_none() {
                    v.push("the method is intensity, markers or hybrid".into());
                }
                if crate::registration::metric2d::Metric2d::from_key(&p.metric).is_none() {
                    v.push("the measure is ncc, gc, gd, pi, lncc or mi".into());
                }
            }
            Op::Drr(p) => {
                if !p.plan_beams && parse_angles(&p.angles).is_none() {
                    v.push("the angles are numbers separated by commas: 0, 90".into());
                }
                if p.folder.trim().is_empty() {
                    v.push("no folder is given".into());
                }
            }
            _ => {}
        }
        v
    }
}

/// The TotalSegmentator class a name means (1-based global label), case
/// and spaces forgiven: `Heart`, `lung upper lobe left`. Both generations'
/// tables are consulted, so `vertebrae_S1` (v2) and `vertebrae_L6` (v3)
/// both name label 26.
pub fn organ_label(name: &str) -> Option<u8> {
    let want = name.trim().to_lowercase().replace([' ', '-'], "_");
    classes::label_of(&want).or_else(|| class_label(&classes::TOTAL_CLASS_NAMES, name))
}

/// The label (1-based) of a class in `table`, by its name written the
/// forgiving way (case, spaces for underscores) or by its TG-263 name.
pub fn class_label(table: &[&str], name: &str) -> Option<u8> {
    let want = name.trim().to_lowercase().replace([' ', '-'], "_");
    table
        .iter()
        .position(|c| {
            c.to_lowercase().replace([' ', '-'], "_") == want
                || crate::zoo::tg263_name(c).is_some_and(|t| t.eq_ignore_ascii_case(name.trim()))
        })
        .map(|i| i as u8 + 1)
}

/// Names split on commas, semicolons and new lines, trimmed, empties dropped.
pub fn split_names(s: &str) -> Vec<String> {
    s.split([',', ';', '\n'])
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .collect()
}

/// Gantry angles written as `0, 90, 180`; `None` when one is not a number.
pub fn parse_angles(s: &str) -> Option<Vec<f64>> {
    let v: Option<Vec<f64>> = split_names(s)
        .iter()
        .map(|a| a.trim_end_matches('°').trim().parse::<f64>().ok())
        .collect();
    v.filter(|v| !v.is_empty())
}

/// Does `name` match `pattern`? Case-insensitive; `*` stands for any run
/// of characters and `?` for one.
pub fn name_matches(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.trim().to_lowercase().chars().collect();
    let s: Vec<char> = name.trim().to_lowercase().chars().collect();
    // Iterative wildcard match with one backtrack point.
    let (mut i, mut j) = (0usize, 0usize);
    let (mut star, mut mark) = (None::<usize>, 0usize);
    while j < s.len() {
        if i < p.len() && (p[i] == '?' || p[i] == s[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(st) = star {
            i = st + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    while i < p.len() && p[i] == '*' {
        i += 1;
    }
    i == p.len()
}

// ---- the parameter blocks ----------------------------------------------

/// Which workspace a study is shown in when a run shows its steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Workspace {
    /// The next free letter, in the order the folders are read.
    #[default]
    Auto,
    A,
    B,
    C,
    D,
}

impl Workspace {
    pub const ALL: [Workspace; 5] = [
        Workspace::Auto,
        Workspace::A,
        Workspace::B,
        Workspace::C,
        Workspace::D,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Workspace::Auto => "next free",
            Workspace::A => "A",
            Workspace::B => "B",
            Workspace::C => "C",
            Workspace::D => "D",
        }
    }

    /// The slot index, or `None` for automatic.
    pub fn slot(self) -> Option<usize> {
        match self {
            Workspace::Auto => None,
            Workspace::A => Some(0),
            Workspace::B => Some(1),
            Workspace::C => Some(2),
            Workspace::D => Some(3),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadFolder {
    /// The folder, read with its subfolders.
    pub path: String,
    /// Where a run that shows its steps puts this study.
    pub workspace: Workspace,
}

/// Which of the matching series an [`SelectImage`] takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImagePick {
    /// The one with the most slices.
    #[default]
    Largest,
    First,
    Last,
}

impl ImagePick {
    pub const ALL: [ImagePick; 3] = [ImagePick::Largest, ImagePick::First, ImagePick::Last];

    pub fn label(self) -> &'static str {
        match self {
            ImagePick::Largest => "the largest",
            ImagePick::First => "the first",
            ImagePick::Last => "the last",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SelectImage {
    /// CT, MR, PT; empty takes any.
    pub modality: String,
    /// Words the series description must contain (case-insensitive); empty
    /// takes any.
    pub description: String,
    pub pick: ImagePick,
    /// Leave out series that are phases (or AVG / MIP) of a 4D group - the
    /// planning CT beside a 4DCT, not one of its phases.
    pub outside_4d: bool,
}

impl Default for SelectImage {
    fn default() -> Self {
        SelectImage {
            modality: "CT".into(),
            description: String::new(),
            pick: ImagePick::Largest,
            outside_4d: false,
        }
    }
}

/// What [`SelectGroup`] does when the study has no 4D group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IfNoGroup {
    /// Stop the run with a message.
    #[default]
    Fail,
    /// Group every image series of the modality, ordered by phase percent,
    /// temporal position, series number.
    GroupAll,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SelectGroup {
    /// Words the group's name must contain; empty takes the first group.
    pub name: String,
    pub if_none: IfNoGroup,
    /// The modality grouped by `group_all`.
    pub modality: String,
}

impl Default for SelectGroup {
    fn default() -> Self {
        SelectGroup {
            name: String::new(),
            if_none: IfNoGroup::GroupAll,
            modality: "CT".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SelectStructures {
    /// Names or patterns, separated by commas: `target*, GTV*`.
    pub names: String,
    /// Take only the first structure found (patterns tried in order).
    pub first_only: bool,
    /// Stop the run when nothing matches.
    pub required: bool,
}

impl Default for SelectStructures {
    fn default() -> Self {
        SelectStructures {
            names: String::new(),
            first_only: false,
            required: true,
        }
    }
}

/// One organ to keep, and the name it is filed under.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrganRule {
    /// The TotalSegmentator class: `heart`, `aorta`, `lung_upper_lobe_left`.
    pub organ: String,
    /// What it is called in the study; empty keeps the class name.
    pub name: String,
}

impl OrganRule {
    /// The name it lands under.
    pub fn landed_name(&self) -> String {
        if self.name.trim().is_empty() {
            self.organ.trim().to_string()
        } else {
            self.name.trim().to_string()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoSegment {
    /// The model, by its registry key (`zoo::AutoModel::key`). Empty: the
    /// TotalSegmentator CT model `variant` names - what every workflow
    /// saved before the registry means.
    pub model: String,
    pub variant: AutosegVariant,
    /// The organs kept. Empty keeps every organ found.
    pub organs: Vec<OrganRule>,
    pub output: OutputKind,
    pub set: SetChoice,
    /// The label of a new structure set or segmentation series.
    pub set_label: String,
    /// What happens when an organ's name is taken in the set it goes into.
    pub names: NameClash,
    pub device: Device,
    /// Name the structures by AAPM TG-263 where a class has a TG-263 name
    /// (an organ given a name of its own keeps that name).
    pub tg263: bool,
    /// TotalSegmentator's `--roi_subset`, for a `total` model with organs
    /// listed: the scan is cut to their region first, as a coarse model
    /// finds it, and only their sub-models run. Off: the whole scan, the
    /// organs kept afterwards.
    pub roi_crop: bool,
    /// `--robust_crop`: crops found by the 3 mm model, not the 6 mm one.
    pub robust_crop: bool,
    /// `--body_seg`: a CT model with no crop of its own runs on the body's
    /// region only.
    pub body_seg: bool,
    /// `--remove_small_blobs`: pieces of an organ of at most this many mm³
    /// are removed; `None` keeps them.
    pub remove_small_blobs_mm3: Option<f64>,
}

impl AutoSegment {
    /// TotalSegmentator's run options of the node, for `model`: the organs
    /// listed as the ROI subset when [`AutoSegment::roi_crop`] is on and the
    /// model takes one.
    pub fn task_options(&self, model: &AutoModel) -> crate::autoseg::TaskOptions {
        let roi_subset = if self.roi_crop && model.takes_roi_subset() {
            self.organs
                .iter()
                .filter_map(|o| self.label_of(&o.organ))
                .map(|l| model.classes()[l as usize - 1].to_string())
                .collect()
        } else {
            Vec::new()
        };
        crate::autoseg::TaskOptions {
            roi_subset,
            robust_crop: self.robust_crop,
            body_seg: self.body_seg,
            remove_small_blobs_mm3: self.remove_small_blobs_mm3,
            no_derived_masks: false,
        }
    }

    /// The model the node runs; `None` for a key no model has.
    pub fn auto_model(&self) -> Option<AutoModel> {
        if self.model.trim().is_empty() {
            Some(AutoModel::Nn(self.variant.variant().task()))
        } else {
            AutoModel::from_key(&self.model)
        }
    }

    /// The label of a class of the node's model, the name written the
    /// forgiving way (`Lung upper lobe left`), or by its TG-263 name.
    pub fn label_of(&self, name: &str) -> Option<u8> {
        let m = self.auto_model()?;
        if m.total_variant().is_some() {
            return organ_label(name);
        }
        class_label(m.classes(), name)
    }

    /// The name a class lands under when no name of its own was given.
    pub fn default_name(&self, class: &str) -> String {
        if self.tg263 {
            crate::zoo::tg263_name(class).unwrap_or_else(|| class.to_string())
        } else {
            class.to_string()
        }
    }
}

impl Default for AutoSegment {
    fn default() -> Self {
        AutoSegment {
            model: String::new(),
            variant: AutosegVariant::Fast,
            organs: vec![OrganRule {
                organ: "heart".into(),
                name: String::new(),
            }],
            output: OutputKind::Structures,
            set: SetChoice::Own,
            set_label: "Auto-segmentation".into(),
            names: NameClash::Counter,
            device: Device::Auto,
            tg263: false,
            roi_crop: false,
            robust_crop: false,
            body_seg: false,
            remove_small_blobs_mm3: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyContour {
    pub method: BodyMethod,
    pub name: String,
    pub output: OutputKind,
    pub set: SetChoice,
    pub set_label: String,
    pub names: NameClash,
    pub device: Device,
}

impl Default for BodyContour {
    fn default() -> Self {
        BodyContour {
            method: BodyMethod::Classical,
            name: "BODY".into(),
            output: OutputKind::Structures,
            set: SetChoice::Own,
            set_label: "Body contour".into(),
            names: NameClash::Counter,
            device: Device::Auto,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Register {
    pub method: RegMethodChoice,
    pub init: RegInit,
    pub effort: Effort,
}

/// Registration by structures: the structures that arrive on *Fixed* and on
/// *Moving* pair by name (case-insensitive); `pairs` adds the ones named
/// differently on the two images.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegisterByStructures {
    /// `fixed = moving`, one per line or separated by commas
    /// (`Heart = heart_total`).
    pub pairs: String,
    pub init: RegInit,
    pub shape: ShapeRegParams,
}

impl RegisterByStructures {
    /// The pairs given by hand, and what could not be read of them.
    pub fn hand_pairs(&self) -> (Vec<(String, String)>, Vec<String>) {
        let mut pairs = Vec::new();
        let mut problems = Vec::new();
        for part in self.pairs.split([',', '\n', ';']) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            match part.split_once('=') {
                Some((f, m)) if !f.trim().is_empty() && !m.trim().is_empty() => {
                    pairs.push((f.trim().to_string(), m.trim().to_string()))
                }
                _ => problems.push(format!(
                    "'{part}' is not a pair: write it as fixed name = moving name"
                )),
            }
        }
        (pairs, problems)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Propagate {
    pub landing: Landing,
    /// Appended to each landed structure's name; empty keeps the names.
    pub suffix: String,
    /// What happens when a landed name is taken on the destination.
    pub names: NameClash,
    pub finish: FinishParams,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PropagateToGroup {
    /// The deformable stage (the whole registration of an unanchored run).
    pub method: DeformMethod,
    pub anchor_by: AnchorBy,
    /// Dilation of the anchor that bounds the registration, mm.
    pub anchor_margin_mm: f64,
    /// Stop an anchored run after its rigid stage.
    pub rigid_only: bool,
    /// The name the carried anchor lands under beside each phase's own
    /// contour; empty is `<anchor>_prop`.
    pub anchor_landed_as: String,
    pub landing: Landing,
    /// What happens when a landed name is taken on a phase - a target the
    /// phases were contoured with.
    pub names: NameClash,
    pub finish: FinishParams,
    pub effort: Effort,
}

impl Default for PropagateToGroup {
    fn default() -> Self {
        PropagateToGroup {
            method: DeformMethod::ElastixBspline,
            anchor_by: AnchorBy::Contours,
            anchor_margin_mm: 10.0,
            rigid_only: false,
            anchor_landed_as: String::new(),
            landing: Landing::StructureSet,
            names: NameClash::Counter,
            finish: FinishParams::default(),
            effort: Effort::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Motion {
    /// The reference phase's label (`0%`); empty is the group's default.
    pub reference_phase: String,
    /// The phases taking part, by label, separated by commas; empty is all.
    pub phases: String,
    /// Read each phase's own contour of the targets (no registration).
    pub contoured: bool,
    pub rigid: bool,
    /// The rigid model fitted around each structure, mm; 0 is one global
    /// rigid body per phase.
    pub local_rigid_margin_mm: f64,
    pub deformable: bool,
    pub build_itv: bool,
    pub itv_margin_mm: f64,
    /// Where the ITVs are filed on the reference phase.
    pub itv_landing: Landing,
    /// What happens when an ITV's name is taken there.
    pub names: NameClash,
    /// Also file every propagated per-phase mask.
    pub keep_phase_segs: bool,
    pub effort: Effort,
}

impl Default for Motion {
    fn default() -> Self {
        Motion {
            reference_phase: String::new(),
            phases: String::new(),
            contoured: true,
            rigid: true,
            local_rigid_margin_mm: 15.0,
            deformable: true,
            build_itv: true,
            itv_margin_mm: 0.0,
            itv_landing: Landing::StructureSet,
            names: NameClash::Counter,
            keep_phase_segs: false,
            effort: Effort::default(),
        }
    }
}

/// How structures are written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructFormatChoice {
    #[default]
    Rtstruct,
    Seg,
}

impl StructFormatChoice {
    pub const ALL: [StructFormatChoice; 2] =
        [StructFormatChoice::Rtstruct, StructFormatChoice::Seg];

    pub fn label(self) -> &'static str {
        match self {
            StructFormatChoice::Rtstruct => "RTSTRUCT",
            StructFormatChoice::Seg => "SEG",
        }
    }
}

/// Which structure sets and segmentation series are written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhichSets {
    /// Only those this run made or added to.
    #[default]
    Changed,
    All,
}

impl WhichSets {
    pub const ALL: [WhichSets; 2] = [WhichSets::Changed, WhichSets::All];

    pub fn label(self) -> &'static str {
        match self {
            WhichSets::Changed => "what the run changed",
            WhichSets::All => "every set",
        }
    }
}

/// The identifiers the written objects carry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UidChoice {
    /// The study's own UIDs: the export is the same study.
    #[default]
    Keep,
    /// Fresh UIDs throughout.
    New,
}

impl UidChoice {
    pub const ALL: [UidChoice; 2] = [UidChoice::Keep, UidChoice::New];

    pub fn label(self) -> &'static str {
        match self {
            UidChoice::Keep => "keep the UIDs",
            UidChoice::New => "new UIDs",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportDicom {
    /// Relative to the run folder, or absolute. `{input}` is the title of
    /// the folder node the study was read by.
    pub folder: String,
    pub format: StructFormatChoice,
    pub sets: WhichSets,
    /// Write the image series too.
    pub images: bool,
    /// Write doses and plans too.
    pub doses_and_plans: bool,
    pub uids: UidChoice,
}

impl Default for ExportDicom {
    fn default() -> Self {
        ExportDicom {
            folder: "{input}".into(),
            format: StructFormatChoice::Rtstruct,
            sets: WhichSets::Changed,
            images: false,
            doses_and_plans: false,
            uids: UidChoice::Keep,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SaveReport {
    /// Relative to the run folder, or absolute.
    pub folder: String,
    /// One CSV per table.
    pub csv: bool,
    /// One readable summary (Markdown).
    pub text: bool,
}

impl Default for SaveReport {
    fn default() -> Self {
        SaveReport {
            folder: "reports".into(),
            csv: true,
            text: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadFolders {
    /// The folder whose subfolders are the cases.
    pub path: String,
    /// Which subfolders: `*` is all, `P*` those starting with P.
    pub pattern: String,
    pub workspace: Workspace,
}

impl Default for LoadFolders {
    fn default() -> Self {
        LoadFolders {
            path: String::new(),
            pattern: "*".into(),
            workspace: Workspace::Auto,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadFromArchive {
    /// The archive's folder; empty is the station's (Tools > PACS).
    pub archive: String,
    /// The patient's ID or name, or a pattern with `*`.
    pub patient: String,
    /// Words of the study's description, its date (YYYYMMDD) or its Study
    /// Instance UID; empty takes the newest.
    pub study: String,
    pub workspace: Workspace,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Anonymize {
    /// Inside the run folder, or absolute; `{input}` is the study's title.
    pub folder: String,
    pub remove_private: bool,
    pub remap_uids: bool,
    /// Clear the study and series descriptions too.
    pub clear_descriptions: bool,
}

impl Default for Anonymize {
    fn default() -> Self {
        Anonymize {
            folder: "anonymized/{input}".into(),
            remove_private: true,
            remap_uids: true,
            clear_descriptions: false,
        }
    }
}

/// One text prompt, and the name its result is filed under.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptRule {
    /// What the prompt says: a structure name (liver, pancreas).
    pub structure: String,
    /// What it is called in the study; empty keeps the prompt.
    pub name: String,
}

impl PromptRule {
    pub fn landed_name(&self) -> String {
        if self.name.trim().is_empty() {
            self.structure.trim().to_string()
        } else {
            self.name.trim().to_string()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SegVolText {
    pub prompts: Vec<PromptRule>,
    /// The sliding-window refinement pass (slower, sharper).
    pub refine: bool,
    /// Probability threshold of the mask.
    pub threshold: f32,
    pub output: OutputKind,
    pub set: SetChoice,
    pub set_label: String,
    pub names: NameClash,
    pub device: Device,
}

impl Default for SegVolText {
    fn default() -> Self {
        SegVolText {
            prompts: vec![PromptRule {
                structure: "liver".into(),
                name: String::new(),
            }],
            refine: true,
            threshold: 0.5,
            output: OutputKind::Structures,
            set: SetChoice::Own,
            set_label: "SegVol".into(),
            names: NameClash::Counter,
            device: Device::Auto,
        }
    }
}

/// How the two operands of *Combine structures* are joined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CombineOp {
    /// A ∪ B, or A alone when B is free.
    #[default]
    Union,
    Intersect,
    /// A minus B.
    Subtract,
}

impl CombineOp {
    pub const ALL: [CombineOp; 3] = [CombineOp::Union, CombineOp::Intersect, CombineOp::Subtract];

    pub fn label(self) -> &'static str {
        match self {
            CombineOp::Union => "A ∪ B (or A alone)",
            CombineOp::Intersect => "A ∩ B",
            CombineOp::Subtract => "A − B",
        }
    }

    pub fn bool_op(self) -> crate::structops::BoolOp {
        match self {
            CombineOp::Union => crate::structops::BoolOp::Union,
            CombineOp::Intersect => crate::structops::BoolOp::Intersect,
            CombineOp::Subtract => crate::structops::BoolOp::Subtract,
        }
    }
}

/// A margin in millimetres: one number for every direction, or one per
/// patient direction overriding it. Negative shrinks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MarginMm {
    pub uniform_mm: f64,
    pub right_mm: Option<f64>,
    pub left_mm: Option<f64>,
    pub anterior_mm: Option<f64>,
    pub posterior_mm: Option<f64>,
    pub superior_mm: Option<f64>,
    pub inferior_mm: Option<f64>,
}

impl MarginMm {
    pub fn margin(&self) -> crate::structops::Margin {
        let u = self.uniform_mm;
        crate::structops::Margin {
            right: self.right_mm.unwrap_or(u),
            left: self.left_mm.unwrap_or(u),
            anterior: self.anterior_mm.unwrap_or(u),
            posterior: self.posterior_mm.unwrap_or(u),
            superior: self.superior_mm.unwrap_or(u),
            inferior: self.inferior_mm.unwrap_or(u),
        }
    }

    /// `+5 mm`, or the structops description of a directional margin;
    /// empty for none.
    pub fn describe(&self) -> String {
        let m = self.margin();
        if m.is_none() {
            String::new()
        } else if m.is_uniform() {
            format!("{:+} mm", m.right)
        } else {
            m.describe()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Combine {
    pub op: CombineOp,
    /// Applied to A (and to B) before they are joined.
    pub margin_a: MarginMm,
    pub margin_b: MarginMm,
    /// Applied to the result.
    pub margin: MarginMm,
    pub fill_holes: bool,
    pub close_mm: f64,
    pub keep_largest: bool,
    pub min_volume_cm3: f64,
    pub name: String,
    pub output: OutputKind,
    pub set: SetChoice,
    pub set_label: String,
    pub names: NameClash,
}

impl Default for Combine {
    fn default() -> Self {
        Combine {
            op: CombineOp::Union,
            margin_a: MarginMm::default(),
            margin_b: MarginMm::default(),
            margin: MarginMm {
                uniform_mm: 5.0,
                ..MarginMm::default()
            },
            fill_holes: false,
            close_mm: 0.0,
            keep_largest: false,
            min_volume_cm3: 0.0,
            name: "PTV".into(),
            output: OutputKind::Structures,
            set: SetChoice::Own,
            set_label: "Combined".into(),
            names: NameClash::Counter,
        }
    }
}

/// What *Rename or delete* does to the structures its rules name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenameAction {
    #[default]
    Rename,
    Delete,
}

impl RenameAction {
    pub const ALL: [RenameAction; 2] = [RenameAction::Rename, RenameAction::Delete];

    pub fn label(self) -> &'static str {
        match self {
            RenameAction::Rename => "rename",
            RenameAction::Delete => "delete",
        }
    }
}

/// One rule: the structures named like `from` get the name `to`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenameRule {
    /// A name, or a pattern with `*` and `?`.
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rename {
    pub action: RenameAction,
    pub rules: Vec<RenameRule>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Transfer {
    /// What it lands as; empty keeps the target's name.
    pub name: String,
    pub output: OutputKind,
    pub set: SetChoice,
    pub set_label: String,
    pub names: NameClash,
}

impl Default for Transfer {
    fn default() -> Self {
        Transfer {
            name: String::new(),
            output: OutputKind::Structures,
            set: SetChoice::Own,
            set_label: "Transferred".into(),
            names: NameClash::Counter,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CopyToPhases {
    pub landing: Landing,
    pub names: NameClash,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Dvh {
    /// Words of the dose's label; empty takes the study's first dose.
    pub dose: String,
    /// Metrics separated by commas: D95%, D2cc, V20Gy, V20Gy[cc], Dmean.
    pub metrics: String,
    /// Constraints, one per line: `Heart Dmean < 5`, `PTV D95% >= 25`.
    pub protocol: String,
    /// A protocol file (the DVH window's format), read when the run starts.
    pub protocol_file: String,
    /// Bin width in dose units; 0 derives it from the dose maximum.
    pub bin_width: f64,
    /// Put the cumulative curves in the report too.
    pub curves: bool,
}

impl Default for Dvh {
    fn default() -> Self {
        Dvh {
            dose: String::new(),
            metrics: "D95%, D2%, Dmean, Dmax".into(),
            protocol: String::new(),
            protocol_file: String::new(),
            bin_width: 0.0,
            curves: false,
        }
    }
}

/// Which dose *Dose estimation* measures against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoseKindChoice {
    /// The first dose, whatever its type.
    #[default]
    Any,
    Physical,
    /// RBE-weighted.
    Effective,
}

impl DoseKindChoice {
    pub const ALL: [DoseKindChoice; 3] = [
        DoseKindChoice::Any,
        DoseKindChoice::Physical,
        DoseKindChoice::Effective,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DoseKindChoice::Any => "the study's dose",
            DoseKindChoice::Physical => "the physical dose",
            DoseKindChoice::Effective => "the RBE-weighted dose",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DoseMetrics {
    pub dose_kind: DoseKindChoice,
    /// Words of the dose's label; empty takes the first of that type.
    pub dose: String,
    /// The columns, separated by commas.
    pub metrics: String,
}

impl Default for DoseMetrics {
    fn default() -> Self {
        DoseMetrics {
            dose_kind: DoseKindChoice::Any,
            dose: String::new(),
            metrics: "Volume, Dmean, Dmin, Dmax, D95%, D2%".into(),
        }
    }
}

/// What *File in the archive* files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportSource {
    /// What an Export DICOM step of this run wrote of the study; the folder
    /// it was read from when none did.
    #[default]
    Exported,
    /// The folder the study was read from.
    Read,
}

impl ImportSource {
    pub const ALL: [ImportSource; 2] = [ImportSource::Exported, ImportSource::Read];

    pub fn label(self) -> &'static str {
        match self {
            ImportSource::Exported => "what the run exported",
            ImportSource::Read => "the folder it was read from",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchiveImport {
    /// The archive's folder; empty is the station's.
    pub archive: String,
    pub source: ImportSource,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Drr {
    /// Gantry angles, degrees, separated by commas.
    pub angles: String,
    pub couch_deg: f64,
    /// At the beams of the study's plan instead (angles and isocentre).
    pub plan_beams: bool,
    /// Dark bone on a light background, as a radiograph looks.
    pub invert: bool,
    /// Image size, pixels (square).
    pub size_px: usize,
    /// Inside the run folder, or absolute; `{input}` is the study's title.
    pub folder: String,
    /// Also file each image as a planar image of the study.
    pub file_into_study: bool,
}

impl Default for Drr {
    fn default() -> Self {
        Drr {
            angles: "0, 90".into(),
            couch_deg: 0.0,
            plan_beams: false,
            invert: true,
            size_px: 512,
            folder: "drr/{input}".into(),
            file_into_study: true,
        }
    }
}

/// A 2D/3D registration of an image series to its study's planar images.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Register2d3d {
    /// The planar images, by number or label, separated by commas; empty is
    /// every planar image that states its own geometry.
    pub images: String,
    /// `intensity`, `markers` or `hybrid`.
    pub method: String,
    /// `ncc`, `gc`, `gd`, `pi`, `lncc` or `mi`.
    pub metric: String,
    pub translations_only: bool,
    /// Half the size of the clip box about the isocentre, mm; 0 for none.
    pub clip_mm: f64,
    /// The clip box about this structure instead, `clip_margin_mm` larger
    /// on every side; empty for none.
    pub clip_structure: String,
    pub clip_margin_mm: f64,
    /// Rays integrate inside the box only, rather than the box choosing the
    /// pixels compared.
    pub clip_rays: bool,
    pub threshold_hu: f32,
    pub levels: usize,
    /// The finest level's longest side, pixels.
    pub pixels: usize,
    /// Find the markers in the CT rather than among its points of interest.
    pub detect_markers: bool,
    /// Also file the DRRs at the answer as planar images of the study.
    pub file_drrs: bool,
    /// Where the registration object, the DRRs and the report go: inside
    /// the run folder, or absolute; `{input}` is the study's title. Empty
    /// writes nothing.
    pub folder: String,
    /// Where the DRRs of the intensity search are rendered.
    pub device: Device,
}

impl Default for Register2d3d {
    fn default() -> Self {
        Register2d3d {
            images: String::new(),
            method: "intensity".into(),
            metric: "gc".into(),
            translations_only: false,
            clip_mm: 0.0,
            clip_structure: String::new(),
            clip_margin_mm: 10.0,
            clip_rays: false,
            threshold_hu: -800.0,
            levels: 3,
            pixels: 256,
            detect_markers: false,
            file_drrs: true,
            folder: "setup/{input}".into(),
            device: Device::Auto,
        }
    }
}

/// The `fixed:moving` pairs of a [`Register2d`], as written; `None` when
/// one is not of that form or there is none.
pub fn parse_pairs(text: &str) -> Option<Vec<(String, String)>> {
    let v: Option<Vec<(String, String)>> = text
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            let (a, b) = t.split_once(':')?;
            let (a, b) = (a.trim(), b.trim());
            (!a.is_empty() && !b.is_empty()).then(|| (a.to_string(), b.to_string()))
        })
        .collect();
    v.filter(|v| !v.is_empty())
}

/// 2D/2D registrations of a study's planar images, in pairs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Register2d {
    /// `fixed:moving` per match, by number or label, separated by commas
    /// (`1:3, 2:4`).
    pub pairs: String,
    /// `intensity`, `points`, `points_then_intensity` or `deformable`.
    pub method: String,
    /// `ncc`, `gc`, `gd`, `pi`, `lncc` or `mi`.
    pub metric: String,
    /// `shift`, `shift_rotation` or `similarity`.
    pub dof: String,
    pub levels: usize,
    pub pixels: usize,
    /// Find markers of this size (mm) for the points methods; 0 for none.
    pub markers_mm: f64,
    /// Read the matches (two views, placed) as one 3D correction, filed
    /// under the study's setups.
    pub as_setup: bool,
}

impl Default for Register2d {
    fn default() -> Self {
        Register2d {
            pairs: "1:2".into(),
            method: "intensity".into(),
            metric: "gc".into(),
            dof: "shift_rotation".into(),
            levels: 3,
            pixels: 256,
            markers_mm: 0.0,
            as_setup: false,
        }
    }
}

/// Structures projected onto planar images as 2D contours.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectStructures {
    /// Structure names, separated by commas.
    pub structures: String,
    /// Planar images by number or label, separated by commas; empty is
    /// every image that states its geometry.
    pub images: String,
    /// At the study's last setup rather than at the plan.
    pub at_setup: bool,
    /// The set's label; after the pose when empty.
    pub set: String,
}

/// The study moved by a pose: a 2D/3D registration's, or the displacement
/// given here (planned point to where it is found, about the series'
/// centre).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PositionedCopy {
    pub translation_mm: [f64; 3],
    pub rotation_deg: [f64; 3],
}

/// A synthetic CT from an MR or CBCT series.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SynthesizeCt {
    /// The app's key: `sct_mr`, `sct_cbct`, `sct_mr_cbct`, `sct_mr_dixon`,
    /// or a checkpoint folder's.
    pub app: String,
    /// Every checkpoint of the app (the published recipe) rather than
    /// CV_0 alone.
    pub all_checkpoints: bool,
    /// Test-time mirrors besides the plain pass, 0 to 2.
    pub tta: usize,
    /// Also the members' spread as a second series.
    pub uncertainty: bool,
    /// What sets the air outside: `network`, `classical`, `none`, or the
    /// name of a structure on the image.
    pub mask: String,
    pub device: Device,
    /// Where the series' files go: inside the run folder, or absolute;
    /// `{input}` is the study's title.
    pub folder: String,
}

impl Default for SynthesizeCt {
    fn default() -> Self {
        SynthesizeCt {
            app: "sct_mr".into(),
            all_checkpoints: false,
            tta: 0,
            uncertainty: false,
            mask: "network".into(),
            device: Device::default(),
            folder: "sct/{input}".into(),
        }
    }
}

/// The phases of a breath predicted from one CT ([`crate::breathing`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictBreathing {
    /// The phase the CT was taken in, percent.
    pub source_phase: f64,
    /// Where the lobes come from: `total` (1.5 mm), `fast` (3 mm) or
    /// `structures` (the five lobes already on the CT).
    pub lobes: String,
    /// Carry every structure of the CT onto the phases.
    pub carry: bool,
    /// Structures that move as the lungs do though the lobes leave them out
    /// (a tumour), separated by commas; carried in any case.
    pub moves_with_lungs: String,
    /// File the five lobes as structures of each phase.
    pub file_lobes: bool,
    /// The lungs slide along the chest wall rather than drag it along.
    pub sliding: bool,
    pub device: Device,
    /// Where the series' files go: inside the run folder, or absolute;
    /// `{input}` is the study's title.
    pub folder: String,
}

impl Default for PredictBreathing {
    fn default() -> Self {
        PredictBreathing {
            source_phase: 70.0,
            lobes: "total".into(),
            carry: true,
            moves_with_lungs: String::new(),
            file_lobes: true,
            sliding: true,
            device: Device::default(),
            folder: "breathing/{input}".into(),
        }
    }
}

/// The posture model between two or three images ([`crate::workflow::posture`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Posture {
    /// `auto` (or empty: the sacrum when every scan sees all of it, else
    /// the middle vertebra every scan sees whole, else the largest such
    /// bone, else the image), a structure on every state, `image` or
    /// `scanner`.
    pub anchor: String,
    /// `diffeomorphic` or `linear`.
    pub mode: String,
    /// Rigid bodies, comma separated; empty: the bones; `none`: none.
    pub bodies: String,
    /// A B-spline residual on top of the bodies.
    pub residual: bool,
    /// The residual's control lattice, mm.
    pub residual_grid_mm: f64,
    /// The residual's bending penalty.
    pub residual_reg: f64,
    /// The residual's measure: `mi` (mutual information) or `msd` (mean
    /// squares).
    pub residual_metric: String,
    pub lattice_mm: f64,
    pub reach_mm: f64,
    /// Fit and draw the scans as they are, couch and chair included; by
    /// default each state is its patient only (outside its EXTERNAL to air).
    pub whole_scan: bool,
    /// The WEPL to each structure along a beam at these IEC angles.
    pub wepl: bool,
    pub gantry_deg: f64,
    pub couch_deg: f64,
    /// Three states: bodies on curves through the middle one.
    pub smooth_chain: bool,
}

impl Default for Posture {
    fn default() -> Self {
        let r = crate::workflow::posture::default_residual();
        Posture {
            anchor: "auto".into(),
            mode: "diffeomorphic".into(),
            bodies: String::new(),
            residual: false,
            residual_grid_mm: r.grid_spacing_mm,
            residual_reg: r.regularization,
            residual_metric: residual_metric_key(r.metric).into(),
            lattice_mm: 6.0,
            reach_mm: 40.0,
            whole_scan: false,
            wepl: false,
            gantry_deg: 90.0,
            couch_deg: 0.0,
            smooth_chain: true,
        }
    }
}

/// A residual measure by the name the step's file keeps.
pub fn residual_metric_key(m: crate::registration::Metric) -> &'static str {
    match m {
        crate::registration::Metric::MutualInformation => "mi",
        _ => "msd",
    }
}

/// The residual measure a step's file names: `mi` or `msd`.
pub fn residual_metric(key: &str) -> Option<crate::registration::Metric> {
    match key.trim().to_ascii_lowercase().as_str() {
        "mi" | "mutual information" => Some(crate::registration::Metric::MutualInformation),
        "msd" | "mean squares" => Some(crate::registration::Metric::MeanSquares),
        _ => None,
    }
}

impl Posture {
    /// The canvas lines: mode and anchor (an empty one is *auto*), the
    /// bodies, the lattice and the residual.
    pub fn summary(&self) -> Vec<String> {
        vec![
            format!(
                "{}, anchor {}",
                Mode::from_key(&self.mode).map_or("?", |m| m.label()),
                if self.anchor.trim().is_empty() {
                    "auto"
                } else {
                    self.anchor.trim()
                }
            ),
            if self.bodies.trim().is_empty() {
                "rigid: the bones".to_string()
            } else {
                format!("rigid: {}", self.bodies.trim())
            },
            format!(
                "lattice {:.0} mm{}{}",
                self.lattice_mm,
                if self.residual {
                    format!(
                        ", residual {:.0} mm {}",
                        self.residual_grid_mm,
                        self.residual_metric.trim()
                    )
                } else {
                    String::new()
                },
                if self.whole_scan { ", whole scan" } else { "" }
            ),
        ]
    }

    /// What is wrong with the parameters.
    fn problems(&self, v: &mut Vec<String>) {
        if Mode::from_key(&self.mode).is_none() {
            v.push("the mode is diffeomorphic or linear".into());
        }
        if !(2.0..=30.0).contains(&self.lattice_mm) {
            v.push("the lattice is 2 to 30 mm".into());
        }
        if self.residual {
            if residual_metric(&self.residual_metric).is_none() {
                v.push("the residual's measure is mi or msd".into());
            }
            if !(5.0..=200.0).contains(&self.residual_grid_mm) {
                v.push("the residual's lattice is 5 to 200 mm".into());
            }
            if self.residual_reg.is_nan() || self.residual_reg < 0.0 {
                v.push("the residual's bending penalty is zero or more".into());
            }
        }
    }
}

/// One scan moved as a posture template's cohort moved
/// ([`crate::workflow::posture::predict`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictPosture {
    /// A template by name (the station's posture templates, as the posture
    /// window lists them) or a `.rdsposture-template` file.
    pub template: String,
    /// Move the organs the template has offsets for (else the bones alone).
    pub organs: bool,
    /// Move and draw the scan as it is, couch included; by default the
    /// patient only.
    pub whole_scan: bool,
    pub lattice_mm: f64,
    pub reach_mm: f64,
    /// Where the predicted image and structures are written as DICOM
    /// (inside the run folder unless absolute); empty: nothing is written.
    pub folder: String,
}

impl Default for PredictPosture {
    fn default() -> Self {
        PredictPosture {
            template: String::new(),
            organs: true,
            whole_scan: false,
            lattice_mm: 6.0,
            reach_mm: 40.0,
            folder: String::new(),
        }
    }
}

/// A pair's posture model kept as a sample for a posture template
/// ([`crate::posture::template`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostureSample {
    /// How the pair's model is built, as the *Posture model* step builds it.
    #[serde(flatten)]
    pub model: Posture,
    /// The sample's label in the template (a pseudonymised code; never read
    /// from the files); empty: the case's title (`{input}`).
    pub label: String,
    /// Where `sample.json` goes, inside the run folder unless absolute.
    pub folder: String,
}

impl Default for PostureSample {
    fn default() -> Self {
        PostureSample {
            model: Posture::default(),
            label: String::new(),
            folder: "posture-samples/{input}".into(),
        }
    }
}

/// FennecLens's body estimates of one CT.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyEstimate {
    pub device: Device,
}

/// A synthetic CT against a CT of the same patient.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvaluateSct {
    /// The water-equivalent thickness rows.
    pub wet: bool,
    /// HU to relative stopping power, `HU:RSP` pairs.
    pub hlut: String,
    /// TotalSegmentator on both, and the Dice of what it finds.
    pub structures: bool,
    /// The difference (sCT minus CT) as a series of the sCT's study.
    pub difference: bool,
    pub device: Device,
    /// Where the difference series' files go.
    pub folder: String,
}

impl Default for EvaluateSct {
    fn default() -> Self {
        EvaluateSct {
            wet: false,
            hlut: crate::sct::eval::Hlut::default().text(),
            structures: false,
            difference: false,
            device: Device::default(),
            folder: "sct/{input}".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_is_described_and_round_trips_its_defaults() {
        for k in Kind::ALL {
            let op = k.default_op();
            assert_eq!(op.kind(), k);
            assert!(!k.info().name.is_empty());
            let text = serde_json::to_string(&op).unwrap();
            let back: Op = serde_json::from_str(&text).unwrap();
            assert_eq!(back, op, "{text}");
            for spec in k.inputs() {
                assert!(!spec.accepts.is_empty(), "{:?} {}", k, spec.name);
            }
        }
        let n: usize = Category::ALL.iter().map(|c| Kind::of(*c).count()).sum();
        assert_eq!(n, Kind::ALL.len(), "every kind is in one palette group");
    }

    #[test]
    fn patterns_match_like_a_person_expects() {
        assert!(name_matches("target*", "target_volume"));
        assert!(name_matches("TARGET*", "target"));
        assert!(name_matches("*heart*", "Heart total"));
        assert!(name_matches("gtv?", "GTV1"));
        assert!(!name_matches("gtv?", "GTV12"));
        assert!(name_matches("heart total", "Heart Total"));
        assert!(!name_matches("heart", "heart total"));
        assert!(name_matches("*", "anything"));
        assert_eq!(
            split_names("target*, GTV*;\nPTV"),
            ["target*", "GTV*", "PTV"]
        );
    }

    #[test]
    fn organ_names_are_forgiving_and_checked() {
        assert_eq!(organ_label("heart"), Some(51));
        assert_eq!(
            organ_label("Lung upper lobe left"),
            organ_label("lung_upper_lobe_left")
        );
        assert!(organ_label("hearts").is_none());
        assert_eq!(organ_label("vertebrae_L6"), organ_label("vertebrae S1"));
        let bad = Op::AutoSegment(AutoSegment {
            organs: vec![OrganRule {
                organ: "hearts".into(),
                name: String::new(),
            }],
            ..AutoSegment::default()
        });
        assert_eq!(bad.param_problems().len(), 1);
        // A node on another model checks against that model's classes,
        // by name or by TG-263 name.
        let lobes = AutoSegment {
            model: "lungmask_lobes".into(),
            organs: vec![
                OrganRule {
                    organ: "lung upper lobe left".into(),
                    name: String::new(),
                },
                OrganRule {
                    organ: "Lung_RML".into(),
                    name: String::new(),
                },
            ],
            ..AutoSegment::default()
        };
        assert_eq!(lobes.label_of("lung upper lobe left"), Some(1));
        assert_eq!(lobes.label_of("Lung_RML"), Some(4));
        assert!(Op::AutoSegment(lobes.clone()).param_problems().is_empty());
        let unknown = AutoSegment {
            model: "nope".into(),
            ..lobes
        };
        assert_eq!(Op::AutoSegment(unknown).param_problems().len(), 1);
        // A workflow saved before the registry has no model and still runs
        // its variant.
        let old: AutoSegment = serde_json::from_str(r#"{"variant": "high_v3"}"#).unwrap();
        assert_eq!(old.auto_model().map(|m| m.key()), Some("total_v3"));
        assert!(!old.roi_crop && old.remove_small_blobs_mm3.is_none());
        // TotalSegmentator's options: the organs become the ROI subset of a
        // `total` model only.
        let crop = AutoSegment {
            roi_crop: true,
            robust_crop: true,
            remove_small_blobs_mm3: Some(200.0),
            ..AutoSegment::default()
        };
        let m = crop.auto_model().unwrap();
        let t = crop.task_options(&m);
        assert_eq!(t.roi_subset, ["heart"]);
        assert!(t.robust_crop && t.remove_small_blobs_mm3 == Some(200.0));
        assert!(Op::AutoSegment(crop.clone()).param_problems().is_empty());
        let other = AutoSegment {
            model: "lung_vessels".into(),
            organs: vec![],
            ..crop
        };
        assert_eq!(Op::AutoSegment(other).param_problems().len(), 1);
    }
}
