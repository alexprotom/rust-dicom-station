# Documentation

Each page here covers one area.

| Page | Contents |
|---|---|
| [architecture.md](architecture.md) | Design, functional overview, module map, the tool windows, background jobs, the model folder, conventions, testing |
| [architecture-diagram.html](architecture-diagram.html) | Architecture scheme |
| [viewer.md](viewer.md) | Loading - folders or individual files, with or without a reconstructable volume - volume reconstruction, the MPR layout, window/level, the patient ▶ study ▶ series tree, the four workspaces and comparing them, planar images, interaction bindings, appearance, the graphics backend |
| [rt-objects.md](rt-objects.md) | RTSTRUCT, RTDOSE, RTPLAN, REG, RT treatment records, and how their reference chains are resolved |
| [registration.md](registration.md) | The four registration engines, local registration, analytics, vector fields, fusion, the transform simulator, verification |
| [registration-2d3d.md](registration-2d3d.md) | 2D/3D registration: the CT's pose from kV radiographs, a room-mounted pair or portal images, by intensity, by markers or both; the conventions, the couch readout, the setups, the positioned copy, the files, validation |
| [planar-2d.md](planar-2d.md) | Planar images: 2D contours (drawn on the panes, projected from the CT's structures, carried), presentation states written and read, 2D/2D registration (rigid, points, markers, deformable), a setup from two 2D matches |
| [propagation.md](propagation.md) | Carrying contours and segmentations across a registration |
| [volumes.md](volumes.md) | How every volume is calculated: voxels-based, surface-based (a closed triangle surface reconstructed from the contours), planimetry, the propagation volumes - the exact rules and formulas |
| [star-target-propagation.md](star-target-propagation.md) | Step by step: a cardiac target from the CCT onto every 4DCT phase, anchored on the heart, in the viewer and from the MCP server |
| [posture-model.md](posture-model.md) | The posture model (*Tools ▸ Posture model*): the way from one position of a patient to another - the anchor, rigid bodies on screws blended into an invertible path, a residual, bodies on curves through a chain's states; playing it (live slices on the GPU, a Jacobian wash, the first state's dose carried for display only), the tables (WEPL along a beam among them) of what each structure, bone and joint did, the checks, the exports, the CLI, the MCP tool and the workflow step |
| [motion-4d.md](motion-4d.md) | 4D groups, the per-phase register ▸ propagate ▸ measure pipeline, motion metrics, ITV generation, the results and their charts, structure comparison (Dice, HD95, the rigid offset), the details table and transfer |
| [drr.md](drr.md) | Digitally reconstructed radiographs (*Image generation ▶ DRR*): the two projectors, the geometry (patient positions, RT images, calibrated rooms), kV and MV attenuation, the comparison, filing into the planar images |
| [dvh.md](dvh.md) | Dose-volume histograms: sampling, axes, metrics, protocol constraints, CSV export, the analytic phantom |
| [contours.md](contours.md) | Drawing and editing RT structures as contours: the polygon, spline, freehand, brush, nudge and live-wire tools, the drawing modes, interpolation, tidying, points of interest, templates and the set lock |
| [segmentation.md](segmentation.md) | Interactive segmentation: brush, eraser, geodesic region growing, the 3D view, mask → RTSTRUCT |
| [generators.md](generators.md) | Making a structure without drawing it: a grey-level window (in HU or SUV) with a limiting structure, the basic shapes, an isodose level, the reconstructed field of view |
| [structure-algebra.md](structure-algebra.md) | Boolean operations, margins in patient directions, cropping, cleanup |
| [body-contour.md](body-contour.md) | The body / EXTERNAL contour: the classical and the model-assisted method, CT and MR, verification |
| [auto-segmentation.md](auto-segmentation.md) | Automatic segmentation: the 90 models of the registry (TotalSegmentator CT, MR, task and licensed models, the nnU-Net v1 tumour models, MRSegmentator, lungmask, MONAI, CT-FM, VISTA-3D, NV-Segment-CTMR, FennecSeg) and your own nnU-Net folders, their pipelines, the CPU/GPU engines, validation, TG-263 names, licensing |
| [segvol.md](segvol.md) | Prompt-driven segmentation: box / point / text, the SegVol re-implementation, weights and licensing |
| [medsam2.md](medsam2.md) | Slice propagation: the MedSAM2 re-implementation, validation, weights and licensing |
| [body-estimates.md](body-estimates.md) | Age, sex, weight and height from a CT: FennecLens rebuilt natively, the six FennecSeg models and the measurements, the fusion models and the image model, the "unknown" flags, where it is (Image information, MCP, workflows, `lens_cli`), validation against the reference library, limits, licensing |
| [synthetic-ct.md](synthetic-ct.md) | Synthetic CT from MR or CBCT: the TotalSynth apps and your own checkpoints, the module, the recipe as KonfAI runs it, the sCT as a series of the study, the evaluation against a CT (HU errors, SSIM, water-equivalent thickness, organ Dice), costs, validation, licensing |
| [breathing-motion.md](breathing-motion.md) | A predicted 4DCT from one chest CT: MONAI-Physio's lung motion model, the module, the lobes and the structures that move, what it does and how it differs from the reference, validation on a real 4DCT, limits, licensing |
| [interactive-segmentation.md](interactive-segmentation.md) | Interactive segmentation: clicks, boxes, scribbles and lassos with nnInteractive, clicks with VISTA-3D's point mode; how each works, validation, licensing |
| [pacs.md](pacs.md) | The local patient archive: the window, the on-disk layout, filing, loading, sending changes back |
| [pacs-server.md](pacs-server.md) | The PACS server `rds-pacs`: serving one station's archive to others, setting it up on the local network and over the internet (VPN, forwarded port, reverse proxy), pairing a station, the mirror and the outbox, tasks run on the server, phones and tablets, security, the configuration and command line, the protocol |
| [workflows.md](workflows.md) | Workflows: the program's steps wired into a graph in the editor, saved as a file and run again on other data - in the background or step by step in the viewer; the steps, the run folder, the heart-anchored example, the file format, adding a step |
| [mcp.md](mcp.md) | The MCP server `rds-mcp`: driving the station's tools from an AI assistant, the heart target propagation prompt, the PHI gate and redactor, the configuration file |
| [export-and-tools.md](export-and-tools.md) | DICOM export, structures as surfaces (STL, OBJ, OpenUSD, a 4D group animated), saving a picture of the views, the model manager, the anonymizer, the test-data generator |
| [release-versioning.md](release-versioning.md) | Versioning, the branch workflow, how CI produces a release, publishing to winget, the Snap Store and Homebrew |
| [snap.md](snap.md) | The Linux snap: installing, what the confinement allows, where the files are, graphics, the MCP server, building and publishing |
| [macos.md](macos.md) | The macOS package: the two disk images, the first launch, where the files are, Metal, the MCP server in the bundle, building, signing, notarisation and Homebrew |
| [android.md](android.md) | The Android package: installing, all files access, what differs on a tablet, where the files are, the `packaging/android/` crate, building, signing and releasing |
| [ios.md](ios.md) | The iOS package for iPad and iPhone: installing (TestFlight, ad hoc, sideloading), getting studies onto the device, the folder picker, what differs on a tablet and a phone, the zoom that fits a phone, where the files are, the `packaging/ios/` crate, building, signing and releasing |
| [example-data.md](example-data.md) | The bundled example patient: contents, source, citations, license |
