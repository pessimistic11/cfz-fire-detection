# BlueFlame-RGBT v1.0

## Overview

**BlueFlame-RGBT** is a paired RGB–thermal dataset for close-range gaseous flame recognition.
Each nominal acquisition links a visible-spectrum RGB image, an 8-bit thermal visualization
(IR8), and the corresponding raw 16-bit thermal frame (IR16).

Finalized dataset counts:
- total acquisitions: **6,660**;
- flame-present (`positive`): **4,558**;
- flame-absent (`negative`): **2,102**;
- complete RGB/IR8/IR16 triplets: **6,659**;
- known all-zero IR16 frames: **11**.

## Sensors and geometry

- RGB: Samsung smartphone connected through Iriun Webcam.
- Thermal: TOPDON TC001.
- Native raw thermal resolution: **256 × 192 pixels**.
- The cameras were mounted on a common rigid support.
- Approximate optical-axis separation: **15 cm**.
- Approximate scene distance: **0.5–4 m**.

RGB and thermal images correspond to the same nominal acquisition event but are
**not pixel-wise registered**.

## Modalities

- **RGB**: visible-spectrum scene image.
- **IR8**: 8-bit thermal visualization, mainly for visualization and qualitative inspection.
- **IR16**: raw 16-bit thermal frame. The distributed files preserve the original sensor
  values and are not clipped, rescaled, standardized, or converted to 8 bit by the
  publication-packaging process.

## Public source-session names

The public release uses language-neutral English source-session identifiers:

- `flame_present_01`
- `flame_present_02`
- `flame_present_03`
- `flame_absent_01`
- `flame_absent_02`

The numeric suffixes identify acquisition-source sessions. They should not be interpreted as
additional semantic flame subclasses.

Stable public acquisition identifiers use the prefixes:

- `BF_FP01`, `BF_FP02`, `BF_FP03` for flame-present source sessions;
- `BF_FA01`, `BF_FA02` for flame-absent source sessions.

## Package structure

```text
BlueFlame-RGBT_v1.0/
├── README.md
├── LICENSE.txt
├── CITATION.cff
├── SHA256SUMS.txt
├── metadata/
│   ├── master_manifest.csv
│   ├── leakage_groups.csv
│   ├── split_manifest_rgb.csv
│   ├── split_manifest_ir16.csv
│   ├── split_manifest_fusion.csv
│   └── thermal_confounder_annotations.csv
├── BlueFlame-RGBT_RGB.zip
├── BlueFlame-RGBT_IR8.zip
└── BlueFlame-RGBT_IR16.zip
```

Archive-internal paths are organized as:

```text
RGB/<source_session>/<filename>
IR8/<source_session>/<filename>
IR16/<source_session>/<filename>
```

For example:

```text
RGB/flame_present_01/blue_flame_000001_RGB.jpg
IR8/flame_present_01/blue_flame_000001_IR8.png
IR16/flame_present_01/blue_flame_000001_IR16.png
```

## Train, validation, and test partitions

**The ZIP archives are intentionally not physically divided into `train`, `val`, and `test`
directories.** They contain one non-duplicated copy of each available image, organized by
modality and public source session.

Recommended partition membership is defined by the **`split` column** in the
modality-specific manifests:

- `metadata/split_manifest_rgb.csv`
- `metadata/split_manifest_ir16.csv`
- `metadata/split_manifest_fusion.csv`

The `split` value is one of:

- `train`
- `val`
- `test`

The same row also provides the archive-relative image path, class label,
`visual_group_id`, and `leakage_component_id`.

### Why the supplied split should be used

**Do not create a random image-level split for benchmark comparisons.**

Sequential observations can originate from the same or closely related physical scene.
The finalized dataset contains **1,521 refined visual groups**. Related visual groups were
connected into leakage components using the finalized visual-similarity procedure, and each
complete leakage component was assigned to exactly one of `train`, `val`, or `test`.

The release was explicitly audited so that:

- train ∩ validation leakage components = **0**
- train ∩ test leakage components = **0**
- validation ∩ test leakage components = **0**

Researchers who construct alternative partitions should keep every
`leakage_component_id` wholly within a single partition.

## master_manifest.csv

Each row corresponds to one nominal acquisition. Important fields include:

- `capture_id`: stable public acquisition ID;
- `label`: `positive` or `negative`;
- `target`: 1 or 0;
- `source_session`: public English source-session identifier;
- public archive-relative RGB/IR8/IR16 paths;
- existence and usability flags;
- `visual_group_id`;
- `leakage_component_id`;
- finalized `split`.

## Usability and quality control

Usability is modality-specific. Known incomplete or invalid observations are documented
through flags rather than silently deleted.

One nominal acquisition is incomplete, so each modality archive contains **6,659 files**
for **6,660 nominal acquisition records**.

The flame-absent class is not synonymous with thermally inactive content. Selected warm
non-flame objects and regions are described in
`metadata/thermal_confounder_annotations.csv`.

## Recommended use

1. Use the supplied leakage-aware benchmark partitions.
2. Prefer raw IR16 for quantitative thermal analysis.
3. Estimate data-dependent preprocessing parameters from the training split only.
4. Do not assume RGB and thermal images are pixel-aligned.
5. Respect modality-specific usability flags.
6. Interpret `negative` as flame absent, not thermal activity absent.
7. If defining a new split, never divide a `leakage_component_id` across partitions.

## License

Creative Commons Attribution 4.0 International (CC-BY-4.0)

https://creativecommons.org/licenses/by/4.0/

Confirm institutional compatibility with this license before final Zenodo publication.

## Citation

Please cite the Zenodo dataset record and the accompanying *Fire* publication.
Update `CITATION.cff` with the complete author list before publication.
The Zenodo DOI can be added after deposition.
