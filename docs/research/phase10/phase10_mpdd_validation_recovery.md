# Phase 10.3 — MPDD Validation Recovery Report

**Decision: VALIDATION RECOVERY BLOCKED — REAL-DATA EXECUTION NOT AUTHORIZED.** The official MPDD README describes a mixed normal/anomalous validation subset, but the local non-quarantined inventory and project draft manifest do not expose that split. The only current project `VALIDATION` assignments are a deterministic normal-only carve-out from `train/good`; they are not the official mixed validation set. The available extracted cache is incomplete and unverified.

No image or mask pixels, TEST records, quarantined files, checkpoints, or model weights were opened. No training, inference, calibration, evaluation, or benchmark was executed. The counts below come from existing inventory/manifest metadata and directory names only.

## 1. Source and license evidence

The official [MPDD repository README](https://github.com/stepanje/MPDD/blob/main/README.md) states that MPDD contains more than 1,000 images with pixel-precise defect masks, that its training subset contains anomaly-free samples, and that its validation subset contains normal and anomalous samples. It links the download to a VUT SharePoint folder. It also asks users to cite Jezek et al., *Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions*, ICUMT 2021, DOI [10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567).

The official repository currently contains a root [LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE) whose text is Creative Commons Attribution-NonCommercial-ShareAlike 4.0. The README does not explicitly state that this repository-level license applies to every dataset image, annotation, or the externally hosted SharePoint archive. The license's [official legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) describes attribution conditions for sharing licensed material, restricts licensed rights to NonCommercial purposes, and applies ShareAlike conditions when sharing adapted material. This describes the license text only; it does not establish that the dataset archive is covered by it or resolve third-party rights. No author was contacted. Do not redistribute the archive or derived material based solely on this review.

## 2. Local MPDD inventory recovery

The configured archive is `${INDUSTRIALGUARD_MPDD_ARCHIVE}` and the project root/cache variables are absent in this execution process. The project has no `data/` or `datasets/` directory at its root. The only MPDD cache path found under `.cache/datasets/mpdd/` is `bbb59d94b91751620dd0/`, containing a `bracket_black/` directory and `manifest.json`. Filename-only inspection of that category found eight files in `train/good`; no validation directory was present. The cache manifest's presence does not prove archive identity or authorize its use. The other five categories were not present in this cache.

The existing audit inventory has non-TEST rows for normal `train` data in all six categories. The project draft manifest divides a subset of those normal training records into TRAIN and VALIDATION roles. These validation records are all normal, have no defect-mask references, and are not an official mixed validation split.

| Category | Non-TEST inventory `train` normals | Draft TRAIN normals | Draft VALIDATION normals | Draft anomalous VALIDATION | Defect masks in eligible non-TEST validation records | Local cache presence |
|---|---:|---:|---:|---:|---:|---|
| `bracket_black` | 289 | 260 | 29 | 0 | 0 | 8 `train/good` files only; incomplete |
| `bracket_brown` | 185 | 167 | 18 | 0 | 0 | Not found |
| `bracket_white` | 110 | 99 | 11 | 0 | 0 | Not found |
| `connector` | 128 | 115 | 13 | 0 | 0 | Not found |
| `metal_plate` | 54 | 49 | 5 | 0 | 0 | Not found |
| `tubes` | 122 | 110 | 12 | 0 | 0 | Not found |
| **Total** | **888** | **800** | **88** | **0** | **0** | Partial cache only |

The draft VALIDATION rows are one-category or all-category subsets as follows: the frequently cited 29 records concern **`bracket_black` only**; the draft manifest has 88 normal validation-role records across all six categories. In both cases, their paths are under the normal training tree (`train/good`), so they support only normal-data analysis if separately authorized. They do not represent the official mixed validation subset described by the README.

The project inventory's non-TEST records contain no anomalous validation rows or mask references. The older governance inventory summary reports 282 anomalous images and 282 masks dataset-wide, but their per-category roles and mask pairings are not asserted here because those records are quarantined and were not inspected. Thus the report cannot confirm whether official mixed-validation anomalies/masks were downloaded, omitted from the local archive, mapped to a `test`-named directory by project convention, or absent for another reason. **Cause of the split discrepancy remains unresolved.**

No image-mask matching can be verified for an eligible anomaly validation set because none is represented in the eligible non-TEST manifest rows. The discovery code has path-based mask matching conventions, but code support does not demonstrate local files exist or that they are correct.

## 3. Governance and data-use decision

`configs/governance/dataset_governance.json` records MPDD `governance_status=AUDIT_PENDING`, `license_status=UNVERIFIED`, `research_status=AUDIT_PENDING`, and no authorized usages. `configs/governance/quarantine_registry.json` keeps the historical `bracket_black` test split quarantined with unresolved sample-level exposure. The Phase 12 report records that archive identity could not be verified and training stopped before data loading. Nothing in this phase changes those states.

The official README's public description is evidence that MPDD was designed with mixed validation labels and pixel-precise annotations; it is not evidence that this local project has that validation subset, that current files match it, that the exact archive is authorized, or that any quarantined project records may be used. Do not relabel quarantined records as VALIDATION or use them under a different name.

## 4. Required recovery actions

1. Obtain the exact source archive through the already documented owner-controlled process; do not download it automatically. Recompute the archive SHA-256 and verify archive integrity before extraction or image decoding.
2. Ask the MPDD authors to clarify whether the repository's CC BY-NC-SA 4.0 root LICENSE applies to all images and masks in the externally hosted dataset, and confirm permitted academic use and attribution. Preserve their response as provenance evidence; do not infer a grant from the README link.
3. Have a reviewer reconcile the official README's train/validation terminology with the project inventory's split/path terminology using authoritative source documentation and archive member names only. This step must not inspect or read any record already classified TEST or QUARANTINED.
4. If and only if an official validation subset can be identified without touching quarantined records, prepare a separately reviewed versioned manifest of its normal/anomalous members, image labels, masks, hashes, dimensions and image-mask stem pairing. A validator must prove non-overlap with TRAIN by sample identity and content hash.
5. Obtain explicit governance approval for the exact use, roles, archive fingerprint and manifest fingerprint before consuming any image bytes. The current 29/88 normal-only draft records are not an anomaly-evaluation substitute.

If official mixed validation records are among the project's current `test`/quarantine records, this task's test restriction forbids their use. They remain unusable until governance and historical-exposure review explicitly resolves the quarantine; renaming their split does not make them eligible.

## 5. MPDD license and attribution

The public README requests citation of the ICUMT 2021 paper. If the dataset material is in fact covered by CC BY-NC-SA 4.0, the license text requires appropriate attribution and license/reference notices when sharing licensed material, limits licensed rights to NonCommercial purposes, and imposes ShareAlike terms on shared adapted material. The root repository LICENSE alone does not settle whether the external archive or each item is licensed under it. Academic purpose also does not automatically establish that every planned use satisfies the license or institutional policy. The owner/project reviewer should resolve scope and use before dataset access; legal review is warranted if the material is to be redistributed or used outside the described non-commercial academic project.

## 6. Recovery outcome

- Official documentation describes mixed validation labels and pixel masks: **verified from the current public README**.
- Local eligible inventory/draft validation: **normal-only**, 29 for `bracket_black`, 88 across six categories.
- Local files: **incomplete**; only eight `bracket_black/train/good` files found in the existing cache; archive environment variable absent.
- Official anomalous validation records and matching masks locally: **not established**.
- Why official validation is not represented in eligible inventory: **unresolved**, not attributed to missing files or incorrect paths without evidence.
- License scope for the external archive: **unresolved**.
- Current MPDD training/evaluation approval: **none**.

**Stage A conclusion: RECOVERY NOT COMPLETE.** No TEST/quarantined record was accessed, decoded, or used.
