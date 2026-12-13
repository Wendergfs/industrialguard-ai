# Phase 10.4 — MPDD Recovery Action Plan

## Status

**NO-GO for data use or benchmark execution today.** This plan continues from `phase10_dataset_evaluation_protocol.md`, `phase10_mpdd_validation_recovery.md`, and `phase10_benchmark_results.md`. No dataset/checkpoint was opened and no training, inference, or benchmark was run for this plan.

## 1. Official source and acquisition procedure

The current official [MPDD repository](https://github.com/stepanje/MPDD) README links its download to a VUT SharePoint folder. The README describes a normal-only training subset and a mixed normal/anomalous validation subset with pixel-precise defect masks. It asks users to cite Jezek et al., ICUMT 2021, DOI `10.1109/ICUMT54235.2021.9631567` ([paper record](https://doi.org/10.1109/ICUMT54235.2021.9631567)). The README does not publish a file tree or assert that its validation directory is named `validation` in the archive.

Owner-controlled acquisition procedure, only after license/use review:

1. Open the README-linked SharePoint download as the owner and acquire the archive manually. Do not use an automated downloader in this project workflow.
2. Preserve the downloaded original unchanged, outside the Git repository and outside generated experiment output directories. Record the observed download date/source in provenance; do not invent historical acquisition dates.
3. Set `INDUSTRIALGUARD_MPDD_ARCHIVE` only in the process that performs the approved checks. Never put the archive in Git, a source ZIP, or a public artifact.
4. Calculate the whole-file SHA-256 and compare it with the historical archive reference `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. A match establishes byte equality with that reference, not by itself the legal provenance or that SharePoint was the source. A mismatch is a stop condition; preserve the reference value and investigate a separately versioned archive rather than replacing it.
5. Before any extraction or member-level validation, resolve which official records are TRAIN and which are mixed DEVELOPMENT/VALIDATION. Never reinterpret a path classified `test` or `QUARANTINED` as validation. If the mixed official validation data cannot be distinguished from a quarantined split without opening that split, stop and seek an owner/reviewer decision; this plan does not release quarantine.

The acquisition source is observable in the public README, but the external archive's identity, license scope, and the owner's historical download event require separate evidence. A hash cannot prove who published a file.

## 2. Directory layout and parser compatibility

Configuration in `configs/dataset.yaml` sets archive format `zip`, expected root `MPDD`, and six required categories:

`bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, `tubes`.

The current `src/industrialguard/data/discovery.py::discover_images()` strips the optional leading `MPDD/` and recognizes this project layout:

```text
MPDD/<category>/train/good/<normal image>
MPDD/<category>/test/good/<normal image>
MPDD/<category>/test/<defect_type>/<anomalous image>
MPDD/<category>/ground_truth/<defect_type>/<image_stem>[_mask].<extension>
```

This is the **current code's** convention; it is not confirmed as the official MPDD archive layout. In particular, `discover_images()` does not recognize a category-level `validation` directory: it emits an unexpected-structure warning and marks the record unknown. The official README says “validation” semantically but does not show archive member paths. Therefore a physical `test/` directory cannot be presumed to be the README's validation subset, and a physical `validation/` directory cannot currently be ingested safely by the standard DataModule. Keep the discrepancy unresolved until the source layout is independently established and a separate, explicit split mapping is reviewed.

The code's mask convention keys by category, defect directory, and image stem; the anomalous image is paired with a member under `ground_truth/<defect_type>/`. No eligible local defect validation files were available to verify these pairs. Do not use foreground/object masks as defect masks.

## 3. Integrity and safe preparation tooling

### Existing utilities and their limits

- `scripts/run_dataset_audit.py` calls `run_audit()` over **every** configured dataset. For ZIPs `audit_dataset()` runs `ArchiveReader.test_integrity()`, which reads every member for CRC, then it discovers and validates records; `validate_records()` reads image/mask payloads to inspect metadata/content. This can touch MPDD TEST/quarantined members and the configured MVTec archive. **Do not run this script under the current no-TEST rule.** It also writes into `reports/dataset_audit` by default.
- `scripts/validate_dataset_governance.py validate --manifest ...` validates governance manifest structure/fingerprints; it is not archive verification and does not prove the current image bytes match the approved manifest.
- `IndustrialDataModule.prepare_splits()` binds inventory to archive membership and archive/inventory fingerprints, but it uses the existing discovery convention and requires governance authorization. It is not a safe substitute for resolving the official MPDD validation naming mismatch.
- `scripts/validate_validation_manifest.py` is not documented as an archive-scoped metadata-only verifier; do not use it to classify official archive splits until its exact input scope and access behavior have been reviewed.

No new tooling is added in Phase 10.4. A small standard-library-only metadata verifier is justified before acquisition is acted on, because current audit tooling reads payloads across all splits. Its reviewed contract should:

1. Read ZIP central-directory metadata and an explicit allowlist of category plus approved role; never extract members.
2. Fail closed on any split label/path not in `{train, approved_development}`. Reject `test`, `ground_truth` not explicitly paired to approved development anomalies, `quarantined`, unknown, symlink-like, traversal, duplicate, and ambiguous paths. Never infer validation from directory ordering or counts.
3. Report counts and relative member paths only for allowed roles. Do not print or parse test/quarantine entries beyond a deny decision on their path; do not read their payloads or CRCs.
4. Stream SHA-256 only over explicitly allowed source members after governance authorizes their verification. Keep archive SHA-256 as a separate whole-container identity; do not confuse it with member hashes.
5. Verify normal/anomalous labels from a reviewed role map, require a defect mask only for authorized anomalous development records, and match mask category/defect/stem exactly. Missing or duplicate pairs are fatal.
6. Emit versioned JSON/CSV to a new, non-overwriting report path; record archive digest, tool version, inventory fingerprint, role counts, warnings/errors, and no absolute personal paths.

An archive-level SHA-256 necessarily reads the whole archive byte stream as a container fingerprint; it does not decode or classify member contents. Do not run full ZIP `testzip()` under the current restriction because it decompresses/tests every member, including quarantined ones. A scoped member CRC/hash check is a separate operation and must exclude TEST/quarantined entries.

## 4. License and use authorization

The repository currently exposes a root [CC BY-NC-SA 4.0 LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE), but its README does not explicitly say that this repository-level license covers every image/mask in the externally hosted archive. The [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) defines NonCommercial as not primarily intended for or directed toward commercial advantage/monetary compensation; attribution conditions apply when sharing licensed material; ShareAlike conditions apply to shared adapted material. This is a description of the license, not a conclusion that the MPDD archive is covered.

Before use, obtain a recorded answer from the MPDD authors/rights holder to:

- Does the repository's CC BY-NC-SA 4.0 grant apply to the images and masks in the README-linked VUT SharePoint archive, and to all categories?
- Are any images, annotations, or third-party materials excluded or subject to separate terms?
- Is the described non-commercial academic/PFE research, internal experimentation, model training, and thesis reporting within the intended permission? What attribution/citation and notice should accompany reports and derived results?
- May checkpoints, anomaly maps, or other derivatives be shared in the thesis or public source repository, and what license/ShareAlike treatment is required?
- What separate written permission is needed for commercial deployment, product integration, paid demonstration, or transfer to a commercial entity?

Do not interpret an academic label as automatic legal clearance. Treat commercial deployment as unavailable absent a separate applicable permission. Do not change `dataset_governance.json`, create evidence, or authorize a usage based on this plan.

## 5. Model environment requirements

The checked `pyproject.toml` declares Python `>=3.11`, core `Pillow>=10.0` and `torch>=2.2`; optional extras are `models` (`torchvision>=0.25.0`, `anomalib>=2.7.0,<3`), `evaluation` (`numpy`, `scikit-learn`, `scipy` minimum versions), and `governance` (`cryptography>=41.0`). These are ranges, not a reproducible lockfile.

| Model | Implementation requirements | Resource/checkpoint requirement |
|---|---|---|
| PaDiM | Existing native implementation; Torch, Torchvision ResNet18, evaluation stack. Config `configs/models/padim.yaml` specifies pretrained `resnet18`, image size 256, batch 16, seed 42, feature dimension 50, epsilon 0.0001, patch batch 256, smoothing sigma 2.0. | The configured torchvision weight identity must be made available and verified locally; current Phase 10.3 check found it uncached. No trained checkpoint is needed before fitting; fitting produces the model checkpoint. Never use `--allow-pretrained-download` without a separate explicit approval.
| PatchCore | Existing native implementation; Torch/Torchvision ResNet18 and evaluation stack. Config uses image size 256, batch 16, seed 42, coreset ratio 0.05, max memory bank 2048, candidate cap 8192, query chunk 2048, sigma 2.0. | Same verified local pretrained ResNet18 requirement; fitting creates a memory-bank checkpoint. Do not substitute random weights for benchmark results.
| EfficientAD | Existing Anomalib integration (`anomalib>=2.7,<3`) plus Torch/Torchvision and evaluation stack. | Config fields `teacher_checkpoint` and `imagenet_penalty_dir` are `null`; both required resources must be acquired by an approved process and identity-verified locally. Training also creates the student/autoencoder checkpoint. No resource download is authorized by this plan.

Recommended Colab starting point: a CUDA GPU runtime with at least the VRAM required by the measured model configuration (use a T4-class 16 GB device only as a provisional minimum target; validate each model's peak use, especially EfficientAD, before allocating a full run). Capture actual GPU, VRAM, CUDA, driver, Python and library versions on the run. Colab does not guarantee a particular GPU or persistent resource quota; available hardware and limits can vary. See the [official Colab FAQ](https://research.google.com/colaboratory/faq.html) and select a GPU runtime only after dataset and governance gates pass.

After the exact runtime has been selected, the current source installation command is:

```bash
python -m pip install -e ".[models,evaluation,governance]"
python -m pip check
```

This resolves the project's open version ranges and therefore is **not bit-for-bit reproducible**. Before an actual benchmark, generate/review a platform-specific lock/constraints file from a tested Colab image and record its hash. In a preinstalled Colab GPU runtime, first record/check the existing Torch/Torchvision/CUDA versions; do not replace a working CUDA build casually. No dependency command was run in this phase.

## 6. Exact blockers and owner actions

| Priority | Blocker | Required owner/reviewer action |
|---|---|---|
| P0 | MPDD archive absent from configured process; only 8 unverified `bracket_black/train/good` cache files exist | Owner manually acquires the archive from the README-linked source after use review; preserve original; provide path in `INDUSTRIALGUARD_MPDD_ARCHIVE`; compare SHA-256 with historical reference. |
| P0 | License scope for external SharePoint data unresolved | Obtain written dataset-level licensing/use clarification from MPDD authors/rights holder and have the institution/project owner review it; record correct attribution/citation. |
| P0 | Official mixed validation vs current project split/path discrepancy unresolved | Reviewer reconciles source and archive member metadata without accessing entries classified TEST/quarantined. Never rename/relabel such members to bypass quarantine. If official validation is in quarantined scope, it stays unavailable. |
| P0 | Governance is `AUDIT_PENDING`, license `UNVERIFIED`, no authorized usages | Complete evidence-backed owner/reviewer approval for exact archive digest, inventory, sample IDs/content hashes, category and TRAIN/VALIDATION roles. Preserve the Trust Root/security checks. |
| P0 | No real-data Phase 10 runner can evaluate a development split while isolating official TEST | Implement and review a role-explicit development runner/DataModule adapter before any use; it must consume only signed TRAIN and approved DEVELOPMENT rows and never construct/read the test loader. Current `run_benchmark.py --validation-manifest` is explicitly unsupported; `run_benchmark.py` evaluates the official test split. |
| P1 | ResNet18 weights are not cached; CPU-only runtime | Select/record Colab GPU runtime and stage exact weights manually only after approval, verify expected identity/hash, disable implicit download. |
| P1 | EfficientAD Teacher checkpoint and penalty directory unset | Acquire the exact resources under approved terms and record hashes/configuration; otherwise mark EfficientAD unavailable and continue only if the remaining models are authorized. |
| P1 | No pinned environment lock | Test and freeze a platform-specific dependency lock; record it before experiments. |

## 7. Readiness conclusion

**Phase 10.4 readiness: BLOCKED.** The most important recovery finding is not simply “validation files missing”: the official README claims a mixed validation subset, while the project's current inventory/manifest exposes only a normal-derived validation role and the existing parser expects train/test paths. The safe next action is source/layout clarification plus owner-controlled archive recovery and governance review—not running the all-split audit or relabeling paths.

Do not run `scripts/run_dataset_audit.py`, `scripts/run_benchmark.py`, `scripts/evaluate_model.py`, or `scripts/train_model.py` until the owner actions above are complete and the runner is explicitly confirmed to exclude quarantined data. `run_dataset_audit.py` reads/validates image and mask payloads across configured archives; the benchmark/evaluation paths target official TEST; training is currently unauthorized and uses the project's normal-derived validation behavior.
