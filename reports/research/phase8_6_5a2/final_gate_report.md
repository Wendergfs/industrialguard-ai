# Phase 8.6.5A.2 — Final provenance and usage-history gate

## Decision: NO-GO for Phase 8.6.5B

No experiment is authorized. The deterministic split manifest from Phase
8.6.5A.1 was preserved unchanged. Proposed test development/sealed roles are
not released for use.

## History

- Confirmed local: PaDiM and PatchCore MVTec `screw` smoke runs each fitted on
  4 normal samples, calibrated on 4 normal validation samples, and evaluated
  4 official test samples (1 normal, 3 anomalous). Threshold selection was
  validation-only at q=0.995. Historical outputs do not contain per-image IDs.
- Confirmed local: no MVTec `metal_nut` checkpoint or result was found in the
  scoped local checkpoint/result/run locations. One local MLflow run is a
  synthetic Phase 4 verification run, not an identified MVTec run.
- Remote: not queried. The four required MLflow tracking variables were absent;
  authentication was not attempted. Remote MVTec usage remains unknown.
- Quarantine: all `screw` test samples stay quarantined because prior sample
  membership is unknown. All `metal_nut` test samples stay quarantined until
  remote history is reviewed. Do not infer identities from order or counts.

## Cross-dataset image hash comparison

Both locally available archives were fingerprinted and streamed. Image members
were hashed without decoding; all members under `ground_truth` were skipped.
MPDD test labels and masks were not read or inspected. MPDD had 1,346 image
members and MVTec had 5,354. There were no exact cross-dataset SHA-256 matches,
and no exact duplicate image hashes within either archive. There were 289
same-basename candidate pairs; basenames are non-unique and are not evidence of
content overlap. Perceptual/near-duplicate comparison was not attempted.

Archive SHA-256 values:

- MPDD: `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`
- MVTec: `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`

Full comparison details and pseudonymous same-basename candidates are in
`cross_dataset_hash_comparison.json`. It deliberately omits raw MPDD member
paths so split/defect directory labels are not disclosed.

## Provenance and licensing

The MVTec archive readme names the 2019 CVPR paper by Bergmann, Fauser,
Sattlegger, and Steger; states “Copyright 2019 MVTec Software GmbH”; and
identifies a Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License. It directs users to the rights holder for use under a
commercial-use clause. The archive includes `license.txt`.

That notice does not independently establish chain of title or suitability
for every intended use. The repository has no evidence describing collection
methodology, camera/acquisition conditions, annotators, annotation review, or
per-sample transformations. Intended-use compatibility with the full license
must be confirmed before acceptance. No missing facts have been invented.

## Validation evidence

- The existing MVTec archive and inventory sizes match the prior audit
  summary.
- Cross-dataset comparison: 1,346 MPDD image hashes and 5,354 MVTec image
  hashes; zero exact cross-dataset matches; zero internal exact duplicate
  groups.
- MVTec target mask checks from Phase 8.6.5A.1 remain: anomalous masks were
  present, readable, binary, non-empty, and dimension-matched; normal rows had
  no defect mask. Split fingerprint remains
  `9783e4f5e1bf8a2431ee4e65558e71ba8b6c842dafdfdd1d1275f0e7981f2636`.
- The prior manifest’s validation was structurally clean, but provenance and
  usage gates remain blocked. No archive or manifest was changed in this phase.

## Remaining blockers

1. Remote DagsHub history and owner confirmation are unavailable.
2. Exact previously scored `screw` test identities and historical normal
   fit/calibration identities were not persisted.
3. Dataset license suitability for the intended use needs confirmation.
4. Collection/acquisition conditions, annotation and human review provenance
   are undocumented locally.
5. Exact SHA-256 comparison rules out byte-identical cross-dataset images;
   re-encoded or transformed near-duplicates were not checked.

The old split manifest remains unchanged. New reports in this directory are
additive. No training, inference, evaluation, benchmark, DVC, Drive, DagsHub,
staging, commit, or push occurred. The pre-existing dirty working tree was
preserved.
