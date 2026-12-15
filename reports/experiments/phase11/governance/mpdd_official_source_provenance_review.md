# MPDD Official-Source Provenance Review

**Review date:** 2026-11-30
**Purpose:** assess the newly reported MPDD acquisition path and propose a truthful origin-evidence update.
**Disposition:** provenance chain is more plausible and partially corroborated; the exact archive-to-download binding remains owner-declared and unverified. No governance or license status is changed by this report.

## 1. Executive summary

The official MPDD README identifies the dataset, provides a download hyperlink hosted on VUT Brno University's SharePoint domain, and requests citation of the associated 2021 paper. The same official repository contains a root `LICENSE` file with CC BY-NC-SA 4.0 terms. This corroborates a public distribution path from the project repository to a VUT SharePoint resource.

The owner reports that `MPDD (1).zip` was downloaded from that source via SharePoint's ZIP transformation endpoint. The owner also reports that an old Microsoft authentication link redirected to the same VUT SharePoint domain. The old authentication URL and the owner’s download event were not independently available for verification. The transformation endpoint was not opened or called. A common domain and a link in the official README support the claimed chain but do not establish that the exact locally audited archive was produced from the exact linked SharePoint contents.

The archive SHA-256 recorded in prior local reports is consistent everywhere checked: `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. This is a consistency check of recorded metadata only. It is not a fresh hash of the archive in this task and does not by itself prove the download source.

The minimal next evidence is a local, owner-reviewed source-chain receipt that separates public-source facts from the owner's acquisition declaration and binds the latter to the historical archive digest. The current governance evidence API can represent this as `dataset_origin`, but a remote URL alone remains `UNVERIFIED`; the receipt must be kept as a local evidence file, hashed, reviewed, and eventually signed under the existing policy. No evidence record or signature is created here.

MPDD remains `AUDIT_PENDING`; `license_status` remains `UNVERIFIED`; the Trust Root candidate remains inactive/unapproved; no trust pin or execution authorization is issued. Real-data training remains NO-GO.

## 2. Scope and handling

Reviewed local metadata and reports:

- `reports/experiments/phase11/phase11_final_report.md`
- `reports/experiments/phase11/phase11_next_steps_audit.md`
- `reports/experiments/phase11/phase11_4_governance_readiness_report.md`
- `reports/experiments/phase11/governance/archive_inventory_summary.json`
- `reports/experiments/phase11/governance/mpdd_license_review.json`
- `reports/experiments/phase11/governance/project_owner_usage_attestation.json`
- `reports/experiments/phase11/manifests/mpdd_governance_manifest_draft.json` (metadata only)
- `configs/governance/dataset_governance.json` (status only)
- `schemas/governance_evidence.schema.json`
- `src/industrialguard/data/governance_enforcement.py` (`verify_evidence_record` behavior)

The public [MPDD README](https://github.com/stepanje/MPDD) and [repository LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE) were inspected read-only. The README link to SharePoint was followed only far enough to observe its target and access behavior; it redirected to Microsoft sign-in and was not authenticated. No file was downloaded. The user-provided `svc.ms/transform/zip` endpoint was not contacted. No archive was opened, hashed, extracted, or inspected in this task. No image or mask was opened, decoded, or cached.

## 3. Provenance chain and evidence classification

| Chain step | Evidence observed | Classification | What it does not prove |
|---|---|---|---|
| Official project repository | Public repository `stepanje/MPDD`; README describes MPDD and links to a dataset download. | **Corroborated public fact.** See [official README](https://github.com/stepanje/MPDD). | Authorship/ownership of every dataset item or any changes to the repository after this review. |
| README to SharePoint | The README download hyperlink targets `vutbr-my.sharepoint.com`, under a VUT account path. A read-only attempt to open the link redirected to Microsoft sign-in. | **Corroborated link target/host.** No authentication or content retrieval. | The folder's current contents, file names, file version, access history, or that a particular ZIP was in the folder at the time of the owner's download. |
| Old Microsoft authentication link | The owner says a prior Microsoft authentication link redirected to the same VUT SharePoint domain. | **Owner-reported corroboration, not independently checked.** The original URL/redirect record was not supplied for this review. | That this older authentication event concerned MPDD or the same SharePoint folder/file. A shared tenant/domain alone is not an identity proof. |
| SharePoint ZIP transformation | The owner reports using SharePoint's ZIP-download transformation endpoint, whose supplied URL has host/path `westeurope1-mediap.svc.ms/transform/zip`. | **Owner-reported operation.** Endpoint not contacted; query parameters intentionally not repeated in this report. | Which source files were selected, the server-side transformation input, or exact output bytes. The hostname/path alone is not a content identity. |
| Local archive acquisition | The owner reports downloading `MPDD (1).zip` by that path. | **Owner declaration.** Download date, account audit log, and original download receipt were not available. | Independent proof of the downloader, download event, or source-content-to-archive mapping. |
| Archive byte identity | Prior Phase 11 report, archive summary, owner-purpose attestation, and manifest metadata all record SHA-256 `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. Prior report records size 1,825,041,283 bytes, 1,628 ZIP members, and a clean ZIP test. | **Consistent historical audit metadata.** Hash strings match across the inspected artifacts. | Fresh presence/integrity of the current archive, exact origin, or that SharePoint generated these bytes. No archive bytes were read in this task. |

### Chain conclusion

The evidence supports this **probable** chain:

`official MPDD repository → README download hyperlink → VUT SharePoint folder → SharePoint ZIP transformation → owner-reported local MPDD (1).zip`

Only the first two transitions are corroborated from the public README. The SharePoint ZIP operation and the identity of the local download are currently supported by the owner's statement and by a matching historical archive digest in project records. The digest proves only identity if recalculated against the archive; its presence in reports cannot independently prove where the bytes came from. A matching VUT domain is useful provenance context, not proof that the archive is the exact official dataset.

## 4. Historical hash and provenance-reference consistency

The following local records contain the same archive SHA-256:

- `reports/experiments/phase11/phase11_final_report.md` — historical archive audit result.
- `reports/experiments/phase11/governance/archive_inventory_summary.json` — `archive_sha256`.
- `reports/experiments/phase11/governance/project_owner_usage_attestation.json` — `dataset_archive_sha256`.
- `reports/experiments/phase11/manifests/mpdd_governance_manifest_draft.json` — `dataset_version` and `generation_metadata.archive_sha256`.
- `reports/experiments/phase11/phase11_4_governance_readiness_report.md` — prior readiness summary.

All record the digest `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`; the archive summary and prior final report also agree on the reported 1,825,041,283-byte size. The manifest's `dataset_source` points to `https://github.com/stepanje/MPDD`, while the archive inventory summary does not record a separate acquisition URL. The manifest's sample `provenance_ref` values remain `unresolved:mpdd-official-archive-and-owner-evidence`; these are not evidence IDs and do not resolve under current runtime governance.

The previous `mpdd_license_review.json` records the official repository and license URLs, but not the SharePoint acquisition path. The prior owner attestation binds the archive digest to the owner's declared project purpose, but explicitly remains unsigned, identity-unverified, and not a dataset-owner permission. This review adds the acquisition-path clarification as a report only; it does not edit those records.

## 5. License, attribution, and citation

The official repository's root [LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE) contains the [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). The README says the dataset is downloadable from its linked resource and requests citation of the associated paper. This strengthens the documented relationship between the repository and the dataset distribution link, but it is not an explicit file-by-file rights inventory for the external ZIP.

The paper citation requested by the README is:

> Jezek, S., Jonak, M., Burget, R., Dvorak, P., & Skotak, M. (2021). “Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions.” 2021 13th International Congress on Ultra Modern Telecommunications and Control Systems and Workshops (ICUMT), 66–71. DOI: [10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567).

Under CC BY-NC-SA 4.0, attribution and a license link are required when sharing licensed material; supplied creator/copyright/license/disclaimer notices should be retained where applicable, and modifications indicated. The license permits only NonCommercial use and imposes ShareAlike conditions when sharing Adapted Material. The legal code defines NonCommercial by whether use is primarily intended for or directed toward commercial advantage or monetary compensation; it is not an automatic academic exemption. CC also limits its grant to rights the licensor has authority to license and notes that other rights may apply.

The official README plus root LICENSE make it reasonable for the owner to document that the linked MPDD distribution is offered under CC BY-NC-SA 4.0, subject to the owner's scope review. They do not establish chain of title for every item in the ZIP. No legal conclusion is made about redistribution or whether model weights/derived outputs count as adapted material. The current `mpdd_license_review.json` and governance registry remain unchanged; `license_status=UNVERIFIED` and `project_use_approval=false` remain in force.

## 6. Proposed origin evidence update — not created

### Recommended evidence package

Add a small, non-image evidence dossier under the existing configured local evidence root (currently `configs/governance/evidence/`) only after owner review. It should distinguish at least these artifacts:

1. **Official-source snapshot:** a dated local copy or archival capture of the public MPDD README sections showing the download hyperlink and requested citation, plus the repository LICENSE. Record source URLs, capture date, repository revision/commit if available, and a local SHA-256 for each captured file. This verifies the captured bytes, not the web publisher's identity or license authority; the reviewer must compare the snapshot to the public official pages.
2. **Owner acquisition declaration:** a dated declaration by the owner stating that they downloaded the file identified as `MPDD (1).zip` from the README-linked VUT SharePoint resource using its ZIP download flow. Include the exact source link in a private controlled record if needed; do not include temporary credentials or access tokens. Mark download date/account logs as unknown unless supported. Include the historically recorded output SHA-256, but label it “historical project audit value; not recalculated for this review.”
3. **Archive identity receipt:** refer to the existing Phase 11 archive/inventory audit, recording its SHA-256, size, ZIP member count, and prior integrity result as historical evidence. Before any later execution, a separately authorized local check must recompute the archive SHA and verify exact inventory/member hashes; that operation is outside this review.
4. **Reviewer decision note:** record which claims are independently corroborated versus owner-declared, the license scope interpretation, unresolved limitations, reviewer identity/role, review time, and the exact prior report/manifest fingerprints considered. Do not claim an external author confirmation or university approval unless one is actually obtained.

### Candidate schema mapping

The existing `industrialguard.governance_evidence` schema supports `evidence_type=dataset_origin` and is sufficient without changing cryptographic architecture. The following is a field plan only, not a valid record, not an evidence ID assignment, and not signed:

| Schema field | Proposed value/policy |
|---|---|
| `evidence_id` | Owner-assigned stable ID after review, e.g. a non-secret `mpdd-origin-sharepoint-owner-declaration-v1`; placeholder only. |
| `evidence_type` | `dataset_origin`. A separate `license` evidence record may reference the official-source/license snapshot and project-use decision. |
| `subject_dataset` / `subject_sample` | `mpdd` / `null` (dataset-level evidence). |
| `source_type` / `source_ref` | `local_file` / safe relative path to the reviewed dossier inside `configs/governance/evidence/`. A bare GitHub/SharePoint URL as `remote_reference` remains unverified under runtime code. |
| `content_sha256` | Compute over the exact local dossier bytes after it is finalized. Do not reuse the archive SHA here; this field hashes the evidence source document. |
| `verification_method` / `verification_status` | `local_sha256` / `INTEGRITY_VERIFIED` only after the runtime verifies those exact local bytes. This means byte integrity, not source truth. |
| `verified_at` / `verifier` | Set only after a named reviewer actually performs the review; never prefill or invent. |
| `related_decision` | A concise reference to the dataset-origin/academic-use review decision; the decision itself remains pending until approved. |
| Signature | Required by the current MPDD registry policy for every registered evidence record. Sign only after Trust Root approval and an independent registry-pin process; this review creates no signature. |

The local runtime intentionally does not fetch/authenticate remote URLs. `verify_evidence_record()` returns external/remote evidence as `UNVERIFIED`; source documents used to satisfy the existing runtime gate must be local, hash-verified, and signed. A signed record authenticates the signer and exact bytes/metadata, not the truth of an acquisition claim. Human review remains essential.

## 7. What remains unverified and next steps

### Corroborated now

- The official MPDD repository README identifies MPDD, provides a download link, and requests the cited paper.
- The README's link points to a VUT SharePoint resource and access from this read-only browser redirected to a Microsoft login page.
- The official repository root LICENSE contains CC BY-NC-SA 4.0 terms.
- The historical archive SHA-256 string is consistent across the inspected reports and metadata.

### Owner-declared or unavailable

- That this owner downloaded the exact local archive from the README-linked folder using the ZIP transformation endpoint.
- That the old Microsoft authentication link referenced this same VUT SharePoint account/folder.
- Which exact SharePoint item(s) were included in the ZIP, the download timestamp, account audit trail, and whether the transformation service output matches the archived SHA-256.
- A fresh archive hash/integrity check in this review; explicitly not performed.
- Whether all archive contents are covered by the repository's license and whether any third-party rights apply.

### Minimal ordered actions

1. Owner reviews this distinction and confirms the acquisition declaration without adding unsupported details.
2. Preserve a local snapshot of the public README/LICENSE and the owner acquisition note in the controlled evidence root; hash the dossier after review.
3. If the owner's download history cannot reliably tie the file to the official linked folder, ask the MPDD authors to confirm the intended scope of the license/download or provide a verifiable source record. This is a targeted clarification, not a requirement created solely by the fact the link uses SharePoint.
4. In a later separately authorized integrity task, compare the current archive bytes to the historical SHA-256 and verify archive/inventory consistency without decoding images or masks if that constraint remains in force.
5. Only after the evidence and Trust Root are approved may the origin evidence be registered, signed, bound into a new reviewed manifest revision, and considered by the readiness gate.

## 8. Restrictions and final status

No dataset archive or image/mask bytes were accessed. No DVC, Drive, DagsHub, MLflow, or other private service was contacted. No registry, manifest, license status, evidence record, signature, Trust Root state/pin, source code, or historical result was changed. No training, inference, calibration, benchmark, or evaluation was performed. Existing local modifications were preserved; no Git index operation, commit, push, reset, or cleanup was performed.

**Conclusion:** the newly supplied route substantially improves provenance plausibility and provides a concrete origin-evidence plan. It does **not** yet prove the exact local archive came from that source. The training and license statuses remain unchanged and no training is authorized.
