# MPDD Documentary Evidence Package — Owner Review Draft

> **DRAFT — NOT REGISTERED — NOT SIGNED — NOT APPROVED**
>
> This document is a source-pinned review aid only. It is not a governance evidence record, license decision, Trust Root approval, dataset authorization, or permission to train.

**Observation date:** 2026-11-30
**Dataset:** MPDD
**Current project status:** `AUDIT_PENDING`; license status `UNVERIFIED`; training remains `NO_GO`.

## 1. Purpose and limits

This dossier prepares verifiable public-source references and owner/reviewer templates for a future documentary evidence review. It distinguishes current public repository facts from the owner-reported download path and historical archive metadata. No claim is made that the linked SharePoint content or the historical local archive is licensed merely because a root `LICENSE` file exists.

No governance registry, manifest, quarantine entry, Trust Root, signature, license status, or execution authorization was changed or created. The templates below are not registered evidence records.

## 2. Public source pin

### Observation method

On 2026-11-30, the public MPDD GitHub page was inspected without authentication. `git ls-remote` returned commit `07425ed9b9a4accd67aa049e6abf9f0464a90190` for `refs/heads/main`. A temporary bare Git repository outside the project fetched the commit with `--filter=blob:none` to inspect commit/tree metadata. Subsequent `git cat-file -e` checks caused Git to lazy-fetch the README and LICENSE text blobs; the LICENSE text was searched for its license title and for dataset-specific wording. A local object listing showed the README and LICENSE text blobs present and the `samples.png` blob absent. The README was also read through the public rendered page. No checkout, image blob, dataset archive, or mask content was fetched or inspected. The README SharePoint link was not authenticated; read-only navigation redirected to Microsoft sign-in. No SharePoint archive or transformation URL was opened.

The pinned revision is the state of `main` observed on the date above. The pin does **not** prove which revision was present at the time of the historical download.

### Immutable identities

| Item | Immutable reference | Git blob ID | What was observed |
|---|---|---|---|
| Repository | `https://github.com/stepanje/MPDD` | — | Official public MPDD repository. |
| Observed branch | `refs/heads/main` | — | `main` pointed to the commit below when queried on 2026-11-30. This branch name is mutable. |
| Commit | [`07425ed9b9a4accd67aa049e6abf9f0464a90190`](https://github.com/stepanje/MPDD/commit/07425ed9b9a4accd67aa049e6abf9f0464a90190) | — | Commit date `2024-07-24T09:07:23+02:00`; subject `Update README.md`. |
| README | [`README.md` at the pinned commit](https://github.com/stepanje/MPDD/blob/07425ed9b9a4accd67aa049e6abf9f0464a90190/README.md) | `84fa535765b6ff7c7af74330d3a2df35aa7a1725` | Dataset description, external download hyperlink, paper link, and citation request. |
| LICENSE | [`LICENSE` at the pinned commit](https://github.com/stepanje/MPDD/blob/07425ed9b9a4accd67aa049e6abf9f0464a90190/LICENSE) | `cbe5ad1670406e4402217edfb82d2c56af7e8631` | Root license file contains CC BY-NC-SA 4.0 legal text. |

Blob IDs are Git object identities, not archive hashes. The commit tree supplied the IDs; the later lazy-fetch obtained the two public text blobs so their object presence could be checked. The local object inventory contained those two blobs and no `samples.png` object. Future reviewers should retain these immutable links rather than cite `main` alone.

### README download target

The pinned README's download anchor targets a folder under `vutbr-my.sharepoint.com`, within the VUT account path `/personal/xjezek16_vutbr_cz/`. The unique share identifier and query string are omitted here because they are not needed to identify the host and may function as an access link. This path-level description is not a content fingerprint. The owner separately supplied a ZIP transformation endpoint on `westeurope1-mediap.svc.ms` with path `/transform/zip`; that endpoint was not accessed, and its query parameters are not reproduced.

## 3. What the public material establishes about licensing

### Explicit statements

- The README identifies the subject as “Metal Parts Defect Detection Dataset (MPDD),” describes it as a dataset with pixel-precise defect masks, and says it can be downloaded through the linked resource.
- The README asks users of “the dataset in this repository” to cite Jezek et al. (2021), DOI `10.1109/ICUMT54235.2021.9631567`.
- The root `LICENSE` at the pinned commit contains CC BY-NC-SA 4.0 legal text.

### Scope conclusion

The README does **not** explicitly state that the root CC BY-NC-SA 4.0 license applies to the MPDD dataset as a whole, to every file in the external SharePoint archive, or to third-party material that might be included there. The LICENSE file itself is located at repository root but, in the reviewed text, does not name MPDD, the linked archive, the archive owner, or an item-by-item scope. The README's reference to “the dataset in this repository” is a citation instruction; it is not an explicit license-scope statement.

Accordingly:

- **Explicit dataset-level license statement:** not found in the README text inspected.
- **Repository-level notice:** a CC BY-NC-SA 4.0 `LICENSE` exists at the repository root at the pinned revision.
- **Inference:** repository layout and a README download link suggest the license may have been intended to cover MPDD, but that inference alone is insufficient to claim that the externally hosted archive is licensed in its entirety.
- **Owner statement:** the owner reports downloading the archive via the linked VUT SharePoint source and has declared academic/non-commercial project intent in an existing unsigned attestation. Neither statement establishes rights ownership or license scope.
- **Unresolved:** whether the repository licensor applied CC BY-NC-SA 4.0 to the entire external dataset archive, whether all contributors had authority to license all components, and whether any files or third-party rights are excluded or separately licensed.

The exact clarification question for the MPDD authors is:

> “At the pinned MPDD repository revision `07425ed9b9a4accd67aa049e6abf9f0464a90190`, does the root `LICENSE` (CC BY-NC-SA 4.0) apply to the complete MPDD dataset archive linked from `README.md` and hosted on the VUT SharePoint folder, including all images and annotation masks? Are any archive contents excluded, third-party-owned, or covered by separate terms, and who is the rights holder authorized to license those contents?”

An author response is not assumed. If the owner chooses to rely on the public notice without external clarification, that must be recorded as an owner decision with its rationale and uncertainty; it must not be represented as an explicit dataset-level statement found in the README.

## 4. Attribution and citation notes for owner review

The README requests the following citation:

> Jezek, S., Jonak, M., Burget, R., Dvorak, P., & Skotak, M. (2021). “Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions.” 2021 13th International Congress on Ultra Modern Telecommunications and Control Systems and Workshops (ICUMT), 66–71. DOI: [10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567).

If the dataset is treated as licensed under CC BY-NC-SA 4.0, review the [official license legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). In particular, attribution, a link to the license, and indication of modifications apply when sharing licensed material; NonCommercial limits use; ShareAlike applies to shared Adapted Material. This dossier does not decide whether any model weights, metrics, visualizations, or other output are Adapted Material, and does not authorize redistribution of raw images, masks, or the archive.

## 5. Draft owner declaration — review and adoption required

The following text records the owner's supplied statement and historical project metadata. It is a draft for owner review, not a signed attestation. The owner must correct any inaccuracy before adopting it.

> **Owner acquisition declaration (draft):** I report that I downloaded the file identified as `MPDD (1).zip` from the VUT SharePoint resource linked by the MPDD repository README. I report using the SharePoint ZIP transformation/download flow. Existing project audit records list the archive's historical SHA-256 as `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. This digest was **not recalculated during the Phase 11.4/11.5 provenance review**. The download date, account audit history, exact SharePoint items included, and exact transformation output remain unverified. This declaration reports my recollection; it is not independent confirmation that the archive bytes came from the linked folder or that every archive component is licensed.

Fields intentionally left unfilled:

- Owner identity and role: `[owner to complete if adopting]`
- Declaration date: `[owner to complete; do not backdate]`
- Download date/time: `unknown / not verified`
- Account audit or download receipt: `not provided / not verified`
- Archive hash status for this review: `historical value only; not recalculated`

## 6. Reviewer decision template — leave blank until review occurs

| Review field | Reviewer completion |
|---|---|
| Reviewer identity | `[not completed]` |
| Reviewer role / authority | `[not completed]` |
| Review date | `[not completed]` |
| Sources reviewed | `[list exact immutable URLs and local evidence file hashes]` |
| Claims independently corroborated | `[not completed]` |
| Claims based only on owner declaration | `[not completed]` |
| License-scope decision for the linked archive | `[not completed; cite evidence and limits]` |
| Third-party content / rights questions | `[not completed]` |
| Outstanding questions | `[not completed]` |
| Decision | `[PENDING — no approval implied]` |
| Rationale | `[not completed]` |
| Reviewer signature / evidence reference | `[not completed; no signature exists]` |

The reviewer must not mark a claim “verified” solely because the source URL uses a VUT SharePoint domain or because the archive SHA appears in historical reports. A reviewer should distinguish source-path corroboration, owner declaration, archive-byte identity, and rights-holder/license scope as separate claims.

## 7. Proposed mapping to existing evidence schema — no records created

The schema `schemas/governance_evidence.schema.json` supports `dataset_origin` and `license`. The MPDD governance policy currently requires signed evidence. The mapping below is a design proposal only; no `evidence_id`, record, signature, or registry update is created.

| Proposed type | Evidence source content | Schema mapping when separately authorized | Limits |
|---|---|---|---|
| `dataset_origin` | Final owner acquisition declaration plus source-chain review note: pinned repository commit, README/LINK path, owner-reported SharePoint ZIP flow, and historical archive digest with its “not recalculated” limitation. | `subject_dataset=mpdd`; `subject_sample=null`; `source_type=local_file`; `source_ref` points to a reviewed dossier under the configured local evidence root; `content_sha256` is computed over the finalized dossier; `verification_method=local_sha256`. Set `verification_status=INTEGRITY_VERIFIED`, `verified_at`, and `verifier` only after actual local byte verification and named review. | A local hash verifies dossier bytes, not whether the download occurred or whether the external archive matches them. The archive SHA is a claim recorded in the dossier, not `content_sha256` for that dossier. |
| `license` | Final reviewer decision citing the immutable README/LICENSE sources, exact question/response if obtained, project-use purpose review, and conditions/limits. | Same local-file integrity pattern; source should include the exact immutable references and a clear reviewer decision. Owner/reviewer identity and date remain blank until real review. | Do not use this type to turn the root license into an explicit dataset-level grant. If authors do not clarify scope, state that uncertainty in the source and decision. |

For either type, a plain `remote_reference` to GitHub or SharePoint remains unverified by the current runtime; the verifier does not fetch or authenticate remote content. If this package is later converted into actual evidence, snapshot/capture the reviewed source materials or review note as local files and hash those exact bytes. A signature is still required by current policy after Trust Root approval, and signs the record; it does not prove the truth of its claims. No private key or Trust Root operation is part of this draft.

## 8. Existing status and remaining steps

The current local registry remains unchanged: MPDD `governance_status=AUDIT_PENDING`, `license_status=UNVERIFIED`, `research_status=AUDIT_PENDING`, `authorized_usages=[]`, and the evaluation protocol remains `BLOCKED`. The existing owner attestation remains unsigned and identity-unverified. The draft manifest retains unresolved provenance references. None of these states is changed by this document.

Before this material could become registered evidence, the owner/reviewer would need to:

1. Confirm the declaration wording and keep missing acquisition details unknown.
2. Resolve license scope through a documented owner decision and, if needed, an author clarification.
3. Preserve exact local source snapshots and compute their evidence-file hashes in a separately authorized task.
4. Complete the review template without self-attributing independent verification that did not occur.
5. Follow the existing Trust Root approval, pin, and evidence-signing workflow; do not bypass it.

Even then, this dossier alone would not authorize training. Dataset status, operation scope, protocol lock, sample-bound manifest provenance, and runtime readiness remain separate gates.

## 9. Restrictions and Git preservation

No MPDD archive, dataset image, or mask was opened, extracted, decoded, displayed, cached, or rehashed. No repository image blob was fetched; the temporary partial Git repository contains only commit/tree metadata plus the README and LICENSE text blobs. No SharePoint authentication or archive download occurred. No evidence record/signature, governance change, manifest update, Trust Root activation/pin, training, inference, calibration, evaluation, or benchmark occurred. No source or existing report was modified; only this draft was created in the project. A temporary bare Git metadata repository was left under the system temp directory. No staging, commit, push, reset, or cleanup was performed.

**Status:** `DRAFT — NOT REGISTERED — NOT SIGNED — NOT APPROVED`
**Training authorization:** none; MPDD training remains `NO-GO`.
