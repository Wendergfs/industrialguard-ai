# Dataset provenance and identity

## MPDD

**Corroborated public-source facts:** the public `stepanje/MPDD` repository identifies the Metal Parts Defect Detection Dataset, describes normal training and mixed validation with pixel masks, requests citation of the 2021 ICUMT paper, and links its download to a VUT account's SharePoint folder. The repository root `LICENSE` contains CC BY-NC-SA 4.0 terms. Current public source: [README](https://github.com/stepanje/MPDD/blob/main/README.md), [LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE). The browser observation is not pinned to a commit/blob in this report; do not treat a current page as proof of what existed on the historical download date.

**Owner-declared:** the project owner reports downloading `MPDD (1).zip` from the README-linked VUT SharePoint resource through SharePoint's ZIP transformation flow. Earlier records list archive SHA-256 `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`, size 1,825,041,283 bytes, 1,346 images, and 282 masks. The archive digest is recorded in prior audit artifacts; it was not recomputed during this phase. The prior Phase 11.4 inventory report records no exact duplicate image/mask hashes, but that inventory is not authorization evidence.

**Unverified:** download date/account event; exact SharePoint objects included in the ZIP; exact output of the transformation service; whether the local bytes match those historical records today; whether the repository license clearly covers the externally hosted archive and every included third-party component; legal ownership and authority to grant rights. Domain matching and a README link do not prove the exact local archive's origin.

## MVTec AD

MVTec's official dataset page describes 15 categories, defect-free training images, test images, and pixel-precise anomaly masks, and explicitly says the data are released under CC BY-NC-SA 4.0. Prior project audit records report archive SHA-256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`, 5,354 images, 15 categories, and 1,258 masks. These are carried-forward audit values, not rechecked in this phase. The official source does not establish remote project usage history or dataset authorization under the project's runtime governance process.

## Provenance rules

- Keep the whole-archive digest distinct from per-file hashes, manifest/inventory fingerprints, and evidence-document hashes.
- Record the source URL, exact repository revision/blob, observation date, and method when a future snapshot is captured.
- Record owner declarations separately from independently corroborated facts.
- Hash the exact local evidence bytes; mark SHA integrity separate from source authenticity and substantive review.
- Never infer sample identity from count, ordering, category, or a filename pattern.
- Preserve the original archive and historical records. This phase did not open or decode dataset images/masks and did not rehash archives.

## Citation

Jezek, S., Jonak, M., Burget, R., Dvorak, P., & Skotak, M. (2021). “Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions.” *2021 13th International Congress on Ultra Modern Telecommunications and Control Systems and Workshops*, 66–71. DOI: [10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567).

