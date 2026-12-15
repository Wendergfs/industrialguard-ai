# Phase 8.6.5A.2 — MVTec provenance and licensing evidence

## Evidence inspected

The local MVTec TAR.XZ archive contains a root `readme.txt` and `license.txt`,
with identical copies under category directories. The root readme SHA-256 is
`60222d7e42a41e6e63ee6ed632d1149b76705fa49924b4c7594ebfc36f0a667c`; the
license file SHA-256 is
`a355a57937552790ebd751f8a8026b23882160ab73f1c38f8030456dfcf1a330`.
The archive documentation inventory is in
`archive_documentation_inventory.json`.

## Documented facts

- The archive readme requests citation of Paul Bergmann, Michael Fauser, David
  Sattlegger, and Carsten Steger, “A Comprehensive Real-World Dataset for
  Unsupervised Anomaly Detection,” CVPR 2019.
- The readme states “Copyright 2019 MVTec Software GmbH” and says the work is
  under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International License. It directs users to contact the publisher for uses
  covered by the commercial-use clause. The archive contains a `license.txt`
  with the identified license text.
- The local audit inventory records MVTec category, official split, normal vs
  anomalous role, defect-class directory, image/mask paths, dimensions, and
  successful image/mask validation counts. For the selected categories,
  anomalous records have mask paths and normal records have none. This is
  structural inventory information, not evidence of who annotated the masks.

## Missing or unverified facts

- The copyright notice is evidence of the notice in the distributed archive;
  it is not independent verification of complete ownership or chain of title.
- No project document records an acquisition methodology, sampling frame,
  camera/sensor model, lighting, viewpoint, or production-site conditions for
  the MVTec samples.
- No annotator identity, annotation instructions, review/adjudication record,
  or mask-quality evidence is present in the checked-in inventory.
- No project-held permission or legal review establishes that the planned use
  satisfies the license. The archive readme indicates a non-commercial license
  and a separate commercial-use clause; the full license must be checked for
  the intended use. This report is not a legal determination.
- The archive documentation does not provide per-image transformation
  provenance or human review evidence.

Accordingly, use for non-commercial research is described by the archive
license notice, but acceptance of this dataset into a project development
registry remains blocked pending confirmation of intended-use compatibility,
source authority, and the missing experimental provenance. No provenance,
annotation, or licensing evidence has been fabricated.
