# MVTec AD license and use review

**Review date:** 2026-12-14  
**Project decision:** `PENDING`; no runtime usage is authorized.

## Verified public license facts

MVTec's official [MVTec AD dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) says the data are released under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`) and specifically says commercial use is not allowed. The page tells users who are unsure about the noncommercial condition to contact MVTec. This is a dataset-level statement by the official publisher, unlike relying only on a repository-level license file.

The [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) permits reproduction/sharing of licensed material and producing/sharing adapted material for NonCommercial purposes, subject to license terms and rights the licensor has authority to grant. If licensed material or an adaptation is shared, attribution conditions apply: retain supplied creator/copyright/license/disclaimer information and a practicable URI, state modifications, and provide the license reference. If adapted material is shared, ShareAlike conditions apply. The legal code does not grant trademark, patent, privacy, publicity, or other rights outside its defined scope. Creative Commons states it is not a law firm and does not give legal advice.

## Project-use assessment

The owner has declared an academic/noncommercial PFE/research purpose. That is relevant context, but does not establish the purpose of every future use, institutional approval, or rights in every third-party item. Academic affiliation alone is not the full license test; re-evaluate whether the activity is primarily intended for commercial advantage or monetary compensation. Commercial deployment, commercial consulting, sale, or commercial redistribution is not approved under the recorded license and would require a separate rights review/permission.

Local research use of the dataset is within the described license's noncommercial grant on its face, assuming MVTec's stated license applies to the material used and the actual purpose remains noncommercial. This documentation does not provide legal advice and does not override the project's Phase 9 governance gate. Project status therefore remains `PENDING` and runtime status `AUDIT_PENDING`.

## Outputs needing careful review

- **Raw archive/images/masks:** do not publish or redistribute them through GitHub, Colab packages, reports, or Drive shares. A license may grant noncommercial sharing rights subject to conditions, but this project has not approved redistribution.
- **Transformed data:** technical resizing/preprocessing is allowed by CC 4.0 where needed to exercise licensed rights and does not by itself necessarily create Adapted Material; the exact transformation and rights in resulting material remain context-dependent.
- **Trained weights/checkpoints:** whether a particular model is an adaptation of the dataset, and whether weights may be shared, depends on facts and applicable rights. Do not claim automatically that weights are or are not derivative. Keep checkpoints private until a reviewed sharing decision.
- **Visualizations/publications/portfolio:** public display/sharing may invoke license conditions. Use only necessary excerpts, include required attribution/license/modification notices, avoid exposing raw data beyond the reviewed scope, and request MVTec clarification if uncertain. No endorsement may be implied.
- **Metrics and aggregate results:** retain source attribution and distinguish exploratory/test-coupled historical results from independent validation. No assertion is made here about every jurisdiction's treatment of metrics or model outputs.

## Attribution record

The official MVTec paper is Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). “MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 9584–9592. DOI: [10.1109/CVPR.2019.00982](https://doi.org/10.1109/CVPR.2019.00982). Preserve the official dataset source URL, and include: “MVTec AD data are released under CC BY-NC-SA 4.0,” a link to that license, and a clear statement of modifications when required for a shared artifact. Confirm whether the planned context requires additional attribution or notices before publication.

## Clarification route

The official dataset page offers contact for questions and specifically invites inquiries about uncertain NonCommercial use. The owner/research lead should ask MVTec about the planned PFE context, retention of trained weights, inclusion of images/masks or overlays in presentations/publications, and any restrictions on noncommercial demonstrations. Do not send without owner review. No request has been sent and no response is recorded.

## Historical exposure

The local governance registry remains `AUDIT_PENDING`, with no authorized usages. `screw/test` is quarantined because prior PaDiM and PatchCore smoke evaluations used four official test samples each, but sample identities are unresolved. `metal_nut/test` remains quarantined with exposure unknown. The license does not release quarantined samples or authorize a benchmark.

