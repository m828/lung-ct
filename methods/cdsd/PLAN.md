# CDSD-PM implementation contract

Branch: research/cdsd-pm. Preserve existing untracked plan; include the user-authorized design document. Upstream UNETR++ remains dcba1c6e8179b77e2ec72b5f4daced8926259f01.

Implement core-only frozen matching AFTER shared G2/G3 support validity; one patient, distance>5mm, ratio0.5–2. Shared crops use max(5,rG,rC); no resizing. G0 original path; G1 auxiliary segmentation/whole-GT keep; G2 adaptive rings; G3 fixed rings. One optimizer step per main update, independent auxiliary RNG, checkpointed projection/catalog state.

Deliver independent manifest/preparation/warmup/mining/branch/resume/evaluate/export CLI and actual UNETR++ subclass. Source-training-only plans/statistics; fixed-plans validation/target preparation. CPU geometry/loss/trainer/recovery/export tests, documented server checks, explicit public staging, commit and verified push. No full GPU training locally.

Dedicated DeepScientist runtime tools are not exposed in this session; implementation/audit records use local tools/files under the user's direct authorization. Scientific performance remains unverified until server experiments.
