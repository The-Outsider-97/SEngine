# SGEO integration

The authoritative native SGEO implementation is the upstream `src.utils.sgeo` facade at the revision pinned in `configs/slai.lock.json`. The engine must reuse it for document validation, revisions, saving, geometry evaluation, rigging and animation rather than implement a competing SGEO parser or authoring format.

The planned asset compiler translates validated source content into disposable runtime buffers; source IDs and revision/digest references survive the mapping. Runtime simulation does not silently rewrite authoring documents. Preserve SGEO coordinate conventions and explicit conversions at runtime boundaries.

Native animation and skinning support does not imply full skinned/animated GLB interoperability. Any additional interchange capabilities require explicit upstream qualification. This file describes intent, not implemented integration.
