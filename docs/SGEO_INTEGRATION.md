# Static SGEO integration

The [document API](API.md#static-sgeo-documents) runs in the installed Linux application. SLAI at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82` owns the container, migration, scene, material and geometry contracts. No upstream change is required. Use the same SEngine wheel for both processes.

## Source and execution

1. The host resolves a regular project file or a committed handle. The authenticated worker verifies the scope, byte count and hash on a private anonymous descriptor. The normal channel carries only bounded request and result records. It never streams geometry per frame.
2. The worker calls SGEODocument.from_bytes and strict validation. SLAI's reader checks archive paths, member types, duplicate entries, expansion, content digests, schemas and required features. The engine allows 16 MiB compressed and 32 MiB expanded. Inspection includes up to 64 objects, 128 materials, 64 textures, 32 issue codes and 58,000 bytes of document metadata within the existing frame limit. Unsupported or excessive input fails closed.
3. On a build the worker binds a fresh SpatialSceneAdapter to the validated scene, revision and digest. Geometry comes from the facade's tessellate and world_transform. The upstream STEM, provenance and animation adapter factories are separate services. Static compilation needs no additional agent invocation. The host retains all authored metadata in SGEO checkpoints. Runtime records contain the rendering subset.
4. The immutable asset retains the source UUID, object UUIDs, material and image relationships, hashes and native meshes. A staging world applies parents before children and attaches a separate static box proxy to each surface. A fresh instance UUID scopes generation-checked native handles. A failed stage exposes no partial world. Worlds share C++ mesh ownership across instances, edits, clones and snapshots. Destroying the last reference releases the buffers. The Python asset owns encoded texture views. This phase allocates no GPU resources.

## Geometry policy

Both formats use right-handed +Z up and row-major affine matrices acting on column vectors. The basis change is identity. Input lengths in mm, cm and m become metres once. ObjectInfo.local and DocumentInfo.bounds retain source units. Surface.world_si stores the source world matrix with an SI translation. Surface.bounds describes the transformed mesh relative to its pivot.

The native scene preserves parent links and pivot positions. Each mesh bakes the full world linear part, including rotation, shear and nonuniform scale. Local runtime translations are differences between world pivots. A negative determinant reverses triangle order. Flat unit normals are recomputed from transformed edges. The compiler rejects singular or ill-conditioned transforms (condition number above 1e12), invalid indices, nonfinite coordinates and degenerate faces. It preserves native bottom-left UVs. No tangent-space normal map is compiled.

Indexed triangles and planar boxes retain their geometry. Curved primitives, NURBS surfaces and B-reps are display approximations. The pinned API exposes segment counts, with 32 radial segments and 16 latitude bands by default. It guarantees no absolute chord tolerance. Family instances use the evaluated geometry returned by SLAI. The original generators, exact surfaces and parameters remain in the document. Each collision box uses the mesh AABB with half extents clamped to at least 1 mm. Concavities, holes and thin sheets therefore have approximate collision. The 128-entity world limit includes these proxies. Each mesh allows up to 500,000 vertices and 500,000 triangles, pivot-relative coordinates within 50 km and box half extents up to 1 km.

The native mesh retains resolved linear PBR fields and texture slots in material_json. Base colour and emissive images are sRGB. Metallic-roughness and occlusion use linear data. The worker delegates PNG/JPEG structure and registry validation to SLAI, limits image sides to 8192, verifies encoded lengths and hashes, and requires UVs for textured geometry. Decoding and display quality are outside this headless contract.

## Files with a source of another program

SPADRA Modeller stores its editable model in the document metadata `modeller:model` and rewrites the SGEO objects from it at every save. The worker checks the stored model the way Modeller does when it opens a file, and reports it as `authoring` in the document information: intact, damaged or of an unknown version, its hash and revision, and what it holds that the objects do not. It never solves or rewrites that model.

- Every change of such a document is refused with `authored_source`, unless the batch starts with `detach`. That command drops the foreign model and writes `sengine:origin` with the document, revision, SHA-256 and the list of what was lost. Document and object identities stay.
- Undo of that revision publishes the content with the foreign model again. The original record is never changed.
- Merging or copying such a file keeps the same origin with the imported objects.
- An export of such an independent version over a file that holds a foreign model is refused with `authored_file`. Every other existing file still needs its expected digest.

Older projects need no migration. A document that was edited here before keeps its foreign model, is reported as `changed`, and is protected from the next edit on.

## Disposable compiled format

SEMA v1 starts with four ASCII magic bytes, a little-endian uint32 version and uint32 UTF-8 index length. The strict Index contract caps the JSON at 2 MiB. Encoded images follow in registry order. For each non-group surface the contiguous arrays are float64 XYZ positions, uint32 triangle triples, float64 unit normals per triangle and optional float64 UV pairs per vertex, all little endian. Counts determine offsets. The reader checks lengths before slicing, identity, topology, normals, texture links, bounds and exact end of input. The entire derivative is limited to 64 MiB. Digest checks occur at storage and transport boundaries.

The project-private worker cache uses document identity, revision, full source SHA-256 (including every embedded material and texture), SLAI commit, schema/compiler policy, precision, basis, backend and segment counts. External dependencies are never fetched. A source change makes a new document derivative. Within a session the worker keeps the buffers of each surface by their exact inputs, up to 128 MiB, so an edit computes only the surfaces that it changed. Distinct documents remain independently reusable. Entries and their digest files are atomically replaced under a directory lock. Missing or damaged entries regenerate. The cache keeps up to 64 derivatives and 256 MiB of payload per project. Increment the compiler policy token when evaluation semantics change.

A warm session retains one verified inspection record. A matching handle still requires the source bytes and their digest. On disk hits in a new session the worker reopens and validates the source. Cache contents live under operator-owned worker state outside the project. An interrupted or superseded job can leave a disposable content-keyed entry. The host rechecks the manifest before returning an asset. No cache entry selects the current revision.

## Persistence and limitations

User edits cover rename, transform, reparent, add, duplicate, remove, merge of another document, materials, material assignment, physics and display components, joints and clips. A batch of up to 512 commands is one revision. Components, cameras, lights and import sources live in namespaced SGEO metadata because SGEO has no fields for them. The worker uses apply with expected_revision, validates the candidate, serializes with dumps and reopens it through the facade. Scene equality and a single revision increment are required. The host constructs a candidate native world before publishing. The project keeps immutable source objects under their digest and atomically advances project.json last under an advisory directory lock. A failure before manifest replacement can leave an unreferenced object. Reopen the project to recover the committed state. After a directory sync error check the on-disk manifest before retrying. Cooperating writers must use the same lock. Concurrent external rewrites outside that protocol are unsupported.

An explicit file save has its own expected digest and atomic replacement. There is no cross-file atomicity guarantee. Undo and redo republish the content of an earlier checkpoint as a new revision. Quotas apply across history. At 120 records or 48 MiB the oldest superseded checkpoints leave the manifest. The newest checkpoint of each document always stays. Undo cannot return to a dropped checkpoint. The undo and redo steps of each document are kept in `history/` and survive a restart.

The pinned reader supports 0.1.0 and 0.2.0 migration in memory. Only explicit revision changes write 0.3.0. Tests inspect both legacy archives, compile and edit the 0.1.0 fixture, and reopen the saved 0.3.0 revision. Generated native fixtures exercise a group, reflection, nonuniform scaling, textured box, indexed mesh, parameterized box family, B-rep box, NURBS patch, sphere and cylinder.

Animation metadata is inspected through the facade. Joints and clips with translation, rotation, scale, visibility and joint tracks compile and play. The [native player](NATIVE_RUNTIME.md#rigs-and-recorded-runs) matches SLAI within 1e-9. Skinning, constraints, events and choreography are listed as exclusions and block compilation. Inverse kinematics is an editor tool that writes ordinary joint values. Retargeting, blending of clips, modifiers, point/curve rendering and normal maps are unqualified. No fallback pose or fabricated surface is used. Interchange remains with upstream adapters and their loss reports. The pinned GLB reader refuses animations, skins, morph targets and extensions. No engine GLB import/export or axis conversion is claimed.

## Qualification on 18 December 2026

Linux x86-64, Intel Xeon Platinum 8573C, CPython 3.12.16, GCC 14.2.0, CMake 3.31.10, pybind11 2.13.6, MuJoCo 3.3.7, NumPy 2.3.5 and Pydantic 2.13.4. SEngine base `be9d93bced166745e92677cec87ca01d19197bdb`. SPADRA revision `9dac4f421bd0c26857fd055cbae0c9dab1db1cd4`. Assets remain in their original repository.

| SPADRA source | Source bytes | Compiled bytes | Adopt ms | Validate ms | Build ms | Warm reload ms | Worker RSS bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| tests/fixtures/panels/panel_wide_cm.sgeo | 859 | 1,779 | 4,264 | 15.5 | 4.8 | 7.9 | 101,072,896 |
| library/models/Door panel - glazed.sgeo | 7,333 | 8,672 | 84.6 | 137.0 | 57.4 | 9.3 | 100,528,128 |
| modeller/examples/sunflower.sgeo | 554,061 | 2,147,386 | 13,871 | 13,047 | 3,408 | 55.7 | 129,654,784 |

Single observations in test order. Adoption includes inspection and manifest commit, with cold worker launch in the first row. Validation and build are worker timings on the next compilation, excluding session startup. Build includes adapter binding, compilation, cache publication and transfer preparation. Warm reload is host wall time for a repeated compile through native mesh registration. RSS is sampled after reload and includes the worker's other services. These are neither peak memory nor latency commitments. Heavy inputs may exceed the default 30-second deadline.

Use the [pinned two-environment setup](SLAI_INTEGRATION.md). Also install psutil 7.2.2 in the editor for the benchmark. Export SPADRA_ROOT as the absolute checkout path at the revision above. The editor and worker must both have the installed wheel. Run from SEngine with the editor environment activated.

```sh
python -m unittest discover -s tests_py -v
python -m slai_engine schema | cmp - api/schemas/v1.json
cmake --preset native
cmake --build --preset native -j3
ctest --test-dir build/native --output-on-failure
```

The installed discovery run passed 87 tests in 172.648 seconds, zero failures or skips. The additional dependency and expansion test passed separately in 6.555 seconds using `PYTHONPATH=tests_py python -m unittest -v test_documents.DocumentsTest.test_dependency_and_expansion`. Discovery now includes that test. Schema comparison matched. CTest passed both runtime and player tests, zero skips. Earlier attempts exposed an isolated-mode installation issue and a fixture that reused an existing document identity. The rerun used separate installations and independent fixture documents.

The parity test compares all generated triangles, transformed positions, UVs and resolved material bindings against the writer's facade, including reflected winding and parent translations. Binary64 relative and absolute tolerances of 1e-12 cover ordinary rounding at the metre-scale fixture. A ray checks the collision proxy separately. Failure tests cover malformed containers, unsupported requirements, invalid transforms and topology, stale handles, cancellation, quota violations, interrupted publication, locks and damaged caches.

In a separate test environment with pytest 9.2.0 and the pinned SLAI tests available, the following upstream checks passed 132 tests, zero skipped, one AnyIO pytest deprecation warning.

```sh
cd "$SLAI_ROOT"
python -B -m pytest -q -p no:cacheprovider --noconftest \
  tests/spatial_formats/test_sgeo_v02_glb_migration.py \
  tests/spatial_formats/test_sgeo_v02_materials_textures.py \
  tests/spatial_formats/test_sgeo_v02_brep_nurbs.py \
  tests/spatial_formats/test_modifier_phase0.py
```
