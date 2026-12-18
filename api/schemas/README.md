# Protocol v1

The installed command `sengine schema` exports [v1.json](v1.json) from the discriminated Pydantic union in [responses.py](../contracts/responses.py). Regenerate with Pydantic 2.13.4. Compare with `sengine schema | cmp - api/schemas/v1.json`. See [wire semantics](../../docs/API.md).
