# Project format

[Manifest](../contracts/project.py) defines project version 1. Export its structural schema with `python -c 'from slai_engine.domain.contracts.project import Manifest; import json; print(json.dumps(Manifest.model_json_schema()))'`. The engine also checks reference membership, identity uniqueness and aggregate size. Native SGEO schemas remain upstream.
