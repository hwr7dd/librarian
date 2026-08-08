"""LanceDB vector store adapter — embedded, disk-backed, no server required.

Like Chroma, this runs entirely in-process against a local directory
(default ./data/lancedb). Good option when you want a local/open-source
store but expect a larger corpus than you'd comfortably keep in Chroma, or
prefer LanceDB's columnar on-disk format.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from librarian.vectorstores.base import VectorMatch, VectorStore


class LanceDBVectorStore(VectorStore):
    name = "lancedb"

    def __init__(self, path: str, table_name: str, dimensions: int):
        try:
            import lancedb
            import pyarrow as pa
        except ImportError as e:
            raise ImportError("lancedb is required: pip install lancedb pyarrow") from e

        self._db = lancedb.connect(path)
        self._dimensions = dimensions
        self._table_name = table_name

        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dimensions)),
            pa.field("metadata_json", pa.string()),
        ])

        if table_name in self._db.table_names():
            self._table = self._db.open_table(table_name)
        else:
            self._table = self._db.create_table(table_name, schema=schema)

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        # LanceDB has no universal upsert across versions; emulate it by
        # deleting any existing row with this id, then inserting fresh.
        safe_id = id.replace("'", "''")
        try:
            self._table.delete(f"id = '{safe_id}'")
        except Exception:
            pass
        self._table.add([{
            "id": id,
            "vector": [float(v) for v in vector],
            "metadata_json": json.dumps(metadata),
        }])

    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        if self._table.count_rows() == 0:
            return []
        top_k = min(top_k, self._table.count_rows())
        results = (
            self._table.search(vector)
            .metric("cosine")
            .limit(top_k)
            .to_list()
        )
        matches = []
        for row in results:
            distance = row.get("_distance", 0.0)  # cosine distance, 0 = identical
            similarity = 1.0 - distance
            metadata = json.loads(row.get("metadata_json") or "{}")
            matches.append(VectorMatch(id=row["id"], score=similarity, metadata=metadata))
        return matches

    def delete(self, id: str) -> None:
        safe_id = id.replace("'", "''")
        self._table.delete(f"id = '{safe_id}'")
