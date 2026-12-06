import os
import json
import threading
from typing import Any, Dict, Optional


class JsonlCache:
    """
    A small persistent key -> value cache stored as JSON lines (one record per line, append-only).
    Used for LLM results, so repeating the same request costs no API call or rate-limit budget.
    """
    def __init__(self, path: str, field: str = "value"):
        self.path = path
        self.field = field
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        self._data[record["key"]] = record[field]
                    except (ValueError, KeyError):
                        continue

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def put(self, key: str, value: Any):
        with self._lock:
            self._data[key] = value
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, self.field: value}) + "\n")
