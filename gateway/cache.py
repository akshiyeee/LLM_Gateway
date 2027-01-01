"""In-memory response cache: entries expire after a TTL, least recently used go first."""
import hashlib
import json
import time
from collections import OrderedDict


class ResponseCache:
    def __init__(self, ttl: float, max_entries: int, clock=time.monotonic):
        self.ttl, self.max_entries, self.clock = ttl, max_entries, clock
        self._items: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    @staticmethod
    def key(body: dict) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        item = self._items.get(key)
        if item is None:
            return None
        expires, value = item
        if self.clock() >= expires:
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return value

    def set(self, key: str, value: dict) -> None:
        if self.ttl <= 0 or self.max_entries <= 0:
            return
        self._items[key] = (self.clock() + self.ttl, value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
