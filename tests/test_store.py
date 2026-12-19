"""Unit tests for InMemoryCollectionStore isolation, limits, TTL, and concurrency."""
from concurrent.futures import ThreadPoolExecutor
import unittest
import uuid

from backend.config import Settings
from backend.store.memory import (
    CollectionLimitError,
    CollectionNotFoundError,
    InMemoryCollectionStore,
)


class _ManualClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class InMemoryCollectionStoreTests(unittest.TestCase):
    def _settings(self, **overrides) -> Settings:
        return Settings(_env_file=None, **overrides)

    def test_create_get_and_delete_collection(self):
        store = InMemoryCollectionStore(self._settings())
        state, token = store.create_collection()

        parsed = uuid.UUID(state.collection_id)
        self.assertEqual(parsed.version, 4)
        self.assertTrue(token)
        self.assertNotEqual(state.token_hash, token)

        fetched = store.get_collection(state.collection_id, token)
        self.assertIs(fetched, state)

        store.delete_collection(state.collection_id, token)
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(state.collection_id, token)

    def test_collection_isolation_and_invalid_credentials(self):
        store = InMemoryCollectionStore(self._settings())
        c1, t1 = store.create_collection()
        c2, t2 = store.create_collection()
        self.assertNotEqual(c1.collection_id, c2.collection_id)

        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(c1.collection_id, t2)
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(c2.collection_id, t1)
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(c1.collection_id, "")
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection("", t1)
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection("00000000-0000-4000-8000-000000000000", t1)
        with self.assertRaises(CollectionNotFoundError):
            store.delete_collection(c1.collection_id, "wrong-token")

        self.assertIs(store.get_collection(c1.collection_id, t1), c1)

    def test_ttl_expiry_sliding_window_and_cleanup(self):
        clock = _ManualClock(start=100.0)
        store = InMemoryCollectionStore(self._settings(COLLECTION_TTL_SECONDS=60), clock=clock)
        c1, t1 = store.create_collection()
        c2, t2 = store.create_collection()

        clock.advance(40.0)
        # Access c1 to refresh its sliding TTL, leave c2 untouched.
        self.assertIs(store.get_collection(c1.collection_id, t1), c1)

        clock.advance(25.0)  # total elapsed for c2 = 65s (>=60), for c1 = 25s (<60)
        removed = store.cleanup_expired()
        self.assertEqual(removed, 1)
        self.assertEqual(store.active_collection_count(), 1)
        self.assertIs(store.get_collection(c1.collection_id, t1), c1)

        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(c2.collection_id, t2)

        clock.advance(60.0)
        with self.assertRaises(CollectionNotFoundError):
            store.get_collection(c1.collection_id, t1)

    def test_max_collections_limit_and_reclaim_after_expiry(self):
        clock = _ManualClock(start=0.0)
        store = InMemoryCollectionStore(
            self._settings(MAX_COLLECTIONS=2, COLLECTION_TTL_SECONDS=30),
            clock=clock,
        )
        store.create_collection()
        store.create_collection()
        with self.assertRaises(CollectionLimitError):
            store.create_collection()

        clock.advance(31.0)
        c3, _t3 = store.create_collection()
        self.assertEqual(store.active_collection_count(), 1)
        self.assertTrue(c3.collection_id)

    def test_thread_safe_concurrent_lifecycle(self):
        store = InMemoryCollectionStore(self._settings(MAX_COLLECTIONS=50))

        def worker(idx: int) -> str:
            state, token = store.create_collection()
            fetched = store.get_collection(state.collection_id, token)
            self.assertEqual(fetched.collection_id, state.collection_id)
            if idx % 2 == 0:
                store.delete_collection(state.collection_id, token)
                return "deleted"
            return state.collection_id

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(worker, range(24)))

        self.assertEqual(outcomes.count("deleted"), 12)
        self.assertEqual(store.active_collection_count(), 12)


if __name__ == "__main__":
    unittest.main()
