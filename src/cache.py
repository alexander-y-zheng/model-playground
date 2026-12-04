import hashlib
import json

import fakeredis

from src.database import get_dataset_version

CACHE_TTL_SECONDS = 3600 


_client = fakeredis.FakeRedis(decode_responses=True)

def make_cache_key(model_type, features, params, test_size, random_state):
    """Build a key from every input that changes the training result"""

    payload = {
        "features": sorted(features),
        "params": params,
        "test_size": test_size,
        "random_state": random_state,
        "dataset_version": get_dataset_version(),
    }

    text = json.dumps(payload, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()

    return f"train:{model_type}:{digest}"

def get_cached(key):
    """Return the cached response dict, or None if it is not cached"""
    raw = _client.get(key)
    return json.loads(raw) if raw else None

def set_cached(key, response):
    """Store a response dict for one hour"""
    _client.set(key, json.dumps(response), ex=CACHE_TTL_SECONDS)

def clear_cache():
    """Remove everything from the cache (used by test)"""
    _client.flushall()




