# temp test to check that the training cache is cleared before and after each test
from src.cache import get_cached, set_cached, clear_cache


def test_set_cache():
    # add something into the cache
    key = "test_key"
    value = {"result": "test"}
    set_cached(key, value)
    assert get_cached(key) == value

def test_cache_is_cleared():
    # the cache should be cleared before this test runs, so get_cached should return None
    key = "test_key"
    assert get_cached(key) is None
