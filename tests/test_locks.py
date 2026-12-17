import gc

from redis.asyncio import BlockingConnectionPool

from app.orchestration.state import Locks, redis_client


async def test_locks_are_dropped_when_nobody_is_using_them() -> None:
    locks = Locks()
    for conversation in range(100):
        async with locks.hold(f"c{conversation}"):
            pass
    gc.collect()
    assert len(locks) == 0


def test_a_busy_redis_pool_makes_callers_wait_instead_of_failing() -> None:
    pool = redis_client("redis://127.0.0.1:6379/15").connection_pool
    assert isinstance(pool, BlockingConnectionPool)
