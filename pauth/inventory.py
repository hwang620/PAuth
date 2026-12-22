"""Event-driven inventory with one reader and independently waking tags."""

from heapq import heapify, heappop, heappush

import numpy as np

from .physical import CENTER, EXCHANGE_US, REFERENCE, WIDTH, Profile, exchange
from .protocol import DEMO_KEY, WINDOW_US, Reader, Tag, provision


def inventory(population, rng, calibration=REFERENCE):
    """Run one inventory round. Busy reader windows expire and retry after backoff."""
    if not 1 <= population <= 8:
        raise ValueError("choose 1 to 8 tags")
    readers = [Reader(DEMO_KEY + bytes([i])) for i in range(population)]
    tags = [Tag(provision(reader.key)) for reader in readers]
    pending = [(int(rng.integers(0, 40000)), i) for i in range(population)]
    heapify(pending)
    events = []
    busy_until = 0
    centers = CENTER + np.linspace(-1, 1, population) * 8e6 if population > 1 else [CENTER]
    try:
        while pending and len(events) < 64 * population:
            wake, i = heappop(pending)
            tag, reader = tags[i], readers[i]
            tag.wake()
            start = max(wake, busy_until)
            if start + EXCHANGE_US > wake + WINDOW_US:
                d, _ = tag.finish((0, 0, 0), WINDOW_US + 1, centers[i])
                finish = wake + WINDOW_US
                status = "busy"
            else:
                states = [
                    Profile(
                        centers[i] + rng.normal(0, 2500), WIDTH * (1 + rng.uniform(-0.01, 0.01))
                    )
                    for _ in range(3)
                ]
                slots, elapsed = exchange(
                    reader.ratio(), states, rng, noise=0.002, calibration=calibration
                )
                busy_until = finish = start + elapsed
                d, ack = tag.finish([s["count"] for s in slots], finish - wake, states[-1].center)
                reader.receive(ack, states[-1].center)
                status = d.reason.value
            events.append(
                dict(
                    population=population,
                    tag=i,
                    wake_us=wake,
                    finish_us=finish,
                    status=status,
                    tag_next=tag.index,
                    confirmed=reader.confirmed,
                )
            )
            if not d.ok:
                heappush(pending, (finish + int(rng.integers(20000, 90000)), i))
        if pending:
            raise RuntimeError("inventory exceeded the wake budget")
    finally:
        for tag in tags:
            tag.close()
    return events
