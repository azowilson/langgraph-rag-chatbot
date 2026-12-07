"""In-process daily scheduler for local/single-instance use (SCHEDULER=internal).

On Cloud Run use SCHEDULER=external and Cloud Scheduler -> POST /internal/daily-summary,
because instances scale to zero and an in-process timer would miss runs.
"""

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)


def next_run(now: datetime, at: str, tz: str) -> datetime:
    hh, mm = (int(x) for x in at.split(":"))
    local_now = now.astimezone(ZoneInfo(tz))
    run = local_now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if run <= local_now:
        run += timedelta(days=1)
    return run


async def daily_loop(job: Callable[[], int], at: str, tz: str) -> None:
    while True:
        target = next_run(datetime.now(ZoneInfo(tz)), at, tz)
        delay = (target - datetime.now(ZoneInfo(tz))).total_seconds()
        log.info("daily summary scheduled for %s", target.isoformat())
        await asyncio.sleep(max(delay, 1))
        try:
            n = await asyncio.to_thread(job)
            log.info("daily summary sent: %d question(s)", n)
        except Exception:
            log.exception("daily summary failed")
