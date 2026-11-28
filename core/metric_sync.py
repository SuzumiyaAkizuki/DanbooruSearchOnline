"""Schedule one in-flight synchronization per metric store."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


SyncOperation = Callable[[], Coroutine[Any, Any, None]]


class MetricSync:
    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None

    def schedule(self, sync_pending: SyncOperation) -> asyncio.Task[None]:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(sync_pending())
        return self._task

    async def run(self, sync_pending: SyncOperation, *, wait: bool = False) -> None:
        while self._task is not None and not self._task.done():
            if not wait:
                return
            await asyncio.shield(self._task)
        await asyncio.shield(self.schedule(sync_pending))
