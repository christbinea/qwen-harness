"""Background scheduler and runner for recurring workspace automations."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.memory import MemoryStore

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AutomationScheduler:
    """Periodically triggers due automations and executes them via AgentOrchestrator."""

    def __init__(self, memory_store: MemoryStore, orchestrator: Any) -> None:
        self.memory_store = memory_store
        self.orchestrator = orchestrator
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running_ids: set[str] = set()

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="qwen-harness-automations")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self._tick_due()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Automation scheduler tick error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                pass

    async def _tick_due(self) -> None:
        now = _utc_now()
        for auto in self.memory_store.list_automations():
            if not auto.get("enabled"):
                continue
            aid = auto["id"]
            if aid in self._running_ids:
                continue
            next_raw = auto.get("next_run_at")
            due = False
            if not next_raw:
                due = True
            else:
                try:
                    due = datetime.fromisoformat(next_raw) <= now
                except ValueError:
                    due = True
            if due:
                asyncio.create_task(self.run_automation_now(aid))

    async def run_automation_now(self, automation_id: str) -> dict[str, Any]:
        auto = self.memory_store.get_automation(automation_id)
        if auto is None:
            raise KeyError(f"Automation '{automation_id}' not found")
        if automation_id in self._running_ids:
            return {"ok": False, "error": "Automation is already running"}

        self._running_ids.add(automation_id)
        started_at = _utc_now().isoformat()
        session = self.memory_store.create_session(
            title=f"Auto: {auto['name']}"[:60],
            workspace_path=str(self.orchestrator.workspace_manager.root),
        )
        sid = session["id"]
        status = "done"
        summary_parts: list[str] = []
        error_msg = ""

        try:
            async for ev_type, ev_data in self.orchestrator.stream_turn(
                sid,
                auto["prompt"],
                harness_mode=auto.get("harness_mode") or "agent",
                use_tools=True,
                use_memory=True,
            ):
                if ev_type == "token":
                    delta = str(ev_data.get("delta") or "")
                    if delta:
                        summary_parts.append(delta)
                elif ev_type == "error":
                    status = "error"
                    error_msg = str(ev_data.get("message") or "Automation error")
                elif ev_type == "done":
                    if ev_data.get("content") and not summary_parts:
                        summary_parts.append(str(ev_data["content"]))
        except Exception as exc:
            status = "error"
            error_msg = str(exc)
        finally:
            self._running_ids.discard(automation_id)

        finished_dt = _utc_now()
        finished_at = finished_dt.isoformat()
        next_run_at = (
            finished_dt + timedelta(minutes=max(1, int(auto.get("interval_minutes") or 60)))
        ).isoformat()
        summary = (error_msg or "".join(summary_parts)).strip()[:400] or "Completed"

        run_rec = self.memory_store.record_automation_run(
            automation_id=automation_id,
            session_id=sid,
            status=status,
            summary=summary,
            started_at=started_at,
            finished_at=finished_at,
        )
        self.memory_store.update_automation(
            automation_id,
            last_run_at=finished_at,
            next_run_at=next_run_at,
            last_status=status,
            last_session_id=sid,
        )
        return {"ok": status == "done", "run": run_rec, "session_id": sid}
