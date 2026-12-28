"""Session-scoped MCP bridge for the local Streamlit workspace.

All MCP transport calls, including connection entry and exit, run in one
async task in a single background thread. Only one request may be in
flight. An idle session closes itself rather than retaining a subprocess
indefinitely after the user leaves the browser.
"""
import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
import logging
import queue
import sys
import threading
import time
from typing import Optional

from mcp import Client, StdioServerParameters
from ask_olist_agent_mcp_advanced import (
    SERVER_PATH,
    MAX_QUESTION_LENGTH,
    MAX_HISTORY_TURNS,
    discover_tools,
    collect_evidence,
    generate_answer,
)

IDLE_SECONDS = 300
LOGGER = logging.getLogger(__name__)
RISK_CLASSES = (
    "HIGH_RISK",
    "MODERATE_RISK",
    "LOW_RISK",
    "INSUFFICIENT_DATA",
)


def count_value(data, key):
    """Reject missing, negative, or non-integer counts."""
    if not isinstance(data, dict):
        raise ValueError("Invalid MCP response.")
    value = data.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid count for {key}.")
    return value


async def call_summary(client, name):
    """Call only an intended no-argument MCP summary tool."""
    if name not in {"get_order_summary", "get_seller_summary"}:
        raise ValueError("Unapproved dashboard tool.")
    result = await client.call_tool(name, {})
    if result.is_error or not isinstance(result.structured_content, dict):
        raise RuntimeError(f"MCP summary failed: {name}")
    return result.structured_content


def validate_dashboard(orders, sellers):
    total_orders = count_value(orders, "total_orders")
    delivered_orders = count_value(orders, "delivered_orders")
    total_sellers = count_value(sellers, "total_sellers")
    assessable_sellers = count_value(sellers, "assessable_sellers")
    risk_counts = sellers.get("risk_counts")
    if not isinstance(risk_counts, dict) or set(risk_counts) != set(RISK_CLASSES):
        raise ValueError("Unexpected seller risk classes.")
    risk_counts = {key: count_value(risk_counts, key) for key in RISK_CLASSES}
    if delivered_orders > total_orders:
        raise ValueError("Delivered order count exceeds total orders.")
    if sum(risk_counts.values()) != total_sellers:
        raise ValueError("Seller risk counts do not match seller total.")
    if total_sellers - risk_counts["INSUFFICIENT_DATA"] != assessable_sellers:
        raise ValueError("Seller eligibility counts do not reconcile.")
    return {
        "total_orders": total_orders,
        "delivered_orders": delivered_orders,
        "total_sellers": total_sellers,
        "assessable_sellers": assessable_sellers,
        "risk_counts": risk_counts,
    }


async def load_dashboard(client, schemas):
    required = {"get_order_summary", "get_seller_summary"}
    if not required.issubset(schemas):
        raise RuntimeError("Required MCP summary tools not discovered.")
    orders = await call_summary(client, "get_order_summary")
    sellers = await call_summary(client, "get_seller_summary")
    return validate_dashboard(orders, sellers)


async def run_agent_question(client, tools, schemas, question, history):
    collection_started = time.perf_counter()
    evidence, failures, required = await collect_evidence(
        client, question, history, tools, schemas
    )
    collection_seconds = time.perf_counter() - collection_started
    answer_started = time.perf_counter()
    answer = await generate_answer(
        question, history, evidence, failures, required
    )
    answer_seconds = time.perf_counter() - answer_started
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Agent returned an empty answer.")
    return {
        "question": question,
        "answer": answer,
        "evidence": evidence,
        "failures": failures,
        "required_tools": sorted(required),
        "collection_seconds": collection_seconds,
        "answer_seconds": answer_seconds,
    }


class SessionUnavailable(RuntimeError):
    """The session stopped accepting work before this request was dispatched."""


@dataclass
class _Job:
    operation: str
    question: str
    history: list
    started: float
    future: Future


class MCPWorkspaceSession:
    """One local MCP connection, owned by a single browser session.

    A new session starts lazily. It closes after five minutes of inactivity
    (not during an active request), on explicit disconnect, or on an
    unhandled request/transport failure. No automatic replay of sent jobs.
    """

    def __init__(self, idle_seconds=IDLE_SECONDS):
        if not isinstance(idle_seconds, (int, float)) or not 0 < idle_seconds <= 3600:
            raise ValueError("Invalid MCP idle timeout.")
        self._idle_seconds = idle_seconds
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._accepting = True
        self._pending: Optional[_Job] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def accepting(self):
        with self._lock:
            return self._accepting

    def request(self, operation, *, question="", history=None):
        """Submit one approved workspace operation and wait for its result."""
        if operation not in {"dashboard", "question"}:
            raise ValueError("Unapproved workspace operation.")
        if operation == "question":
            if not isinstance(question, str) or not question.strip():
                raise ValueError("A question is required.")
            question = question.strip()
            if len(question) > MAX_QUESTION_LENGTH:
                raise ValueError("Question exceeds the agent's character limit.")
            history = [
                {"question": turn["question"], "answer": turn["answer"]}
                for turn in (history or [])[-MAX_HISTORY_TURNS:]
            ]
        else:
            question, history = "", []

        job = _Job(
            operation, question, history, time.perf_counter(), Future()
        )
        with self._lock:
            if not self._accepting:
                raise SessionUnavailable("MCP session is closed or closing.")
            if self._pending is not None:
                raise RuntimeError("An MCP workspace request is already in progress.")
            self._pending = job
            self._queue.put_nowait(job)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._thread_main,
                    name="olist-workspace-mcp",
                    daemon=True,
                )
                try:
                    self._thread.start()
                except Exception:
                    self._accepting = False
                    self._pending = None
                    raise
        # The existing backend handles its own model/network call timeouts.
        # Do not silently cancel/retry a dispatched evidence request.
        return job.future.result()

    def close(self):
        """Stop accepting work; close the transport after any active job."""
        with self._lock:
            if not self._accepting:
                return
            self._accepting = False
            if self._thread is not None:
                self._queue.put_nowait(None)

    def wait_closed(self, timeout=5):
        """Used for deterministic lifecycle tests, not by the UI."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return not self.accepting
        thread.join(timeout)
        return not thread.is_alive()

    def _complete(self, job, *, result=None, error=None):
        with self._lock:
            if self._pending is job:
                self._pending = None
            if error is not None:
                self._accepting = False
            if not job.future.done():
                if error is None:
                    job.future.set_result(result)
                else:
                    # Never expose a dispatched failure as SessionUnavailable
                    # (that exception permits a pre-dispatch replacement).
                    job.future.set_exception(RuntimeError(
                        "MCP workspace request failed. Check terminal diagnostics."
                    ))

    async def _next_job(self):
        try:
            return await asyncio.to_thread(
                self._queue.get, True, self._idle_seconds
            )
        except queue.Empty:
            # Close atomically with respect to submit: a request enqueued
            # just before the timeout is still processed.
            with self._lock:
                try:
                    return self._queue.get_nowait()
                except queue.Empty:
                    self._accepting = False
                    return None

    async def _serve(self):
        parameters = StdioServerParameters(
            command=sys.executable, args=[str(SERVER_PATH)]
        )
        async with Client(parameters) as client:
            tools, schemas = await discover_tools(client)
            request_number = 0
            while True:
                job = await self._next_job()
                if job is None:
                    return
                try:
                    request_number += 1
                    if job.operation == "dashboard":
                        result = await load_dashboard(client, schemas)
                    else:
                        result = await run_agent_question(
                            client, tools, schemas, job.question, job.history
                        )
                    result["elapsed_seconds"] = time.perf_counter() - job.started
                    result["mcp_request_number"] = request_number
                    result["mcp_connection_reused"] = request_number > 1
                except Exception:
                    LOGGER.exception("MCP workspace request failed.")
                    self._complete(job, error=True)
                    return
                self._complete(job, result=result)

    def _thread_main(self):
        try:
            asyncio.run(self._serve())
        except BaseException:
            LOGGER.exception("MCP workspace connection or discovery failed.")
        finally:
            # Resolve a queued/in-flight caller even if connection startup
            # or transport teardown raised before normal job completion.
            with self._lock:
                self._accepting = False
                pending = self._pending
                self._pending = None
                if pending is not None and not pending.future.done():
                    pending.future.set_exception(RuntimeError(
                        "MCP workspace connection failed. Check terminal diagnostics."
                    ))
