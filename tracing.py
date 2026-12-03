"""Local JSON traces, with optional Langfuse export via environment variables."""

import json
import os
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv


CURRENT_SPAN = ContextVar("current_retrieval_span", default=None)


class Tracer:
    def __init__(self, path):
        load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
        self.path = Path(path)
        self.client = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import get_client

            self.client = get_client()

    @contextmanager
    def span(self, name, inputs):
        parent = CURRENT_SPAN.get()
        event_id = uuid4().hex
        event = {
            "event_id": event_id,
            "trace_id": parent["trace_id"] if parent else event_id,
            "parent_id": parent["event_id"] if parent else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "input": inputs,
        }
        started = time.perf_counter()
        remote = (
            self.client.start_as_current_observation(
                as_type="generation" if "model" in inputs else "span", name=name, input=inputs,
                **({"model": inputs["model"]} if "model" in inputs else {})
            )
            if self.client else nullcontext(None)
        )
        with remote as observation:
            token = CURRENT_SPAN.set(event)
            if self.client and parent is None:
                event["langfuse_trace_id"] = self.client.get_current_trace_id()
            try:
                yield event
            except Exception as error:
                event["error"] = str(error)
                if observation:
                    observation.update(level="ERROR", status_message=str(error))
                raise
            finally:
                CURRENT_SPAN.reset(token)
                event["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
                if parent is not None:
                    parent.setdefault("stages", []).append({
                        "name": name, "latency_ms": event["latency_ms"],
                    })
                if observation:
                    observation.update(output=event.get("output"))
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def flush(self):
        if self.client:
            self.client.flush()
