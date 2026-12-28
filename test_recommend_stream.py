"""
test_recommend_stream.py
========================
The home page "Get Recommendation" button drives /recommend_stream (SSE).
Live on Dec 28, 2026 the first graph node took 77s to complete, so the
browser saw an idle EventSource for over a minute; when such a connection
is dropped the page used to silently re-enable the button with the old
recommendation still showing — "the button does nothing".

This proves the stream now: emits a first event immediately, sends
keep-alive heartbeats while a node is still running, relays node steps,
finishes with done, surfaces agent errors as error events, and the page JS
shows a visible message on connection loss instead of failing silently.

Only the outside world is faked (same harness as
test_portfolio_page_reconcile.py).

Run:  python test_recommend_stream.py
"""

from __future__ import annotations

import time

import test_portfolio_page_reconcile as harness      # stubs GCP, imports the real web_ui

web_ui = harness.web_ui


def ok(msg): print(f"✓ {msg}")


class SlowAgent:
    """stream_query that sits silent (node still running) before yielding."""
    def __init__(self, delay=0.35, error=None):
        self.delay, self.error = delay, error

    def stream_query(self, thread_id, state):
        time.sleep(self.delay)
        if self.error:
            raise RuntimeError(self.error)
        yield {"data_ingestion": {}}
        yield {"execute": {}}

    def get_final_state(self, thread_id):
        return {"final_weights": {"AAA": 1.0}, "status": "ok"}


if __name__ == "__main__":
    c = web_ui.app.test_client()
    web_ui.RECOMMEND_STREAM_HEARTBEAT_S = 0.05
    web_ui._build_recommend_state = lambda selected, top_n, context=None: ("t1", {})
    web_ui.enrich = lambda result, selected, capital: web_ui._LAST_CONTEXT.update(
        {"rows": [], "selected_sectors": selected, "capital": capital})

    print("SCENARIO A: immediate first event + heartbeats while a node runs, then steps + done")
    web_ui._remote_agent = SlowAgent()
    started = time.monotonic()
    body = c.get("/recommend_stream?sectors=tech_ai&capital=10000&top_n=12").get_data(as_text=True)
    assert body.index("Starting the recommendation pipeline") < body.index(": keep-alive"), body
    assert body.count(": keep-alive") >= 2, body
    assert "Fetching live prices" in body and "Finalizing the recommendation" in body, body
    assert '"done": true' in body, body
    assert time.monotonic() - started >= 0.35
    ok("stream starts instantly, heartbeats through the silent node, steps + done relayed")

    print("SCENARIO B: an agent failure arrives as a visible error event, not a dropped stream")
    web_ui._remote_agent = SlowAgent(delay=0.1, error="agent exploded")
    body = c.get("/recommend_stream?sectors=tech_ai").get_data(as_text=True)
    assert '"error": "agent exploded"' in body, body
    ok("error event carries the failure to the page")

    print("SCENARIO C: the page JS reports a lost connection instead of silently resetting")
    web_ui._LAST_CONTEXT.clear()
    html = c.get("/").get_data(as_text=True)
    assert "Connection lost while the recommendation was running" in html
    ok("onerror shows a visible retry message")

    print("\nAll recommend-stream scenarios passed.")
