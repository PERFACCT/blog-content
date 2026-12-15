"""Part 3: the same agent with durable state, across two real processes.

Friday: the rep starts the quote, picks a shipper and asks to remember it,
then closes the tab while the quote waits for approval. The process exits.

Monday: a fresh process opens the same SQLite file, finds the paused
quote, and the rep approves it. Then the rep sends the original request
again for a new quote, and "usual shipper" now resolves from the store.

Along the way: server-built thread IDs, the v3 event stream, durability
mode, an idempotent audit log, and a retention job.
"""

import sqlite3
import subprocess
import sys
import warnings
from pathlib import Path

from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from catalog import REQUEST
from fake_model import call, script
from quote_agent import Session, build_agent

# v3 streaming is experimental in langgraph 1.2 and warns on every call.
warnings.filterwarnings("ignore", message="The v3 streaming protocol")

DB = Path(__file__).parent / ".data" / "quotes.db"
REP_ANSWERS = {
    "customer": {"id": "C-103"},
    "product": {"id": "ESP-1000"},
    "shipper": {"id": "S-2", "remember": True},
    "approval": {"decisions": [{"type": "approve"}]},
}


def thread(user_id: str, session_id: str) -> dict:
    """Build the thread ID on the server from the authenticated user."""
    return {"configurable": {"thread_id": f"quotes:{user_id}:{session_id}"}}


def open_db(path: Path | str = DB) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS audit ("
        " tool_call_id TEXT PRIMARY KEY, thread_id TEXT, draft_id TEXT,"
        " customer_id TEXT, sku TEXT, qty INTEGER, shipper_id TEXT)"
    )
    return conn


def make_send_quote(conn: sqlite3.Connection):
    @tool
    def send_quote(runtime: ToolRuntime[Session]) -> str:
        """Send the quote that has been confirmed in this conversation."""
        s = runtime.state
        fields = ("customer_id", "sku", "qty", "shipper_id")
        missing = [f for f in fields if f not in s]
        if missing:
            raise ValueError(f"cannot send yet, missing: {', '.join(missing)}")
        # Keyed on the tool call ID: a replayed node cannot write twice.
        conn.execute(
            "INSERT OR IGNORE INTO audit VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                runtime.tool_call_id,
                runtime.execution_info.thread_id,
                runtime.context.draft_id,
                *(s[f] for f in fields),
            ),
        )
        conn.commit()
        return f"Quote sent on {runtime.context.draft_id}."

    return send_quote


def agent_for(conn: sqlite3.Connection, turns, path: Path | str = DB):
    # One connection per component: SQLite connections are not safe to share
    # between the checkpointer, the store and the audit log across threads.
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    # SqliteStore manages its own transactions, so it needs autocommit mode.
    store = SqliteStore(
        sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    )
    saver.setup()
    store.setup()
    agent = build_agent(
        script(*turns), saver, store=store, send_tool=make_send_quote(conn)
    )
    return agent, saver, store


def run(agent, first_input, cfg, ctx, stop_at_approval=False):
    """Drive one conversation with the v3 event stream."""
    stream_input = first_input
    while True:
        stream = agent.stream_events(
            stream_input, cfg, context=ctx, version="v3", durability="sync"
        )
        final = stream.output
        if not stream.interrupted:
            return final
        payload = stream.interrupts[0].value
        kind = payload.get("kind", "approval")
        print(f"    pause: {kind}")
        if kind == "approval" and stop_at_approval:
            return None
        stream_input = Command(resume=REP_ANSWERS[kind])


def friday() -> None:
    conn = open_db()
    agent, _, _ = agent_for(
        conn,
        [
            call("resolve_customer", call_id="fri-1", name="Brandt"),
            call("resolve_product", call_id="fri-2", query="house espresso"),
            call("set_quantity", call_id="fri-3", bags=4),
            call("send_quote", call_id="fri-4"),
        ],
    )
    ask = {"messages": [{"role": "user", "content": REQUEST}]}
    run(agent, ask, thread("rep-7", "fri"), Session("rep-7", "draft-fri"), True)
    print("    rep closes the tab; process exits")


def monday() -> None:
    conn = open_db()
    agent, saver, store = agent_for(
        conn,
        [
            "The Friday quote is sent.",
            call("resolve_customer", call_id="mon-1", name="Brandt"),
            call("resolve_product", call_id="mon-2", query="house espresso"),
            call("set_quantity", call_id="mon-3", bags=4),
            call("send_quote", call_id="mon-4"),
            "The Monday quote is sent.",
        ],
    )
    fri = thread("rep-7", "fri")
    waiting = agent.get_state(fri)
    print(f"    found Friday thread, waiting on: {waiting.next}")
    approve = Command(resume=REP_ANSWERS["approval"])
    done = run(agent, approve, fri, Session("rep-7", "draft-fri"))
    print(f"    {done['messages'][-1].text}")

    print("  new quote, same sentence")
    ask = {"messages": [{"role": "user", "content": REQUEST}]}
    mon = run(agent, ask, thread("rep-7", "mon"), Session("rep-7", "draft-mon"))
    shipper_msg = next(m.text for m in mon["messages"] if "Shipper" in m.text)
    print(f"    {shipper_msg}")

    rows = conn.execute("SELECT thread_id, draft_id FROM audit").fetchall()
    print("  audit log:", rows)
    pref = store.get(("prefs", "rep-7"), "shipper")
    print("  stored preference:", pref.value)

    def checkpoints(t):
        return len(list(saver.list(thread("rep-7", t))))

    before = checkpoints("fri")
    saver.delete_thread("quotes:rep-7:fri")  # retention: finished threads
    print(f"  retention: Friday thread {before} checkpoints -> {checkpoints('fri')}")

    assert len(rows) == 2 and {r[1] for r in rows} == {"draft-fri", "draft-mon"}
    assert "saved preference" in shipper_msg
    assert checkpoints("fri") == 0


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase == "friday":
        friday()
    elif phase == "monday":
        monday()
    else:
        DB.parent.mkdir(exist_ok=True)
        DB.unlink(missing_ok=True)
        for day in ("friday", "monday"):
            print(f"--- {day} (separate process)", flush=True)
            subprocess.run([sys.executable, __file__, day], check=True)
