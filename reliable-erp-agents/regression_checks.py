"""Part 3: the failures from Parts 1 and 2, written down as checks.

These test the system around the model, not the model itself: they pin
the behaviour that must hold whatever a real model decides to do. They run
offline in about a second, so they can run on every commit.
"""

from itertools import count

from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from catalog import REQUEST
from fake_model import ScriptedModel, call, script
from quote_agent import TOOLS, Session, build_agent, model_calls, saved_quotes
from story_3_monday import make_send_quote, open_db

ASK = {"messages": [{"role": "user", "content": REQUEST}]}
ctx = Session(user_id="rep-7", draft_id="draft-x")
checks: list[str] = []


def check(name):
    def register(fn):
        saved_quotes.clear()
        fn()
        checks.append(name)
        print(f"  pass  {name}")
        return fn

    return register


def fresh(*turns):
    return build_agent(script(*turns), InMemorySaver())


def cfg(t):
    return {"configurable": {"thread_id": t}}


@check("no system ID appears in any model-visible tool schema")
def _():
    for t in TOOLS:
        props = t.tool_call_schema.model_json_schema().get("properties", {})
        assert not {"draft_id", "user_id", "customer_id"} & set(props), t.name


@check("an ambiguous customer always pauses for the human")
def _():
    agent = fresh(call("resolve_customer", name="Brandt"))
    out = agent.invoke(ASK, cfg("a"), context=ctx)
    assert out["__interrupt__"][0].value["kind"] == "customer"


@check("a rejected quote is never saved")
def _():
    agent = fresh(
        call("resolve_customer", call_id="1", name="Nordlicht"),
        call("resolve_product", call_id="2", query="filter"),
        call("set_quantity", call_id="3", bags=2),
        call("send_quote", call_id="4"),
        "Not sent.",
    )
    c = cfg("b")
    agent.invoke(ASK, c, context=ctx)
    agent.invoke(Command(resume={"id": "S-1"}), c, context=ctx)
    reject = {"decisions": [{"type": "reject", "message": "wrong price"}]}
    agent.invoke(Command(resume=reject), c, context=ctx)
    assert saved_quotes == {}


@check("sending early is refused with a reason the model can act on")
def _():
    agent = fresh(call("send_quote"), "I need the customer first.")
    c = cfg("c")
    agent.invoke(ASK, c, context=ctx)
    out = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), c, context=ctx
    )
    refusal = out["messages"][-2].content
    assert "still missing: customer_id, sku, qty, shipper_id" in refusal
    assert saved_quotes == {}


@check("trajectory: tools run in the expected order")
def _():
    agent = fresh(
        call("resolve_customer", call_id="1", name="Nordlicht"),
        call("resolve_product", call_id="2", query="filter"),
        call("set_quantity", call_id="3", bags=2),
        call("send_quote", call_id="4"),
        "Sent.",
    )
    c = cfg("d")
    agent.invoke(ASK, c, context=ctx)
    agent.invoke(Command(resume={"id": "S-1"}), c, context=ctx)
    out = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), c, context=ctx
    )
    names = [m.name for m in out["messages"] if m.type == "tool"]
    assert names == [
        "resolve_customer",
        "resolve_product",
        "set_quantity",
        "choose_shipper",
        "send_quote",
    ], names


APPROVE = {"decisions": [{"type": "approve"}]}


@check("an unknown customer or product is reported, not guessed")
def _():
    agent = fresh(
        call("resolve_customer", call_id="1", name="Zeppelin"),
        call("resolve_product", call_id="2", query="matcha"),
        "Neither was found.",
    )
    out = agent.invoke(ASK, cfg("e"), context=ctx)
    assert "__interrupt__" not in out
    tool_msgs = [m.content for m in out["messages"] if m.type == "tool"]
    assert tool_msgs == [
        "No customer matches 'Zeppelin'. Ask the user to rephrase.",
        "No product matches 'matcha'. Ask the user to rephrase.",
    ], tool_msgs
    assert "customer_id" not in out and "sku" not in out


@check("a business-rule error becomes feedback and the model recovers")
def _():
    agent = fresh(
        call("set_quantity", call_id="1", bags=0),
        call("set_quantity", call_id="2", bags=4),
        "Four bags.",
    )
    out = agent.invoke(ASK, cfg("f"), context=ctx)
    feedback = next(m.content for m in out["messages"] if m.type == "tool")
    assert feedback == (
        "Tool call rejected: bags must be a positive whole number, got 0."
    ), feedback
    assert out["qty"] == 4


@check("an unexpected error still fails loudly")
def _():
    @tool
    def send_quote() -> str:
        """Send the quote."""
        raise ConnectionError("mail relay unreachable")

    agent = build_agent(
        script(call("send_quote"), "unreachable"),
        InMemorySaver(),
        send_tool=send_quote,
    )
    c = cfg("g")
    agent.invoke(ASK, c, context=ctx)
    try:
        agent.invoke(Command(resume=APPROVE), c, context=ctx)
    except ConnectionError:
        return
    raise AssertionError("ConnectionError was swallowed")


@check("the call limit stops a looping model inside the rebuilt agent")
def _():
    model_calls.clear()
    loop = (call("resolve_customer", call_id=f"c{i}", name="Zeppelin") for i in count())
    agent = build_agent(ScriptedModel(messages=loop), InMemorySaver())
    out = agent.invoke(ASK, cfg("h"), context=ctx)
    assert out["messages"][-1].content.startswith("Model call limits exceeded")
    assert len(model_calls) == 12


@check("the audited send refuses to run early and writes nothing")
def _():
    conn = open_db(":memory:")
    agent = build_agent(
        script(call("send_quote"), "Need the details first."),
        InMemorySaver(),
        send_tool=make_send_quote(conn),
    )
    c = cfg("i")
    agent.invoke(ASK, c, context=ctx)
    out = agent.invoke(Command(resume=APPROVE), c, context=ctx)
    assert "cannot send yet, missing" in out["messages"][-2].content
    assert conn.execute("SELECT COUNT(*) FROM audit").fetchone() == (0,)


@check("a replayed send with the same tool call ID writes one audit row")
def _():
    conn = open_db(":memory:")
    for run in ("j1", "j2"):  # the second run replays tool call "send-1"
        agent = build_agent(
            script(
                call("resolve_customer", call_id="1", name="Nordlicht"),
                call("resolve_product", call_id="2", query="filter"),
                call("set_quantity", call_id="3", bags=2),
                call("send_quote", call_id="send-1"),
                "Sent.",
            ),
            InMemorySaver(),
            send_tool=make_send_quote(conn),
        )
        c = cfg(run)
        agent.invoke(ASK, c, context=ctx)
        agent.invoke(Command(resume={"id": "S-1"}), c, context=ctx)
        agent.invoke(Command(resume=APPROVE), c, context=ctx)
    assert conn.execute("SELECT COUNT(*) FROM audit").fetchone() == (1,)


print(f"{len(checks)} checks passed")
