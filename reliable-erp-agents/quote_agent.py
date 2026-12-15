"""The quoting agent after Part 2: same loop, fewer decisions for the model.

Changes from story_1_demo.py, each one taking a decision away from the
model:

- System values (user, draft) live in runtime context, not in tool args.
- Tools resolve names to one confirmed ID, asking the human when needed,
  and record what they settle in typed state.
- send_quote takes no arguments; it reads everything from state.
- Middleware forces the mechanical shipper step, turns tool errors into
  feedback, caps model calls, and holds send_quote for human approval.
"""

from dataclasses import dataclass
from typing import NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelResponse,
    ToolErrorMiddleware,
    wrap_model_call,
)
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from catalog import CUSTOMERS, PRODUCTS, SHIPPERS, find

SYSTEM_PROMPT = (
    "You prepare quotes for a coffee wholesaler. Resolve the customer and "
    "product with the tools, set the quantity, then call send_quote. Tool "
    "results are the only source of facts; copy names exactly."
)


@dataclass
class Session:
    user_id: str
    draft_id: str


class QuoteState(AgentState):
    customer_id: NotRequired[str]
    sku: NotRequired[str]
    qty: NotRequired[int]
    shipper_id: NotRequired[str]


class Pick(BaseModel):
    id: str


class ShipperPick(BaseModel):
    id: str
    remember: bool = False


# Kept in plain dicts so the stories can inspect them.
saved_quotes: dict[str, dict] = {}
model_calls: list[str] = []


def settle(runtime: ToolRuntime[Session], field: str, value, text: str) -> Command:
    """Record a settled fact in state and tell the model in one step."""
    return Command(
        update={
            field: value,
            "messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)],
        }
    )


def choose(kind: str, hits: dict, label, schema=Pick):
    """Pause and let the human pick one of several matches."""
    options = [{"id": k, "label": label(v)} for k, v in hits.items()]
    return interrupt({"kind": kind, "options": options}, response_schema=schema)


@tool
def resolve_customer(name: str, runtime: ToolRuntime[Session]) -> Command | str:
    """Resolve a customer name to exactly one confirmed customer."""
    hits = find(CUSTOMERS, name)
    if not hits:
        return f"No customer matches {name!r}. Ask the user to rephrase."
    if len(hits) > 1:
        cid = choose("customer", hits, lambda c: f"{c['name']}, {c['town']}").id
    else:
        (cid,) = hits
    c = CUSTOMERS[cid]
    return settle(
        runtime, "customer_id", cid, f"Customer confirmed: {c['name']}, {c['town']}"
    )


@tool
def resolve_product(query: str, runtime: ToolRuntime[Session]) -> Command | str:
    """Resolve a product description to exactly one confirmed product."""
    hits = find(PRODUCTS, query)
    if not hits:
        return f"No product matches {query!r}. Ask the user to rephrase."
    if len(hits) > 1:
        sku = choose("product", hits, lambda p: p["name"]).id
    else:
        (sku,) = hits
    return settle(runtime, "sku", sku, f"Product confirmed: {PRODUCTS[sku]['name']}")


@tool
def set_quantity(bags: int, runtime: ToolRuntime[Session]) -> Command:
    """Set the number of bags for the quoted product."""
    if bags <= 0:
        raise ValueError(f"bags must be a positive whole number, got {bags}")
    return settle(runtime, "qty", bags, f"Quantity set: {bags} bags")


@tool
def choose_shipper(runtime: ToolRuntime[Session]) -> Command:
    """Settle the shipper, using the user's saved preference if there is one."""
    prefs = ("prefs", runtime.context.user_id)
    saved = runtime.store.get(prefs, "shipper") if runtime.store else None
    if saved:
        sid, how = saved.value["id"], "saved preference"
    else:
        pick = choose("shipper", SHIPPERS, str, schema=ShipperPick)
        sid, how = pick.id, "chosen by user"
        if pick.remember and runtime.store:
            runtime.store.put(prefs, "shipper", {"id": sid})
            how += ", saved for next time"
    return settle(runtime, "shipper_id", sid, f"Shipper: {SHIPPERS[sid]} ({how})")


@tool
def send_quote(runtime: ToolRuntime[Session]) -> str:
    """Send the quote that has been confirmed in this conversation."""
    s = runtime.state
    missing = [f for f in ("customer_id", "sku", "qty", "shipper_id") if f not in s]
    if missing:
        raise ValueError(f"cannot send yet, still missing: {', '.join(missing)}")
    quote = {f: s[f] for f in ("customer_id", "sku", "qty", "shipper_id")}
    saved_quotes[runtime.context.draft_id] = quote
    return f"Quote sent on {runtime.context.draft_id}."


TOOLS = [resolve_customer, resolve_product, set_quantity, choose_shipper, send_quote]


@wrap_model_call
def forced_steps(request, handler):
    """Skip the model when state already says what comes next."""
    s = request.state
    if "sku" in s and "qty" in s and "shipper_id" not in s:
        forced = AIMessage(
            content="",
            tool_calls=[{"name": "choose_shipper", "args": {}, "id": "forced-ship"}],
        )
        return ModelResponse(result=[forced])
    model_calls.append("model")
    return handler(request)


def explain_to_model(exc: Exception, request) -> str | None:
    """Turn business-rule errors into feedback; let anything else raise."""
    if isinstance(exc, ValueError):
        return f"Tool call rejected: {exc}."
    return None


def build_agent(model, checkpointer, store=None, send_tool=send_quote):
    return create_agent(
        model,
        tools=[*TOOLS[:-1], send_tool],
        system_prompt=SYSTEM_PROMPT,
        state_schema=QuoteState,
        context_schema=Session,
        checkpointer=checkpointer,
        store=store,
        middleware=[
            forced_steps,
            ToolErrorMiddleware(explain_to_model),
            ModelCallLimitMiddleware(run_limit=12, exit_behavior="end"),
            HumanInTheLoopMiddleware(
                interrupt_on={
                    send_tool.name: {"allowed_decisions": ["approve", "reject"]}
                }
            ),
        ],
    )


def drive(agent, first_input, cfg, ctx, answer):
    """Run until done, answering each pause with answer(kind, payload)."""
    stream_input = first_input
    while True:
        result = agent.invoke(stream_input, cfg, context=ctx)
        if "__interrupt__" not in result:
            return result
        payload = result["__interrupt__"][0].value
        kind = payload.get("kind", "approval")
        stream_input = Command(resume=answer(kind, payload))
