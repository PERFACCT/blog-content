"""Part 2: the same request through the guarded agent.

The model is scripted with the same intent as in Part 1. This time it is
never asked to choose between similar records, never sees an ID it could
invent, and the quote waits for the rep's approval.
"""

from langgraph.checkpoint.memory import InMemorySaver

from catalog import CUSTOMERS, PRODUCTS, REQUEST, SHIPPERS
from fake_model import call, script
from quote_agent import Session, build_agent, drive, model_calls, saved_quotes

# What the rep clicks when the agent pauses.
REP_ANSWERS = {
    "customer": {"id": "C-103"},
    "product": {"id": "ESP-1000"},
    "shipper": {"id": "S-2", "remember": True},
    "approval": {"decisions": [{"type": "approve"}]},
}


def rep(kind: str, payload: dict) -> dict:
    if kind == "approval":
        req = payload["action_requests"][0]
        print(f"  pause  :  approve {req['name']}?")
    else:
        labels = [o["label"] for o in payload["options"]]
        print(f"  pause  :  pick a {kind} from {labels}")
    return REP_ANSWERS[kind]


agent = build_agent(
    script(
        call("resolve_customer", call_id="c1", name="Brandt"),
        call("resolve_product", call_id="c2", query="house espresso"),
        call("set_quantity", call_id="c3", bags=4),
        call("send_quote", call_id="c4"),
        "The quote for Brandt Roastery is sent.",
    ),
    checkpointer=InMemorySaver(),
)
cfg = {"configurable": {"thread_id": "quotes:rep-7:s1"}}
ctx = Session(user_id="rep-7", draft_id="draft-7c1")

result = drive(
    agent, {"messages": [{"role": "user", "content": REQUEST}]}, cfg, ctx, rep
)
for m in result["messages"][1:]:
    if m.type == "tool":
        print(f"  tool   <- {m.content}")
print(f"  reply  :  {result['messages'][-1].content}")

quote = saved_quotes["draft-7c1"]
print("--- saved quote")
print(f"  customer  {CUSTOMERS[quote['customer_id']]['name']}")
print(f"  product   {PRODUCTS[quote['sku']]['name']} x {quote['qty']}")
print(f"  shipper   {SHIPPERS[quote['shipper_id']]}")
print(f"  model calls: {len(model_calls)} (the shipper step skipped the model)")

assert quote == {
    "customer_id": "C-103",
    "sku": "ESP-1000",
    "qty": 4,
    "shipper_id": "S-2",
}
assert len(model_calls) == 5
