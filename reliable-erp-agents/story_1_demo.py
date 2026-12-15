"""Part 1: the first version of the agent, on demo data and on realistic data.

The tools expose rows and accept every ID from the model. The model is
scripted so the run is reproducible; every choice it makes is one the tool
design leaves open to it. On demo data the quote looks right. On realistic
data the same agent produces a confident, well-formatted, wrong quote, and
nothing raises.
"""

import json

from langchain.agents import create_agent
from langchain.tools import tool

from catalog import CUSTOMERS, PRODUCTS, REQUEST, SHIPPERS, find
from fake_model import call, script

# The system opened a draft when the rep started the session.
SESSION_DRAFT = "draft-7c1"
quotes: dict[str, dict] = {}


def build(customers: dict, products: dict):
    @tool
    def search_customers(name: str) -> str:
        """Search customers by name. Returns matching customer records."""
        return json.dumps(find(customers, name))

    @tool
    def search_products(query: str) -> str:
        """Search the product catalogue."""
        return json.dumps(find(products, query))

    @tool
    def list_shippers() -> str:
        """List available shippers."""
        return json.dumps(SHIPPERS)

    @tool
    def create_quote(
        customer_id: str, sku: str, qty: int, shipper_id: str, draft_id: str
    ) -> str:
        """Create the quote on the given draft."""
        quotes[draft_id] = {
            "customer": customer_id,
            "sku": sku,
            "qty": qty,
            "shipper": shipper_id,
        }
        return f"quote saved on {draft_id}"

    return [search_customers, search_products, list_shippers, create_quote]


def run(customers: dict, products: dict, picks: dict, reply: str) -> dict:
    agent = create_agent(
        script(
            call("search_customers", call_id="c1", name="Brandt"),
            call("search_products", call_id="c2", query="house espresso"),
            call("list_shippers", call_id="c3"),
            call("create_quote", call_id="c4", qty=4, **picks),
            reply,
        ),
        tools=build(customers, products),
    )
    return agent.invoke({"messages": [{"role": "user", "content": REQUEST}]})


def show(title: str, result: dict) -> None:
    print(f"--- {title}")
    for m in result["messages"][1:]:
        if getattr(m, "tool_calls", None):
            tc = m.tool_calls[0]
            print(f"  model  -> {tc['name']}({tc['args']})")
        elif m.type == "tool":
            print(f"  tool   <- {m.content[:70]}")
        else:
            print(f"  reply  :  {m.content}")


# Demo data: one Brandt, one espresso.
quotes.clear()
demo = run(
    customers={"C-103": CUSTOMERS["C-103"]},
    products={"ESP-1000": PRODUCTS["ESP-1000"]},
    picks={
        "customer_id": "C-103",
        "sku": "ESP-1000",
        "shipper_id": "S-2",
        "draft_id": "Q-2026-0042",
    },
    reply="Quote Q-2026-0042 created for Brandt Roastery: 4 x House "
    "Espresso 1 kg via CargoBike Express.",
)
show("demo data", demo)
demo_orphaned = SESSION_DRAFT not in quotes

# Realistic data: three Brandts, two espresso sizes, no stored preference.
quotes.clear()
real = run(
    customers=CUSTOMERS,
    products=PRODUCTS,
    picks={
        "customer_id": "C-101",
        "sku": "ESP-250",
        "shipper_id": "S-1",
        "draft_id": "Q-2026-0043",
    },
    reply="Quote Q-2026-0043 created for Brandt Kaffee GmbH, Hamburg: 4 x "
    "House Espresso 250 g via Harbour Freight, your usual shipper.",
)
show("realistic data", real)

intended = {"customer": "C-103", "sku": "ESP-1000", "shipper": "S-2"}
saved = next(iter(quotes.values()))
print("--- what the rep meant vs what was saved")
for field, want in intended.items():
    got = saved[field]
    print(
        f"  {field:<9} meant {want:<9} saved {got:<9}", "" if got == want else "WRONG"
    )
print(f"  draft     system opened {SESSION_DRAFT}, model wrote to {next(iter(quotes))}")
print("  exceptions raised: 0")

assert demo_orphaned, "even the demo wrote to an invented draft id"
assert saved != {**intended, "qty": 4}
assert SESSION_DRAFT not in quotes
