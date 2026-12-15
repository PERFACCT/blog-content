"""Fictional data for a coffee wholesaler. Every name and ID is invented."""

CUSTOMERS = {
    "C-101": {
        "name": "Brandt Kaffee GmbH",
        "town": "Hamburg",
        "notes": "Buyer is usually at the Hamburg office on Mondays.",
    },
    "C-102": {
        "name": "Brandt & Soehne",
        "town": "Bremen",
        "notes": "Pays on 60-day terms.",
    },
    "C-103": {
        "name": "Brandt Roastery",
        "town": "Kiel",
        "notes": "Orders the house espresso every month.",
    },
    "C-200": {
        "name": "Nordlicht Cafe",
        "town": "Luebeck",
        "notes": "",
    },
}

PRODUCTS = {
    "ESP-250": {"name": "House Espresso, 250 g", "price": 7.90},
    "ESP-1000": {"name": "House Espresso, 1 kg", "price": 26.50},
    "FIL-1000": {"name": "Filter Blend, 1 kg", "price": 22.00},
}

SHIPPERS = {
    "S-1": "Harbour Freight",
    "S-2": "CargoBike Express",
    "S-3": "Overnight Parcel",
}

# The request every part of the series follows.
REQUEST = "Quote 4 bags of the house espresso for Brandt, usual shipper."


def find(table: dict, query: str, field: str = "name") -> dict:
    """Return the rows of `table` whose `field` contains `query`."""
    q = query.lower()
    return {
        key: row
        for key, row in table.items()
        if q in (row[field] if isinstance(row, dict) else row).lower()
    }
