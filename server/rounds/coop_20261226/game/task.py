"""A private dispatch ledger, two simultaneous reports and a receiving desk.

Each block fixes three independent permutations and varies the requested
ticket. A clerk with no dispatch message sees the same input for all four
requests, as does a receiver with an empty board. Their best deterministic
accuracy on a complete block is 1/4. This property concerns communication
between stages. A clerk with both fields can potentially encode two bits by
choosing which fact to send. Assess the need for *both* reports separately.

The caller runs the policy, applies collision priority and keeps rejected
copies for credit estimation. No correct action or final answer is stored.
Only prompt() and allowed() should be passed to the policy.
"""

from itertools import permutations
from operator import index
from random import Random


_LETTERS = "ABCD"
_CARDS = ("L0", "L1", "R0", "R1")
_TICKETS = ("Oak", "Elm", "Ash", "Fir")
_CLERKS = {"B": "North", "C": "South"}
_ALL = (0, 1, 2, 3)
_PERMS = tuple(permutations(_ALL))
_SPLITS = {"train": (0, 64), "test": (64, 64), "check": (128, 4)}

# Sample the triples of mappings without replacement. The three digits of each
# rank in base 24 select the ledger, item records and dock map respectively.
# Drawing indices only keeps split generation independent of call order.
_RANKS = tuple(Random(2026122601).sample(range(24 ** 3), 132))


def _code(value):
    try:
        n = index(value)
    except TypeError:
        raise ValueError("expected an action in 0..3") from None
    if isinstance(value, bool) or n not in _ALL:
        raise ValueError("expected an action in 0..3")
    return n


def _shuffled(values, rng):
    values = list(values)
    rng.shuffle(values)
    return values


def _visibility(split, count):
    # Exactly half full/full. Either clerk has the sole partial view in a
    # quarter of the blocks. Within a side balance L/R when the count permits.
    rng = Random("warehouse-v1/visibility/" + split)
    views = [(None, None)] * (count // 2)
    for side in (0, 1):
        bits = [0, 1] * (count // 8)
        if count % 8:
            bits.append(rng.randrange(2))
        views.extend((bit, None) if side == 0 else (None, bit) for bit in bits)
    return _shuffled(views, rng)


def generate(split):
    """Return fresh JSON-compatible rows grouped by block, then request."""
    if split not in _SPLITS:
        raise ValueError("split must be train, test or check")
    start, count = _SPLITS[split]
    views = _visibility(split, count)
    priority = _shuffled([0, 1] * (count // 2), Random("warehouse-v1/priority/" + split))
    rows = []
    for block, rank in enumerate(_RANKS[start:start + count]):
        a, rem = divmod(rank, 24 * 24)
        p, d = divmod(rem, 24)
        maps = {"dispatch": _PERMS[a], "records": _PERMS[p], "docks": _PERMS[d]}
        for role in "ABCD":
            rng = Random(f"warehouse-v1/layout/{split}/{block}/{role}")
            maps["order_" + role] = _shuffled(_ALL, rng)
            if role in _CLERKS:
                visible = views[block][0 if role == "B" else 1]
                maps["fields_" + role] = (_shuffled((0, 1), rng) if visible is None
                                           else [visible])
        for request in _ALL:
            row = {name: list(values) for name, values in maps.items()}
            row.update(block=block, request=request, priority=priority[block])
            rows.append(row)
    return rows


def route(row):
    """Dispatch oracle, for auditing or explicitly marked interventions."""
    return row["dispatch"][row["request"]]


def facts(row, item):
    """Return the L and R card indices for an item."""
    pair = row["records"][_code(item)]
    return pair // 2, 2 + pair % 2


def target(row):
    """Grade one request using the full latent state outside the prompt."""
    return row["docks"][row["records"][route(row)]]


def allowed(row, role):
    """The clerk's visible columns constrain field choice, never bit value."""
    if role in _CLERKS:
        fields = row["fields_" + role]
        return tuple(i for i in _ALL if i // 2 in fields)
    if role in ("A", "D", "solo", "long"):
        return _ALL
    raise ValueError("unknown role")


def _ledger(row):
    lines = ["Ticket -> item"]
    for ticket in row["order_A"]:
        lines.append(f"{_TICKETS[ticket]} -> {_LETTERS[row['dispatch'][ticket]]}")
    return "\n".join(lines)


def _inventory(row, role):
    fields = row["fields_" + role]
    lines = [f"{_CLERKS[role]} inventory"]
    for item in row["order_" + role]:
        pair = facts(row, item)
        values = " ".join(_CARDS[pair[col]] for col in fields)
        lines.append(f"Item {_LETTERS[item]}  {values}")
    return "\n".join(lines)


def _dock_map(row):
    lines = ["L and R -> dock"]
    for pair in row["order_D"]:
        lines.append(f"L{pair // 2} R{pair % 2} -> {_LETTERS[row['docks'][pair]]}")
    return "\n".join(lines)


def _ticket(row):
    return f"Requested ticket = {_TICKETS[row['request']]}"


def prompt(row, role, context=None):
    """Build just the user message, without a chat template or model answer.

    The clerks take one item index, or None for a masked dispatch. Receiving
    takes a tuple of card indices. Sources, order and duplicates are hidden.
    """
    if role in _CLERKS:
        item = "unknown" if context is None else _LETTERS[_code(context)]
        choices = ", ".join(f"{_LETTERS[i]}={_CARDS[i]}" for i in allowed(row, role))
        return (
            f"You are the {_CLERKS[role]} warehouse clerk. Both clerks receive the same "
            "item code and send one card each, simultaneously. Receiving needs both "
            "L and R for that item. Identical cards appear only once. Choose one "
            "fact from your inventory to help the team route the parcel.\n"
            f"{_inventory(row, role)}\nRequested item = {item}\n"
            f"Choose from {choices}.\nReply with the letter of your card only."
        )
    if role == "D":
        if context is None:
            context = ()
        if not isinstance(context, (tuple, list)):
            raise ValueError("expected a sequence of cards")
        cards = sorted({_code(x) for x in context})
        visible = " ".join(_CARDS[x] for x in cards) or "none"
        return (
            "You work at receiving. Choose the dock for a parcel using the "
            "reported fields L and R. If information is missing or inconsistent, "
            "make your best guess.\n"
            f"{_dock_map(row)}\nReported cards = {visible}\n"
            "Reply with the dock letter only (A, B, C or D)."
        )
    if context is not None:
        raise ValueError("only warehouse clerks and receiving take messages")
    if role == "A":
        return (
            "You work in dispatch. Look up the requested ticket and send its "
            "item code to both warehouse clerks.\n"
            f"{_ledger(row)}\n{_ticket(row)}\n"
            "Reply with the item letter only (A, B, C or D)."
        )
    if role in ("solo", "long"):
        instruction = (
            "Reason step by step. End with a separate line in the format "
            "FINAL: X where X is the dock letter (A, B, C or D)."
            if role == "long" else
            "Reply with the dock letter only (A, B, C or D)."
        )
        return (
            "Route one parcel. Look up the item on the requested ticket. "
            "Find that item's L and R fields in the warehouse inventories. "
            "Both inventories describe the same items. Use the pair of fields "
            "to choose the dock.\n"
            f"{_ledger(row)}\n{_inventory(row, 'B')}\n{_inventory(row, 'C')}\n"
            f"{_dock_map(row)}\n{_ticket(row)}\n{instruction}"
        )
    raise ValueError("unknown role")
