"""The only file that speaks to the server of the language model. LEFT OUT HERE: the message format and the price list would name the model, and the
team has not declared it yet. This page says what the file must provide; the loop does not run without it.

send() gets neutral messages: {"role": "user" or "model", "content": [...]} with the parts
    {"type": "text", "text": ...} , {"type": "picture", "png": base64 text} , {"type": "call", "id": ..., "name": ..., "arguments": {...}} (from the model) ,
    {"type": "answer", "id": ..., "failed": True or False, "content": [text and picture parts]} (our reply to a call)."""

PRICE = {"input": None, "output": None}      # US dollars per million tokens; "input" is the dearest kind of input, for the worst case. To be filled in


class Refused(Exception):
    """the server does not take the request (key, credit, rate limit, invalid message); not billed"""


class NotSent(Exception):
    """no connection: the request never left; not billed"""


class Broken(Exception):
    """the connection broke or the server failed during the answer: may be billed, so the call stays in the ledger at its worst case"""


def send(config, key, address, system, tools, messages):
    """one call -> dict(content=[parts], ended="call" | "text" | "cut" | "refused", tokens={"input": n, "output": n}, usd=cost)"""
    raise NotImplementedError("the part for the model's server is left out of this folder, see the first lines of model_api.py")
