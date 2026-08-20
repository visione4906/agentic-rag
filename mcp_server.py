"""An MCP server that exposes retrieval as a TOOL the model decides to call.

WHY THIS AND NOT A PREPENDED CONTEXT BLOB
The usual "RAG" shape is: embed the question, staple the top 5 chunks to
the prompt, send it. That retrieves exactly once, whether or not the
question needs it, and it cannot go back for more. Here the model is
handed a tool and a schema and decides for itself: whether to search at
all, what to search for, and whether the first result was enough. A
question it can answer without the corpus costs no retrieval; a question
with two parts gets two searches.

WHY THE PROTOCOL IS HAND-ROLLED
MCP over stdio is newline-delimited JSON-RPC 2.0. Writing the three
methods directly (initialize, tools/list, tools/call) is about sixty
lines and makes the contract legible, which matters more here than a
dependency would.

STDOUT IS THE WIRE. Anything printed to stdout that is not a JSON-RPC
frame corrupts the session, so every diagnostic goes to stderr.
"""
import json
import os
import sys
import time

from retrieve import Index

# WHY A FILE AND NOT STDERR: the first version logged tool invocations to
# stderr, and the caller counted them by grepping the subprocess's stderr.
# It always counted zero, even on answers that were plainly grounded and
# cited real chunk ids. Claude Code runs an MCP server as its own child
# and does not pass that child's stderr up to the parent, so the evidence
# never reached the process looking for it. A silence that was read as
# "the tool never fired" was actually a closed pipe. The server now
# appends every call to a JSONL file, which is durable, greppable, and
# survives the process that made it.
CALL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_calls.jsonl")


def record(entry):
    entry["ts"] = time.time()
    with open(CALL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "search_docs",
        "description": (
            "Search the indexed documentation and return the most relevant "
            "passages with their heading path. Use this whenever the answer "
            "depends on what the documents actually say. Prefer several "
            "narrow searches over one broad one."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, in natural language or keywords.",
                },
                "k": {
                    "type": "integer",
                    "description": "How many passages to return (1-10). Default 5.",
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        },
    }
]

_index = None


def index():
    global _index
    if _index is None:
        _index = Index("index.db")
        log(f"index loaded: {len(_index.ids)} chunks")
    return _index


def log(msg):
    print(f"[mcp] {msg}", file=sys.stderr, flush=True)


def call_tool(name, args):
    if name != "search_docs":
        raise ValueError(f"unknown tool: {name}")
    query = (args or {}).get("query", "").strip()
    if not query:
        raise ValueError("query is required and must not be empty")
    k = int((args or {}).get("k", 5))
    k = max(1, min(10, k))
    hits = index().search(query, k=k)
    log(f"search_docs({query!r}, k={k}) -> {len(hits)} hits")
    record({"tool": name, "query": query, "k": k,
            "hit_ids": [h["id"] for h in hits],
            "top_rrf": hits[0]["rrf"] if hits else None})
    if not hits:
        return "No passages matched that query."
    return "\n\n".join(
        f"[chunk {h['id']}] {h['heading']}\n{h['text']}" for h in hits
    )


def handle(req):
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "agentic-rag", "version": "0.1.0"},
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        params = req.get("params") or {}
        try:
            text = call_tool(params.get("name"), params.get("arguments"))
            return {"content": [{"type": "text", "text": text}]}
        except Exception as e:  # surfaced to the model, not swallowed
            log(f"tool error: {e}")
            return {
                "content": [{"type": "text", "text": f"Tool error: {e}"}],
                "isError": True,
            }
    if rid is None:
        return None  # a notification; no reply is owed
    raise ValueError(f"unknown method: {method}")


def main():
    log("server up, waiting on stdin")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            log("dropped a frame that was not JSON")
            continue
        rid = req.get("id")
        try:
            result = handle(req)
        except Exception as e:
            if rid is not None:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "error": {"code": -32603, "message": str(e)},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
            continue
        if result is None or rid is None:
            continue
        sys.stdout.write(
            json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
