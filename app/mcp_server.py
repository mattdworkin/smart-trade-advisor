"""Line-delimited JSON-RPC over stdio. Run with python -m app.mcp_server."""
import json
import sys
from uuid import uuid4

from sqlalchemy import select

from . import db, lake, operations, research

JOBS = {"prerun_" + ("skeptic_check" if k == "skeptic" else k): k
        for k in operations.OPTIONS}


def tools():
    def tool(name, description, properties, required=()):
        return dict(name=name, description=description, inputSchema=dict(
            type="object", properties=properties, required=list(required),
            additionalProperties=False))

    string = {"type": "string"}
    items = [
        tool("prerun_pass_list", "Current passing ledger entries", {}),
        tool("prerun_operation_get", "Poll a paper job", {"id": string}, ["id"]),
        tool("prerun_lake_query", "Read exported columns with equality filters",
             dict(table={"type": "string", "enum": list(lake.TABLES)},
                  columns={"type": "array", "items": string},
                  filters={"type": "object"}, limit={"type": "integer"}), ["table"]),
    ]
    fields = {k: {"type": "integer" if v == "int" else "number"}
              for k, v in research.PaperStrategySpec().describe()["types"].items()}
    options = dict(grid={"type": "object", "description": "Paper fields mapped to arrays"},
                   folds={"type": "integer"}, claim=string)
    for name, kind in JOBS.items():
        props = dict(fields, **{k: options[k] for k in operations.OPTIONS[kind]})
        spec = dict(type="object", properties=props, additionalProperties=False)
        if kind == "sweep":
            spec["required"] = ["grid"]
        items.append(tool(name, "Run paper " + kind, dict(spec=spec, idempotency_key=string),
                          ["spec"] if kind == "sweep" else []))
    return items


def call(name, args):
    definition = next((t for t in tools() if t["name"] == name), None)
    if not definition or not isinstance(args, dict):
        raise ValueError("Unknown tool or invalid arguments")
    schema = definition["inputSchema"]
    if args.keys() - schema["properties"].keys() or set(schema["required"]) - args.keys():
        raise ValueError("Invalid tool arguments")
    if name in JOBS:
        job = operations.submit(JOBS[name], args.get("spec", {}),
                                args.get("idempotency_key", uuid4().hex))
        return operations.run_operation(job["id"])
    if name == "prerun_operation_get":
        if not isinstance(args["id"], str):
            raise ValueError("Expected string id")
        return operations.get(args["id"])
    if name == "prerun_lake_query":
        return lake.query(**args)
    entries = db.ledger_entries
    with db.get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(select(entries).where(
            entries.c.status == "passing").order_by(entries.c.ticker)).mappings()]


def handle(request):
    reply = {"jsonrpc": "2.0", "id": None}
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or "method" not in request:
        return dict(reply, error=dict(code=-32600, message="Invalid request"))
    if "id" not in request:
        return None
    reply["id"] = request["id"]
    method = request["method"]
    params = request.get("params", {})
    try:
        if method == "initialize":
            result = dict(protocolVersion="2024-11-05", capabilities={"tools": {}},
                          serverInfo={"name": "prerun", "version": "1"})
        elif method == "tools/list":
            result = {"tools": tools()}
        elif method == "tools/call":
            value = call(params["name"], params.get("arguments", {}))
            result = {"content": [{"type": "text", "text": json.dumps(value)}]}
        else:
            return dict(reply, error=dict(code=-32601, message="Method not found"))
    except (ValueError, TypeError, KeyError, AttributeError):
        return dict(reply, error=dict(code=-32602, message="Invalid parameters or unavailable data"))
    except Exception:
        return dict(reply, error=dict(code=-32603, message="Internal error"))
    return dict(reply, result=result)


if __name__ == "__main__":
    for line in sys.stdin:
        try:
            response = handle(json.loads(line))
        except ValueError:
            response = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32700, "message": "Parse error"}}
        if response is not None:
            print(json.dumps(response), flush=True)
