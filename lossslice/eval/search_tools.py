"""OpenAI tool schemas and retrieval for the BrowseComp-Plus agent."""

import json
from urllib.request import Request, urlopen

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find documents by terms",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open",
            "description": "Read a document by its identifier",
            "parameters": {
                "type": "object",
                "properties": {"docid": {"type": "string"}, "offset": {"type": "integer"}},
                "required": ["docid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": "Find text in a known document",
            "parameters": {
                "type": "object",
                "properties": {"docid": {"type": "string"}, "pattern": {"type": "string"}},
                "required": ["docid", "pattern"],
            },
        },
    },
]


def complete(endpoint, body):
    request = Request(
        endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=150) as r:
        return json.load(r)


def read_tool(db, function, dense_endpoint):
    args = json.loads(function["arguments"])
    name = function["name"]
    if name == "search":
        ranked = complete(dense_endpoint, {"query": args["query"], "top_k": 10})["results"]
        output = []
        for item in ranked:
            docid = str(item["docid"])
            row = db.execute("SELECT text FROM docs WHERE docid=? LIMIT 1", (docid,)).fetchone()
            if row is None:
                raise ValueError("dense retrieval returned an unknown corpus document ID")
            output.append({"docid": docid, "excerpt": row[0][:1000]})
        return output
    if name == "open":
        row = db.execute(
            "SELECT text FROM docs WHERE docid=? LIMIT 1", (str(args["docid"]),)
        ).fetchone()
        offset = max(0, int(args.get("offset", 0)))
        if row:
            return {
                "docid": args["docid"],
                "offset": offset,
                "text": row[0][offset : offset + 6400],
                "end": offset + 6400 >= len(row[0]),
            }
        return {"error": "unknown docid"}
    if name == "find":
        row = db.execute(
            "SELECT text FROM docs WHERE docid=? LIMIT 1", (str(args["docid"]),)
        ).fetchone()
        if row is None:
            return {"error": "unknown docid"}
        p = row[0].casefold().find(args["pattern"].casefold())
        if p < 0:
            return {"text": "No match in the selected document."}
        return {"docid": args["docid"], "offset": p, "text": row[0][max(0, p - 256) : p + 2048]}
    return {"error": "unknown tool"}
