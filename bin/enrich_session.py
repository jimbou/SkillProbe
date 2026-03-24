import json
import os
import glob
import sys
from copy import deepcopy

session_file = sys.argv[1]
diff_dir = os.path.expanduser("~/.pi/agent/.pi-traces")

diffs = {}
for path in glob.glob(os.path.join(diff_dir, "diff-*.json")):
    with open(path) as f:
        obj = json.load(f)
    tool_call_id = os.path.basename(path)[5:-5]
    diffs[tool_call_id] = obj

entries = []
with open(session_file) as f:
    for line in f:
        entries.append(json.loads(line))

enriched = []

for entry in entries:
    enriched.append(entry)

    if entry.get("type") == "message":
        msg = entry.get("message", {})
        if msg.get("role") == "toolResult":
            tool_call_id = msg.get("toolCallId")
            if tool_call_id in diffs:
                d = diffs[tool_call_id]

                files_added = d.get("filesAdded", [])
                files_removed = d.get("filesRemoved", [])
                files_modified = d.get("filesModified", [])

                changed = []
                changed.extend(files_added)
                changed.extend(files_removed)
                changed.extend(files_modified)

                if files_added and not files_removed and not files_modified:
                    summary = f"Added {', '.join(files_added[:3])}"
                elif files_removed and not files_added and not files_modified:
                    summary = f"Removed {', '.join(files_removed[:3])}"
                elif files_modified and not files_added and not files_removed:
                    summary = f"Modified {', '.join(files_modified[:3])}"
                elif changed:
                    summary = (
                        f"Changed {len(changed)} file(s): "
                        + ", ".join(changed[:3])
                    )
                else:
                    summary = "No file changes"

                # Make timestamp align with parent toolResult timestamp
                diff_timestamp = entry["timestamp"]

                diff_entry = {
                    "type": "state_diff",
                    "id": f"diff-{tool_call_id}",
                    "parentId": entry["id"],
                    "timestamp": diff_timestamp,
                    "toolCallId": tool_call_id,
                    "toolName": d["toolName"],
                    "cwd": d["cwd"],
                    "command": d.get("command", ""),
                    "summary": summary,
                    "counts": {
                        "added": len(files_added),
                        "removed": len(files_removed),
                        "modified": len(files_modified),
                    },
                    "filesAdded": files_added,
                    "filesRemoved": files_removed,
                    "filesModified": files_modified,
                    "gitChanged": d.get("gitChanged", False),
                    "envChanged": d.get("envChanged", False),
                    "git": d.get("git"),
                    "env": d.get("env"),
                }
                enriched.append(diff_entry)

# Rewire assistant messages that immediately follow a toolResult to depend on the diff
rewired = []
for idx, entry in enumerate(enriched):
    e = deepcopy(entry)
    if (
        e.get("type") == "message"
        and e.get("message", {}).get("role") == "assistant"
        and idx > 0
    ):
        prev = enriched[idx - 1]
        if prev.get("type") == "state_diff":
            e["parentId"] = prev["id"]
    rewired.append(e)

out_file = session_file.replace(".jsonl", ".enriched.jsonl")
with open(out_file, "w") as f:
    for entry in rewired:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(out_file)