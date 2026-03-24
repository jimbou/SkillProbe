import json
import sys

session_file = sys.argv[1]

entries = []
by_id = {}

with open(session_file) as f:
    for line in f:
        obj = json.loads(line)
        entries.append(obj)
        if "id" in obj:
            by_id[obj["id"]] = obj

# global metadata
provider = None
model = None
thinking_level = None
cwd = None

for e in entries:
    if e.get("type") == "session":
        cwd = e.get("cwd")
    elif e.get("type") == "model_change":
        provider = e.get("provider")
        model = e.get("modelId")
    elif e.get("type") == "thinking_level_change":
        thinking_level = e.get("thinkingLevel")

def get_text_from_message(message_obj):
    parts = []
    for c in message_obj.get("message", {}).get("content", []):
        if c.get("type") == "text":
            parts.append(c.get("text", ""))
    return "\n".join(parts).strip() or None

def get_thinking_text(message_obj):
    parts = []
    for c in message_obj.get("message", {}).get("content", []):
        if c.get("type") == "thinking":
            parts.append(c.get("thinking", ""))
    return "\n".join(parts).strip() or None

def get_tool_call(message_obj, tool_call_id=None):
    for c in message_obj.get("message", {}).get("content", []):
        if c.get("type") == "toolCall":
            if tool_call_id is None or c.get("id") == tool_call_id:
                return {
                    "id": c.get("id"),
                    "name": c.get("name"),
                    "arguments": c.get("arguments", {})
                }
    return None

def empty_effects():
    return {
        "effectSummary": None,
        "counts": {"added": 0, "removed": 0, "modified": 0},
        "filesAdded": [],
        "filesRemoved": [],
        "filesModified": [],
        "gitChanged": False,
        "envChanged": False,
    }

steps = []

for idx, entry in enumerate(entries):
    if entry.get("type") != "message":
        continue
    msg = entry.get("message", {})
    if msg.get("role") != "toolResult":
        continue

    tool_call_id = msg.get("toolCallId")
    tool_name = msg.get("toolName")
    is_error = msg.get("isError", False)

    assistant_before = by_id.get(entry.get("parentId"))
    if not assistant_before or assistant_before.get("message", {}).get("role") != "assistant":
        continue

    user_entry = by_id.get(assistant_before.get("parentId"))
    if user_entry and user_entry.get("message", {}).get("role") != "user":
        user_entry = None

    # optional attached state_diff immediately after toolResult
    state_diff = None
    assistant_after = None

    for candidate in entries:
        if candidate.get("parentId") == entry.get("id") and candidate.get("type") == "state_diff":
            state_diff = candidate
            break

    if state_diff:
        for candidate in entries:
            if (
                candidate.get("parentId") == state_diff.get("id")
                and candidate.get("type") == "message"
                and candidate.get("message", {}).get("role") == "assistant"
            ):
                assistant_after = candidate
                break
    else:
        for candidate in entries:
            if (
                candidate.get("parentId") == entry.get("id")
                and candidate.get("type") == "message"
                and candidate.get("message", {}).get("role") == "assistant"
            ):
                assistant_after = candidate
                break

    observation = get_text_from_message(entry)

    effects = empty_effects()
    state_diff_id = None
    state_diff_ts = None

    if state_diff:
        effects = {
            "effectSummary": state_diff.get("summary"),
            "counts": state_diff.get("counts", {"added": 0, "removed": 0, "modified": 0}),
            "filesAdded": state_diff.get("filesAdded", []),
            "filesRemoved": state_diff.get("filesRemoved", []),
            "filesModified": state_diff.get("filesModified", []),
            "gitChanged": state_diff.get("gitChanged", False),
            "envChanged": state_diff.get("envChanged", False),
        }
        state_diff_id = state_diff.get("id")
        state_diff_ts = state_diff.get("timestamp")

    step = {
        "stepId": tool_call_id,
        "status": "tool_error" if is_error else "success",
        "provider": provider,
        "model": model,
        "thinkingLevel": thinking_level,
        "cwd": cwd,

        "userMessageId": user_entry.get("id") if user_entry else None,
        "assistantToolCallMessageId": assistant_before.get("id"),
        "toolResultMessageId": entry.get("id"),
        "stateDiffId": state_diff_id,
        "assistantFollowupMessageId": assistant_after.get("id") if assistant_after else None,

        "timestamps": {
            "user": user_entry.get("timestamp") if user_entry else None,
            "assistantToolCall": assistant_before.get("timestamp"),
            "toolResult": entry.get("timestamp"),
            "stateDiff": state_diff_ts,
            "assistantFollowup": assistant_after.get("timestamp") if assistant_after else None,
        },

        "userText": get_text_from_message(user_entry) if user_entry else None,
        "thoughtBefore": get_thinking_text(assistant_before),
        "action": get_tool_call(assistant_before, tool_call_id),
        "observation": {
            "toolName": tool_name,
            "isError": is_error,
            "rawText": observation,
        },
        "effects": effects,
        "thoughtAfter": get_thinking_text(assistant_after) if assistant_after else None,
        "finalText": get_text_from_message(assistant_after) if assistant_after else None,
    }

    steps.append(step)

out_file = session_file.replace(".jsonl", ".steps.json")
with open(out_file, "w") as f:
    json.dump(steps, f, ensure_ascii=False, indent=2)

print(out_file)