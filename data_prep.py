import json
import glob
import os
import re
import random
from datetime import datetime

DATA_DIR = "data"
OUT_DIR = "processed"
MAX_CONTEXT_TURNS = 10
MERGE_GAP_SECONDS = 600
CONTEXT_GAP_SECONDS = 7200
SEED = 266

TAPBACK_RE = re.compile(
    r'^(Loved|Liked|Disliked|Laughed at|Emphasized|Questioned|Removed a .*? from) [“"]'
)
URL_ONLY_RE = re.compile(r'^\s*https?://\S+\s*$')


def load_messages(path):
    messages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            text = (m.get("text") or "").replace("￼", "").strip()
            if not text:
                continue
            if TAPBACK_RE.match(text):
                continue
            if URL_ONLY_RE.match(text):
                continue
            m["text"] = text
            m["ts"] = datetime.fromisoformat(m["timestamp"])
            messages.append(m)
    messages.sort(key=lambda m: m["ts"])
    return messages


def merge_turns(messages):
    turns = []
    for m in messages:
        sender = "me" if m["is_from_me"] else (m.get("sender") or m.get("sender_handle") or "other")
        if (
            turns
            and turns[-1]["sender"] == sender
            and (m["ts"] - turns[-1]["end_ts"]).total_seconds() <= MERGE_GAP_SECONDS
        ):
            turns[-1]["text"] += "\n" + m["text"]
            turns[-1]["end_ts"] = m["ts"]
            turns[-1]["n_bubbles"] += 1
        else:
            turns.append({
                "sender": sender,
                "text": m["text"],
                "start_ts": m["ts"],
                "end_ts": m["ts"],
                "n_bubbles": 1,
            })
    return turns


def extract_examples(turns, conversation):
    examples = []
    for i, turn in enumerate(turns):
        if turn["sender"] != "me":
            continue
        if i == 0:
            continue
        prev = turns[i - 1]
        if prev["sender"] == "me":
            continue
        if (turn["start_ts"] - prev["end_ts"]).total_seconds() > CONTEXT_GAP_SECONDS:
            continue
        context = []
        j = i - 1
        while j >= 0 and len(context) < MAX_CONTEXT_TURNS:
            if (turns[j + 1]["start_ts"] - turns[j]["end_ts"]).total_seconds() > CONTEXT_GAP_SECONDS:
                break
            context.append({"sender": turns[j]["sender"], "text": turns[j]["text"]})
            j -= 1
        context.reverse()
        if not context:
            continue
        examples.append({
            "conversation": conversation,
            "context": context,
            "reply": turn["text"],
            "n_bubbles": turn["n_bubbles"],
            "timestamp": turn["start_ts"].isoformat(),
            "turn_index": i,
            "context_start_index": j + 1,
        })
    return examples


def assign_split(example, n_turns):
    train_end = int(n_turns * 0.80)
    dev_end = int(n_turns * 0.90)
    start = example["context_start_index"]
    end = example["turn_index"]
    if end < train_end:
        return "train"
    if start >= train_end and end < dev_end:
        return "dev"
    if start >= dev_end:
        return "test"
    return None


def main():
    random.seed(SEED)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.jsonl")))
    splits = {"train": [], "dev": [], "test": []}
    dropped = 0
    for path in files:
        conversation = os.path.splitext(os.path.basename(path))[0]
        messages = load_messages(path)
        turns = merge_turns(messages)
        examples = extract_examples(turns, conversation)
        for ex in examples:
            split = assign_split(ex, len(turns))
            if split is None:
                dropped += 1
                continue
            splits[split].append(ex)

    os.makedirs(OUT_DIR, exist_ok=True)
    for split in ["train", "dev", "test"]:
        path = os.path.join(OUT_DIR, f"{split}.jsonl")
        convs = {ex["conversation"] for ex in splits[split]}
        with open(path, "w", encoding="utf-8") as f:
            for ex in splits[split]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{split}: {len(splits[split])} examples from {len(convs)} conversations -> {path}")
    print(f"dropped at block boundaries: {dropped}")


if __name__ == "__main__":
    main()
