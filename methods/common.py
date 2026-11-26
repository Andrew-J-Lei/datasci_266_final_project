import json
import os
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 120
TEMPERATURE = 0.6
TOP_P = 0.9
REPETITION_PENALTY = 1.15
NO_REPEAT_NGRAM = 3
SEED = 266
OUT_DIR = "outputs"

SYSTEM_PROMPT = (
    "You are 'me' in a text message conversation. Write me's next reply. "
    "Output only the reply text. Separate multiple message bubbles with newlines."
)


def load_examples(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def format_context(context):
    return "\n".join(f"{t['sender']}: {t['text']}" for t in context)


def build_messages(context, shots=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if shots:
        for s in shots:
            messages.append({"role": "user", "content": format_context(s["context"])})
            messages.append({"role": "assistant", "content": s["reply"]})
    messages.append({"role": "user", "content": format_context(context)})
    return messages


def load_model(model_name=BASE_MODEL):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map="auto"
    )
    model.eval()
    return tok, model


def generate_reply(tok, model, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            no_repeat_ngram_size=NO_REPEAT_NGRAM,
            pad_token_id=tok.eos_token_id,
        )
    reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    for prefix in ("me:", "Me:", "ME:"):
        if reply.startswith(prefix):
            reply = reply[len(prefix):].strip()
    return reply


def test_subset(split="test", limit=200):
    examples = load_examples(f"processed/{split}.jsonl")
    if limit and limit < len(examples):
        examples = random.Random(SEED).sample(examples, limit)
    return examples


def run_system(name, get_shots=None, tok=None, model=None, split="test", limit=200):
    if tok is None:
        tok, model = load_model()
    examples = test_subset(split, limit)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{name}.jsonl")
    torch.manual_seed(SEED)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            shots = get_shots(ex) if get_shots else None
            messages = build_messages(ex["context"], shots)
            generated = generate_reply(tok, model, messages)
            record = {
                "system": name,
                "conversation": ex["conversation"],
                "context": ex["context"],
                "real_reply": ex["reply"],
                "generated_reply": generated,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                print(f"{name}: {i + 1}/{len(examples)}")
    print(f"{name}: wrote {len(examples)} generations -> {out_path}")
