import argparse
import random
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from common import BASE_MODEL, SEED, build_messages, load_examples

MAX_LEN = 768
ADAPTER_DIR = "lora_adapter"


def tokenize_example(ex, tok):
    messages = build_messages(ex["context"])
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_messages = messages + [{"role": "assistant", "content": ex["reply"]}]
    full = tok.apply_chat_template(full_messages, tokenize=False)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels[:len(full_ids)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=20000)
    parser.add_argument("--max-per-conversation", type=int, default=2000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-file", default="processed/train.jsonl")
    parser.add_argument("--out", default=ADAPTER_DIR)
    parser.add_argument("--r", type=int, default=16)
    args = parser.parse_args()

    rng = random.Random(SEED)
    train = load_examples(args.train_file)
    rng.shuffle(train)
    counts = {}
    filtered = []
    for ex in train:
        c = ex["conversation"]
        if counts.get(c, 0) >= args.max_per_conversation:
            continue
        counts[c] = counts.get(c, 0) + 1
        filtered.append(ex)
    train = filtered[:args.max_train]
    dev = load_examples("processed/dev.jsonl")
    dev = rng.sample(dev, min(200, len(dev)))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype="auto", device_map="auto"
    )
    model.enable_input_require_grads()
    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=2 * args.r,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = Dataset.from_list([tokenize_example(ex, tok) for ex in train])
    dev_ds = Dataset.from_list([tokenize_example(ex, tok) for ex in dev])

    training_args = TrainingArguments(
        output_dir=f"{args.out}_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        seed=SEED,
        data_seed=SEED,
        warmup_steps=40,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train(resume_from_checkpoint=args.resume)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"adapter saved -> {args.out}")


if __name__ == "__main__":
    main()
