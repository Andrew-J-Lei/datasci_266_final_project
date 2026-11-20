import argparse
from peft import PeftModel
from common import load_model, run_system
from lora_train import ADAPTER_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--adapter", default=ADAPTER_DIR)
    args = parser.parse_args()
    tok, model = load_model()
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    run_system("lora", tok=tok, model=model, split=args.split, limit=args.limit)


if __name__ == "__main__":
    main()
