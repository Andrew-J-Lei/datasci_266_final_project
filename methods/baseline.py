import argparse
from common import run_system


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    run_system("baseline", split=args.split, limit=args.limit)


if __name__ == "__main__":
    main()
