"""Dispatcher for the isolated BFIC-DecayTrust SST-2 experiment."""
import argparse
import sys


ARMS = ("bfic_decaytrust",)
BFIC_ARM = "bfic_decaytrust"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("task")
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    sys.argv = ["bfic_entry.py", args.root, args.task, args.arm, str(args.seed)]
    if args.arm == BFIC_ARM:
        from bfic_entry import main as run
    else:
        from baseline_entry import main as run
    run()


if __name__ == "__main__":
    main()
