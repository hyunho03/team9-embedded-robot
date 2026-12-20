"""Return the open, empty arm to recorded HOME and leave camera ownership alone."""
import argparse

import random_pregrasp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="HOME 승인 후 복귀하고 종료")
    mode.add_argument("--check-live", action="store_true", help="복귀 경로만 계산")
    args = parser.parse_args()
    random_pregrasp.cli(["--to-home", "--execute" if args.execute else "--check-live"])
