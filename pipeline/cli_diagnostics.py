"""Keep exception chains and external status messages out of saved CLI logs."""
import argparse
import sys

from .redaction import redact_text


class RedactingArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        super().error(redact_text(message))


def run_cli(main):
    try:
        return main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {redact_text(str(exc))}", file=sys.stderr)
        return 1
