"""Existing entry point for the standalone L1 kit."""
if __package__:
    from .build_trial_kit import build as build_trial, main
else:
    from build_trial_kit import build as build_trial, main


def build(output):
    return build_trial(output, l1_only=True)


if __name__ == "__main__":
    main(l1_only=True)
