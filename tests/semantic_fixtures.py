"""Read the candidate manifest actually presented to a synthetic judge."""
import json
import re


def prompt_candidates(prompt):
    decoder = json.JSONDecoder()
    for pos in re.finditer(r"(?m)^\[\s*\{", prompt):
        try:
            candidates, _ = decoder.raw_decode(prompt[pos.start():])
        except ValueError:
            continue
        if candidates and all(isinstance(c, dict) and "candidate_id" in c for c in candidates):
            return candidates
    raise AssertionError("Missing L3 candidate manifest")


def scripted_checks(prompt, tiers=None):
    checks = []
    for candidate in prompt_candidates(prompt):
        check = {key: candidate[key] for key in ("candidate_id", "check_id", "event_type", "target")}
        verdict = (tiers or {}).get(check["check_id"], "NO_OPPORTUNITY" if candidate["conditional"] else "BASIC")
        checks.append({**check, "verdict": verdict, "actor_attribution": "human_authored",
                       "evidence_turns": candidate["event_turn_indices"] if verdict != "NO_OPPORTUNITY" else [],
                       "reason": "Synthetic response"})
    return {"checks": checks}
