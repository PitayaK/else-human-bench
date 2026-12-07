import unittest

from parsers.common import usage
from scripts.compare_l1_snapshots import event_changes, native_tokens, summarize
from tests.test_l1 import fixture


class SnapshotComparison(unittest.TestCase):
    def test_native_rollup_supersedes_turn_attribution(self):
        s = fixture("s", ["input"])
        self.assertIsNone(native_tokens(s))
        s["turns"][0]["usage"] = usage(100)
        s["unallocated_usage"] = usage(10)
        self.assertEqual(native_tokens(s),110)
        s["usage"] = usage(120)
        self.assertEqual(native_tokens(s),120)

    def test_only_a_strict_old_prefix_confirms_restoration(self):
        old, newer = fixture("s", ["one","two"]), fixture("s", ["one","two"])
        for s in (old,newer):
            s["total_steps"] = 1
            for n,turn in enumerate(s["turns"]):
                turn.update(user_message_id=f"u-{n}", assistant_text="A"*2000)
        newer["turns"][0]["assistant_text"] += "tail"
        newer["turns"][1]["assistant_text"] = "another reply" * 200
        old["turns"][0]["steps"].append({"call_id":"one"})
        newer["unassigned_steps"] = [{"call_id":"one"}]
        changes = event_changes(summarize(old),summarize(newer))
        self.assertEqual([x["ordinal"] for x in changes["confirmed_longer_reply"]], [1])
        self.assertEqual(changes["changed_call_owner"], [{"call_id":"one","old_ordinal":1,"new_ordinal":None}])
