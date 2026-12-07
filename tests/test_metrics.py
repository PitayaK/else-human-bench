"""Small boundary fixtures with no dependency on private transcripts."""
import copy
import json
import unittest
from datetime import datetime, timedelta, timezone

from metrics.m_layer import compute

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
HOME = "/Users/tester"


def ts(seconds):
    return (BASE + timedelta(seconds=seconds)).isoformat()


def step(at, *, state="success", read=(), write=(), invoked=(), cmd="", skill=None, **extra):
    extra.setdefault("ended_at", ts(at))
    extra.setdefault("start_observed", True)
    return dict(timestamp=ts(at), outcome=state, is_error=state == "error",
                read_paths=list(read), write_paths=list(write), invoked_paths=list(invoked),
                is_write=bool(write), tool_name="tool", command=cmd, skill_invoked=skill, **extra)


def turn(at, *steps, text="", secs=0, usage=None):
    return dict(timestamp=ts(at), ended_at=ts(at + secs), user_text=text,
                duration_sec=secs, completed_at=ts(at+secs), tool_history_status="complete", steps=list(steps), usage=usage)


def session(sid, *turns, client="codex", workspace=HOME + "/project", substantive=True, **extra):
    return dict(session_id=sid, client=client, started_at=turns[0]["timestamp"], ended_at=turns[-1]["ended_at"],
                turns=list(turns), has_substantive_execution=substantive, workspace_path=workspace, **extra)


def usage(inp, rd, wr, out, *, aggregate=None):
    return dict(input_tokens=inp, cache_read_tokens=rd, cache_write_tokens=wr, output_tokens=out,
                total_tokens=inp+rd+wr+out if aggregate is None else aggregate, is_exact_split=aggregate is None,
                is_observed=True)


class MetricTest(unittest.TestCase):
    def test_depth_split_partial_usage_and_determinism(self):
        exact = usage(1_000_000, 2_000_000, 3_000_000, 4_000_000)
        agg = usage(0, 0, 0, 0, aggregate=1_000_000)
        src = [
            session("A", turn(0, usage=agg), substantive=False, usage=agg),
            session("B", turn(30, usage=exact), turn(31), client="claude_code"),
            session("C", *[turn(40+i) for i in range(6)], client="kimi_code", substantive=False),
            session("D", *[turn(60+i) for i in range(21)], unallocated_usage=agg),
        ]
        before = copy.deepcopy(src)
        raw, card = compute(src, home=HOME)
        self.assertEqual(src, before)
        self.assertEqual((raw, card), compute(list(reversed(src)), home=HOME))
        m = raw["M1"]
        self.assertEqual([x["count"] for x in m["session_depth_distribution"].values()], [1, 1, 1, 1])
        self.assertEqual(m["session_counts"]["multi_turn_substantive_count"], 2)
        self.assertEqual(m["tool_use"], {"sessions_with_calls": 0, "sessions_without_calls": 4,
                                         "sessions_unknown": 0, "denominator": 4, "ratio": 0})
        obs = m["token_usage"]
        self.assertEqual(obs["total"]["total_tokens"], 12_000_000)
        self.assertIsNone(obs["total"]["priced_subtotal_usd"])
        self.assertEqual(obs["total"]["unpriced_tokens"], 12_000_000)
        self.assertTrue(obs["by_client"]["codex"]["is_estimated"])
        self.assertIsNone(obs["by_client"]["codex"]["exact_split_tokens"])
        self.assertIsNone(obs["by_client"]["kimi_code"]["total_tokens"])
        self.assertEqual(obs["by_client"]["claude_code"]["exact_split_shares"]["cache_write_tokens"], .3)
        self.assertNotRegex(json.dumps(card, ensure_ascii=False), r"M[1-5]|P[59]0|熵")

    def test_leverage_boundaries_exclusions_and_unknown_outcomes(self):
        def batch(count, errors, at=0, repeating=False):
            return [step(at+i, state="error" if i < errors else "success", cmd="same" if repeating else str(i))
                    for i in range(count)]
        good = session("winner", turn(0, *batch(20, 2), secs=900))
        equal = session("exactly15", turn(1000, *batch(20, 3, 1000), secs=30))
        repeated = session("fivefails", turn(2000, *batch(30, 5, 2000, True), secs=40))
        looping = session("over40", turn(3000, *batch(30, 13, 3000), secs=40))
        hanging = session("gap", turn(4000, *batch(31, 0, 4000), secs=931))
        unknown = session("pending", turn(5000, step(5000, state="unknown")))
        qa = session("single", turn(6000, step(6000)), substantive=False)
        m, _ = compute([good, equal, repeated, looping, hanging, unknown, qa], home=HOME)
        self.assertEqual(m["M2"]["tool_active_turns"], 7)
        self.assertEqual(m["M2"]["all_human_tool_active_turns"], 7)
        self.assertEqual(m["M2"]["steps_per_turn_median"], 20)
        self.assertEqual(m["M2"]["steps_per_turn_p90"], 31)
        self.assertEqual(m["M2"]["max_steps_turn"]["session_id"], "gap")
        self.assertEqual(m["M2"]["max_steps_turn"]["step_count"], 31)
        self.assertEqual(m["M2"]["step_count"]["n"], 7)
        self.assertEqual(m["M1"]["steps_without_outcome"], 1)
        self.assertEqual(m["M1"]["total_successful_steps"], 20+20+30+30+31+1-2-3-5-13)

    def test_untimed_call_counts_towards_steps(self):
        call = step(5, state="success")
        call["timestamp"] = None
        raw,_ = compute([session("s",turn(0,call),turn(1))], home=HOME)
        self.assertEqual(raw["M1"]["total_successful_steps"],1)
        self.assertEqual(raw["M4"]["steps_without_timestamp"],1)
        self.assertEqual(raw["M2"]["max_steps_turn"]["step_count"], 1)

    def test_workspaces_and_path_units(self):
        s = [session(str(i), turn(i, step(i, write=["x.py", "x.py", "./ui/component.ts", "unknown.weird"]))) for i in range(3)]
        s.extend(session("tmp"+str(i), turn(i), workspace="/private/tmp/tmp-project") for i in range(3))
        s.extend(session("home"+str(i), turn(i), workspace=HOME) for i in range(3))
        s.append(session("err", turn(5, step(5, state="error", write=["failure.py"]),
                                     step(6, state="unknown", write=["unknown.md"]))))
        r, _ = compute(s, home=HOME)
        m = r["M3"]
        self.assertEqual(m["active_workspaces_count"], 1)
        self.assertEqual(m["file_write_operations"], 9)
        self.assertEqual(m["file_ops_domain_distribution"]["frontend_ui"]["count"], 3)
        self.assertEqual(m["file_ops_domain_distribution"]["other"]["count"], 3)

    def test_attention_switches_but_no_synthetic_idle_buckets(self):
        a = session("a", turn(0, step(1)), turn(1800, step(1801, state="error")))
        b = session("b", turn(100, step(101), step(102, state="error"), step(103, state="unknown")))
        # This final session first appears long after the A-B-A pattern.
        c = session("c", turn(9000, step(9001), secs=9000))
        m, _ = compute([a,b,c], home=HOME)
        v = m["M4"]
        self.assertEqual(v["interleaved_session_ratio"], 2/3)
        self.assertEqual(v["concurrent_10min_buckets"], 1)
        self.assertEqual(v["active_10min_buckets"], 4)
        self.assertIsNone(v["typical_concurrent_agents"])
        self.assertNotIn("error_rate_comparison", v)
        late, _ = compute([session("a", turn(0), turn(1801)), b], home=HOME)
        self.assertEqual(late["M4"]["interleaved_session_count"], 0)
        tied, _ = compute([session("a", turn(0), turn(2)), session("b", turn(2))], home=HOME)
        self.assertEqual(tied["M4"]["interleaved_session_count"], 0)

    def test_asset_measures_require_actual_success_temporal_order_and_independent_session(self):
        path = HOME+"/project/"
        skill = HOME+"/.agents/skills/demo/SKILL.md"
        a = session("previous-123456", turn(0, step(3, write=["docs/guide.md", "STATUS.md", "AGENTS.md", "scripts/job.py"]),
                                            step(4, read=["STATUS.md"]), step(5, write=["README.md"], is_scaffold=True),
                                            step(6, write=["templates/x.md"], state="error")), title="编辑旧稿")
        b = session("B", turn(100, step(101, read=["docs/guide.md", "STATUS.md", skill]),
                              step(102, invoked=["scripts/job.py"]), step(103, skill="demo"),
                              step(104, read=["AGENTS.md", "CLAUDE.md"], is_system_injected=True),
                              text="[$demo](abc/SKILL.md) 接上会话「编辑旧稿」 previous-123456"))
        c = session("C", turn(200, step(201, read=["README.md"]), text="上个会话被限流，请继续"))
        d = session("D", turn(300), turn(301), turn(302, step(303, read=["STATUS.md"])))
        e = session("E", turn(400, step(401, read=[HOME+"/.claude/projects/p/log.jsonl"]), text="/review verify"))
        x, _ = compute([a,b,c,d,e], home=HOME)
        m = x["M5"]
        self.assertEqual(m["asset_maintenance_count"]["file_write_operations"], 3)
        self.assertEqual(m["asset_maintenance_count"]["scaffold_operations_excluded"], 1)
        self.assertEqual(m["asset_maintenance_count"]["sessions"], 1)
        reuse = m["skill_and_script_reuse"]
        self.assertEqual(reuse["sessions"], 1)
        self.assertEqual(reuse["skill_only_sessions"], 1)
        self.assertEqual([v["sessions"] for v in reuse["top"] if v["name"] == "demo"], [1])
        self.assertEqual(m["cross_session_handoff_ratio"]["sessions"], 1)
        self.assertEqual(m["cross_session_handoff_ratio"]["forced_rate_limit_resumes_excluded"], 1)
        self.assertEqual(m["cross_session_handoff_ratio"]["by_session"]["codex/B"]["prior_session_title"], 1)
        conversion = m["codify_to_reuse_conversion"]
        self.assertEqual(conversion["unique_reused_paths"], 2)
        self.assertEqual(conversion["no_read_in_visible_followup"], 1)
        self.assertEqual({row["path"] for row in conversion["evidence"]},
                         {path+"scripts/job.py", path+"STATUS.md"})

    def test_structured_skill_activation_and_builtin_exclusion(self):
        a = session("A", turn(0, step(1, write=["skills/demo/SKILL.md"])))
        triggered = turn(10, text="/demo run")
        triggered["user_skill_invocations"] = [{"name": "demo", "source": "user",
                                                "path": HOME + "/project/skills/demo/SKILL.md"}]
        builtin = turn(20, text="/tools")
        builtin["builtin_slash_command"] = "tools"
        r, _ = compute([a, session("B", triggered), session("C", builtin)], home=HOME)
        reuse = r["M5"]["skill_and_script_reuse"]
        self.assertEqual(reuse["sessions"], 0)
        self.assertEqual(reuse["top"][0]["human_request_sessions"], 1)
        self.assertEqual(reuse["top"][0]["sessions"], 0)
        self.assertEqual(reuse["structured_activation_sources"], {"user": 1})
        self.assertEqual(r["M5"]["codify_to_reuse_conversion"]["no_read_in_visible_followup"], 1)

    def test_empty(self):
        raw, card = compute([], home=HOME)
        self.assertIsNone(raw["M2"]["steps_per_turn_p90"])
        self.assertEqual(raw["M5"]["codify_to_reuse_conversion"]["unique_paths"], 0)
        self.assertIsNone(card["使用规模"]["已记录的总 Token"])


if __name__ == "__main__":
    unittest.main()
