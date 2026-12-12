"""Synthetic evidence, not a keyword-based grader for D5-C1."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from semantic.context_builder import build_session_view
from semantic.l2_segmenter import L2_SYSTEM_PROMPT, _attach_episode_metadata, _render_window_prompt
from semantic.l3_judge import L3_SYSTEM_PROMPT, _render_episode_prompt
from semantic.llm_client import LLMBackend, LLMCallResult
from semantic.pipeline import evaluate_snapshot
from semantic.repeated_inputs import d5_cue_keys, index_repeated_inputs
from metrics.assets import prior_references
from semantic.subagent_bridge import _worker_guide, export_l2_shards, import_l2_and_export_l3
from tests.semantic_fixtures import scripted_checks


METHOD = "逐条核对数字，附上出处，冲突项单列待查。"
MARKER = "[PRIOR_INPUT_MATCH"


def case(sid, minute, text=METHOD, file=None):
    ts = f"2026-09-12T00:{minute:02d}:00Z"
    return {"client": "fixture", "session_id": sid, "started_at": ts, "turns": [
        {"event_id": "event-" + sid, "timestamp": ts, "user_text": text, "steps": [],
         "attached_files": [file] if file else []}]}


def arc():
    return {"stage": "S2", "u_start": 1, "u_end": 1, "is_sim": False, "goal_summary": "核对",
            "events": [{"event_type": "method_reuse_opportunity", "target": "核对数字",
                        "turn_indices": [1], "evidence_note": "新批次使用同一核对规则"}]}


class Capture(LLMBackend):
    backend_name = "fiction"
    model_id = "fiction"

    def __init__(self):
        self.prompts = []

    def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
        self.prompts.append(user_prompt)
        reply = {"episodes": [arc()]} if schema_name == "l2_segmentation" else scripted_checks(user_prompt)
        return LLMCallResult(reply, self.backend_name, self.model_id, 1)


class RepeatedInputs(unittest.TestCase):
    def test_both_tracks_get_the_same_clue_for_an_unsampled_prior_input(self):
        old = case("older-session", 1, file="/hidden/earlier-batch.md")
        new = case("new", 2, file="本月独立第二批.md")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "snap"
            snap.mkdir()
            (snap / "canonical_sessions.jsonl").write_text("\n".join(map(json.dumps, (new, old))))
            backend = Capture()
            bundle = evaluate_snapshot(snap, root / "cli", backend, session_ids={"new"})
            self.assertEqual(bundle["score_report"]["checks"]["D5-C1"]["basic"], 1)
            self.assertEqual(len(backend.prompts), 2)

            gui = root / "gui"
            l2 = export_l2_shards(snap, gui, judge_model="fiction", session_ids={"new"})
            sh, = l2["shards"]
            item, = json.loads(Path(sh["input_path"]).read_text())["items"]
            Path(sh["output_path"]).write_text(json.dumps(
                {"binding": sh["binding"], "results": {item["item_id"]: {"episodes": [arc()]}}}))
            l3 = import_l2_and_export_l3(snap, gui, judge_model="fiction")
            group, = json.loads(Path(l3["shards"][0]["input_path"]).read_text())["items"]
            self.assertEqual([item["prompt"], group["prompt"]], backend.prompts)
            for prompt in backend.prompts:
                self.assertIn("全文相同，附件引用不同", prompt)
                self.assertIn("本月独立第二批", prompt)
                self.assertNotIn("older-session", prompt)
                self.assertNotIn("earlier-batch", prompt)

    def test_prior_text_is_never_exported_or_used_as_a_verdict(self):
        for text, label in ((METHOD + "\n{}", "首行"), ("{}\n" + METHOD, "末行")):
            old = case("before", 1, text.format("earlier-material"))
            new = case("now", 2, text.format("new-material"))
            view = build_session_view([new, old], new)
            self.assertIn(label, view.turns[0].prior_input_match)
            self.assertNotIn("earlier-material", _render_window_prompt(view, view.turns))
            no_event, = _attach_episode_metadata(view, [{**arc(), "events": []}])
            self.assertEqual(no_event["candidate_checks"], [])
            chosen, = _attach_episode_metadata(view, [arc()])
            prompt, _ = _render_episode_prompt(view, chosen, chosen["candidate_checks"])
            self.assertIn(MARKER, prompt)
            self.assertNotIn("earlier-material", prompt)
            other = {**chosen["candidate_checks"][0], "check_id": "D4-C1", "event_type": "decision_fork"}
            self.assertNotIn(MARKER, _render_episode_prompt(view, chosen, [other])[0])

    def test_timestamp_and_context_boundaries(self):
        src = case("old", 5, file="one")
        for when in (4, 5):
            new = case("current", when, file="two")
            self.assertNotIn(("fixture", "current", 1), index_repeated_inputs([src, new]))
        new = case("new", 6, file="two")
        new["turns"][0]["submitted_at"] = "2026-09-12T00:04:00Z"
        self.assertNotIn(("fixture", "new", 1), index_repeated_inputs([src, new]))
        del new["turns"][0]["submitted_at"]
        new["turns"].insert(0, case("opening", 4, "看一下库存。")["turns"][0])
        sessions = [src, new]
        idx = index_repeated_inputs(sessions)
        self.assertEqual(idx["fixture", "new", 2].session_key, ("fixture", "old"))
        self.assertNotIn(("fixture", "old", 1), idx)
        view = build_session_view(sessions, new)
        self.assertNotIn(MARKER, _render_window_prompt(view, view.turns[:1]))
        self.assertNotIn(MARKER, _render_episode_prompt(view, {**arc(), "ep_uid": "demo"},
                                                     [{"event_turn_indices": [1], "check_id": "D5-C1"}])[0])

    def test_no_echo_on_identical_retries_untrusted_sources_or_mismatched_identity(self):
        src = case("old", 1, file="one")
        dst = case("new", 2, file="two")
        self.assertFalse(index_repeated_inputs([src, case("new", 2, file="one")]))
        self.assertFalse(index_repeated_inputs([src, case("new", 2, text="另一个指令", file="two")]))
        self.assertFalse(index_repeated_inputs([{**src, "turns": src["turns"] + dst["turns"]}]))
        for fields in ({"account_id": "someone"}, {"client": "other"}, {"ownership_status": "unverified"},
                       {"is_system_noise": True}, {"text_observed": False}, {"headless_exec": True}):
            self.assertFalse(index_repeated_inputs([{**src, **fields}, dst]), fields)
        for fields in ({"possible_text_sources": [{"type": "upstream"}]}, {"actor": "agent"},
                       {"timestamp": None}, {"timestamp": "2026-09-12T00:01:00"},
                       {"delegated_predecessor": {"actor": "agent"}}, {"auto_injected": True},
                       {"user_text_status": "source_truncated"}, {"text_observed": False},
                       {"user_text_status": "metadata_only"}, {"event_id": "event-new"}):
            self.assertFalse(index_repeated_inputs([{**src, "turns": [{**src["turns"][0], **fields}]}, dst]), fields)

    def test_cli_and_gui_preserve_manual_method_and_retry_boundaries(self):
        for stage, prompt, start, end in (
            ("l2", L2_SYSTEM_PROMPT, "   - method_reuse_opportunity", "   - cross_session_handoff"),
            ("l3", L3_SYSTEM_PROMPT, "- **D5-C1（", "- **D5-C2（"),
        ):
            def block(text):
                return text[text.index(start):text.index(end)].strip()
            self.assertEqual(block(prompt), block(_worker_guide(stage)))
            for phrase in ("手动重输与调用模板等价", "同一任务重试", "PRIOR_INPUT_MATCH"):
                self.assertIn(phrase, block(prompt))

    def test_same_method_may_move_but_previous_material_never_travels(self):
        src = case("old", 1, METHOD + "\n第一批")
        dst = case("new", 2, "第二批\n" + METHOD + "\n另一份材料")
        sessions = [src, dst]
        view = build_session_view(sessions, dst)
        prompt = _render_window_prompt(view, view.turns)
        self.assertIn("第2行相同", prompt)
        self.assertNotIn("第一批", prompt)
        self.assertFalse(index_repeated_inputs([src, case("new", 2, "第一批\n" + METHOD)]))
        quoted = case("new", 2, "请翻译\n```\n" + METHOD + "\n```")
        self.assertFalse(index_repeated_inputs([src, quoted]))
        quoted["turns"][0]["user_text"] += "\n" + METHOD + "\n第九批"
        self.assertIn("第5行相同", index_repeated_inputs([src, quoted])["fixture","new",1].description)

    def test_weak_handoffs_and_explicit_reuse_are_sampling_clues_only(self):
        for text in ("接上次的", "接上个会话把工作做完", "继续上次的。", "Continue where we left off.",
                     "Pick up the previous chat.", "$blue-check 复查这批", "请使用 `templates/check.md` 复核"):
            row = {**case("target", 1, text), "workspace_path": "/fiction"}
            self.assertEqual(d5_cue_keys([row], {}, {}), {"fixture:target"}, text)
            view = build_session_view([row], row)
            ep, = _attach_episode_metadata(view, [{**arc(), "events": []}])
            self.assertEqual(ep["candidate_checks"], [])
        for text in ("> 继续上次的", "上个会话限流，继续上次的。", "翻译“接上次的”", "/help",
                     "```\n继续上次的\n```"):
            self.assertFalse(d5_cue_keys([case("target", 1, text)], {}, {}), text)

    def test_reference_at_sentence_end_does_not_match_filename(self):
        previous = [{"session_id": "fixture-prior"}]
        for text in ("Resume session fixture-prior. The scope is fixed.", "Resume session fixture-prior."):
            self.assertIn("prior_session_id", prior_references({"user_text": text}, previous))
        for text in ("read fixture-prior.json", "read abc/fixture-prior.", "see fixture-prior-extra"):
            self.assertFalse(prior_references({"user_text": text}, previous))
