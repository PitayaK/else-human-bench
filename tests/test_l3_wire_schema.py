import unittest

from semantic.schemas import L3_RESPONSE_SCHEMA, L3_WIRE_RESPONSE_SCHEMA, hydrate_l3_response, validate_l3_output


class L3WireSchemaTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "candidate_id": "C1",
            "check_id": "D3-C1",
            "event_type": "delivery_or_release_gate",
            "target": "候选文档",
            "event_turn_indices": [2],
        }
        self.compact = {
            "candidate_id": "C1",
            "verdict": "BASIC",
            "actor_attribution": "human_selected_ai_proposal",
            "evidence_turns": [1, 2],
            "reason": "依据相关核验后授权发布",
        }

    def test_wire_schema_only_removes_candidate_metadata(self):
        wire = L3_WIRE_RESPONSE_SCHEMA["properties"]["checks"]["items"]
        canonical = L3_RESPONSE_SCHEMA["properties"]["checks"]["items"]
        removed = {"check_id", "event_type", "target"}
        self.assertEqual(set(wire["required"]), set(canonical["required"]) - removed)
        self.assertEqual(wire["properties"], {k: v for k, v in canonical["properties"].items() if k not in removed})
        self.assertFalse(wire["additionalProperties"])

    def test_hydration_uses_current_packet_and_keeps_legacy_rows(self):
        payload = {"checks": [self.compact]}
        first = hydrate_l3_response(payload, [self.candidate])
        self.assertEqual(validate_l3_output(first, [self.candidate], {1, 2}), [])
        self.assertEqual(hydrate_l3_response(first, [self.candidate]), first)

        other = {**self.candidate, "target": "另一候选"}
        second = hydrate_l3_response(payload, [other])
        self.assertEqual(second["checks"][0]["target"], "另一候选")
        self.assertTrue(validate_l3_output(second, [self.candidate], {1, 2}))
        self.assertNotIn("target", self.compact)
        first["checks"][0]["evidence_turns"].append(3)
        self.assertEqual(self.compact["evidence_turns"], [1, 2])

    def test_conflicts_missing_verdicts_and_out_of_context_evidence_still_fail(self):
        for row in (
            {**self.compact, "verdict": "EXCLUDED_MODEL_ONLY"},
            {**self.compact, "target": None},
            {**self.compact, "check_id": "D3-C3"},
            {**self.compact, "event_type": "revision_feedback"},
            {**self.compact, "candidate_id": "unknown"},
            {**self.compact, "candidate_id": []},
            {**self.compact, "evidence_turns": [3]},
            {k: v for k, v in self.compact.items() if k != "verdict"},
            None,
        ):
            with self.subTest(row=row):
                hydrated = hydrate_l3_response({"checks": [row]}, [self.candidate])
                if isinstance(row, dict):
                    self.assertEqual({k: hydrated["checks"][0][k] for k in row}, row)
                self.assertTrue(validate_l3_output(hydrated, [self.candidate], {1, 2, 3}))
        for payload in ({"checks": []}, {"checks": [self.compact] * 2}, {"checks": {}}, []):
            with self.subTest(payload=payload):
                hydrated = hydrate_l3_response(payload, [self.candidate])
                self.assertTrue(validate_l3_output(hydrated, [self.candidate], {1, 2}))

    def test_no_opportunity_also_requires_a_reason_and_model_only_requires_model_attribution(self):
        conditional = {**self.candidate, "check_id": "D3-C3"}
        for verdict, actor, reason, expected in (
            ("NO_OPPORTUNITY", "human_authored", None, False),
            ("NO_OPPORTUNITY", "human_authored", "无外溢风险", True),
            ("EXCLUDED_MODEL_ONLY", "human_authored", "助手自行核验", False),
            ("EXCLUDED_MODEL_ONLY", "model_only_uncredited", "助手自行核验", True),
        ):
            row = {**self.compact, "verdict": verdict, "actor_attribution": actor, "reason": reason}
            payload = hydrate_l3_response({"checks": [row]}, [conditional])
            self.assertEqual(not validate_l3_output(payload, [conditional], {1, 2}), expected)
