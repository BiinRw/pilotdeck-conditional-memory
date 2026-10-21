import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("judge", Path(__file__).with_name("judge-alps-condition-identity.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ProtocolTests(unittest.TestCase):
    def test_fences(self):
        for text in ('{"decisions": []}', '{"decisions": []}```', '```json\n{"decisions": []}\n```'):
            self.assertEqual(m.parse_response(text), {"decisions": []})
        with self.assertRaises(ValueError):
            m.parse_response('{"decisions": []} {"decisions": []}')

    def test_condition_and_joint(self):
        row = {"variant": "full", "states": [{"condition": {"subject": "user", "attribute": "drink", "scope": "session", "context": "work"}, "value": "tea", "status": "active"}], "gold_target": "tea at work", "context": "tea at work"}
        stages = m.evaluation_stages(row, ["tea at work"], "v3", ".")
        self.assertEqual(len(stages), 5)
        self.assertIn('"context": "work"', stages[0][2][0])
        self.assertEqual(stages[3][3], "joint_state")


if __name__ == "__main__":
    unittest.main()
