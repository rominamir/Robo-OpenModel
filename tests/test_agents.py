import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wsp.agents import Agent


class AgentContractTests(unittest.TestCase):
    def agent(self, **kw):
        return Agent({"model": "updated", "base_url": "http://127.0.0.1:19000/v1", "max_tokens": 16, **kw})

    def test_updated_adapter_root_must_match_not_only_model_name(self):
        agent = self.agent()
        with patch.object(agent, "_request", return_value={"data": [{"id": "updated", "root": "/wrong/adapter"}]}):
            with self.assertRaisesRegex(ValueError, "adapter root"):
                agent.available(expected_root="/actual/adapter")
        with patch.object(agent, "_request", return_value={"data": [{"id": "updated", "root": "/actual/adapter"}]}):
            self.assertEqual(agent.available(expected_root="/actual/adapter")["root"], "/actual/adapter")

    def test_missing_model_is_not_accepted(self):
        agent = self.agent()
        with patch.object(agent, "_request", return_value={"data": [{"id": "base"}]}):
            with self.assertRaisesRegex(ValueError, "not served"):
                agent.available()

    def test_extra_parameters_cannot_override_identity_messages_or_budget(self):
        agent = self.agent(extra_body={"model": "wrong", "messages": [], "seed": 99, "max_tokens": 100000})
        response = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}', "reasoning_content": "not exported"}}],
                    "usage": {"total_tokens": 12}}
        with patch.object(agent, "_request", return_value=response) as request:
            action, messages = agent.respond("system", {"observation": "x"}, 7)
            payload = request.call_args.args[1]
        self.assertEqual(payload["model"], "updated")
        self.assertEqual(payload["seed"], 7)
        self.assertEqual(payload["max_tokens"], 16)
        self.assertEqual(len(payload["messages"]), 2)
        self.assertTrue(action["ok"])
        self.assertNotIn("reasoning_content", json.dumps(messages))
        self.assertNotIn("not exported", json.dumps(messages))
        self.assertEqual(agent.tokens, 12)

    def test_unknown_usage_is_not_recorded_as_known_zero(self):
        agent = self.agent()
        with patch.object(agent, "_request", return_value={"choices": [{"finish_reason": "stop", "message": {"content": '{}'}}]}):
            agent.respond("system", {}, 0)
        self.assertEqual(agent.usage_unknown, 1)

    def test_truncated_or_nonobject_response_is_rejected(self):
        for finish, content in (("length", '{}'), ("stop", '[]')):
            agent = self.agent()
            with patch.object(agent, "_request", return_value={"choices": [{"finish_reason": finish, "message": {"content": content}}]}):
                with self.assertRaises(ValueError):
                    agent.respond("system", {}, 0)


if __name__ == "__main__":
    unittest.main()
