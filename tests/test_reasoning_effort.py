import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import BadRequestError

import ai_processor
from config import DEFAULTS, PROVIDER_OPENROUTER, config


def bad_request(message: str) -> BadRequestError:
    response = Mock(status_code=400)
    return BadRequestError(message, response=response, body={"message": message})


class OpenRouterReasoningTests(unittest.TestCase):
    def setUp(self):
        client = Mock()
        client.with_options.return_value = client
        self.create = client.chat.completions.create
        self.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Cleaned."))]
        )
        self.enterContext(patch.object(ai_processor, "_client", return_value=client))
        self.enterContext(patch.object(ai_processor, "cleanup_unavailable", False))
        self.enterContext(
            patch.object(ai_processor, "_openrouter_requires_reasoning", set())
        )
        self.enterContext(
            patch.object(
                config,
                "_data",
                dict(
                    DEFAULTS,
                    ai_provider=PROVIDER_OPENROUTER,
                    openrouter_model="test/model",
                ),
            )
        )

    def test_startup_retries_and_cleanup_reuses_model_default(self):
        self.create.side_effect = [
            bad_request(
                "Reasoning is mandatory for this endpoint and cannot be disabled."
            ),
            self.create.return_value,
            self.create.return_value,
        ]
        ai_processor.ping()
        first, retry = (
            call.kwargs["extra_body"] for call in self.create.call_args_list
        )
        self.assertEqual(first["reasoning"]["effort"], "none")
        self.assertNotIn("reasoning", retry)
        self.assertGreater(
            retry["max_completion_tokens"], first["max_completion_tokens"]
        )

        self.assertEqual(ai_processor.cleanup("raw"), "Cleaned.")
        self.assertEqual(self.create.call_count, 3)
        self.assertNotIn("reasoning", self.create.call_args.kwargs["extra_body"])
        self.assertEqual(config.reasoning_effort, "none")

    def test_unrelated_bad_request_is_not_retried(self):
        self.create.side_effect = bad_request("Invalid model ID")
        with self.assertRaisesRegex(ai_processor.AIError, "Invalid model ID"):
            ai_processor.ping()
        self.assertEqual(self.create.call_count, 1)
