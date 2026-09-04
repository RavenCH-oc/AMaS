"""B3 public-safe user feature metadata and renderer boundaries."""

from __future__ import annotations

import unittest

from services.command_metadata import HelpVisibility, records_with_visibility
from services.user_help.metadata import SAFE_USER_FEATURE_IDS, feature_ids
from services.user_help.renderer import (
    render_user_help_announcement,
    render_user_help_messages,
    user_feature_count,
    user_help_command_records,
)


class UserFeatureMetadataTests(unittest.TestCase):
    def test_safe_feature_coverage_is_exactly_the_fifteen_characterized_families(self) -> None:
        expected = {
            "name_triggered_invocation",
            "reply_to_bot",
            "ambient_context_loading",
            "current_message_image_understanding",
            "reply_image_attachment_loading",
            "ordinary_text_chat",
            "character_experience",
            "web_text_search",
            "image_research_search",
            "citations_source_synthesis",
            "durable_memory_context",
            "conversation_summarization",
            "prompt_context_budget",
            "self_resonance",
            "usage_quota_rate_limits",
        }

        self.assertSetEqual(set(SAFE_USER_FEATURE_IDS), expected)
        self.assertSetEqual(set(feature_ids()), expected)
        self.assertEqual(user_feature_count(), 15)

    def test_user_command_view_is_derived_only_from_shared_visibility_records(self) -> None:
        records = user_help_command_records()

        self.assertEqual(records, records_with_visibility(HelpVisibility.USER_HELP))
        self.assertSetEqual(
            {record.path for record in records},
            {"/help", "/ping", "/search", "/resonance", "/quota"},
        )
        self.assertTrue(all(record.user_help_summary for record in records))

    def test_renderers_keep_required_privacy_and_self_only_boundaries(self) -> None:
        rendered = "\n".join(
            render_user_help_messages()
            + render_user_help_messages(topic_value="chat")
            + render_user_help_messages(topic_value="images")
            + render_user_help_messages(topic_value="memory")
            + render_user_help_messages(topic_value="resonance")
            + render_user_help_messages(topic_value="limits-privacy")
            + (render_user_help_announcement(),)
        )

        for required in (
            "正式對話文字與摘要",
            "圖片位元組不會寫入正式對話記憶",
            "暫時資訊",
            "請重新上傳",
            "僅供自我查看",
            "其他人的共鳴",
            "其他使用者的使用量",
        ):
            self.assertIn(required, rendered)

    def test_public_renderers_exclude_private_operational_details(self) -> None:
        rendered = "\n".join(
            message
            for topic in (
                "getting-started",
                "commands",
                "chat",
                "images",
                "search",
                "memory",
                "resonance",
                "limits-privacy",
            )
            for message in render_user_help_messages(topic_value=topic)
        ).lower()

        for forbidden in (
            "provider",
            "model",
            "openai",
            "deepseek",
            "gpt premium",
            "handlers/",
            "services/",
            "data/",
            "api key",
            "trace_id",
        ):
            self.assertNotIn(forbidden, rendered)


if __name__ == "__main__":
    unittest.main()
