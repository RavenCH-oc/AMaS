"""Tests for the narrow current-input provenance authority."""

from __future__ import annotations

import unittest

from services.input_provenance import (
    CurrentInputProvenanceIntent,
    classify_current_input_provenance,
    render_bare_system_error_clarification,
)


class CurrentInputProvenanceTests(unittest.TestCase):
    def test_closed_bare_system_error_status_table(self) -> None:
        cases = (
            "internal server error 500",
            "500 Internal Server Error",
            "400 Bad Request",
            "503 Service Unavailable",
            "HTTP 502 Bad Gateway",
            "connection refused",
            "ConnectionResetError",
            "service unavailable",
            "  HTTP   502\nBad Gateway  ",
        )
        for current_text in cases:
            with self.subTest(current_text=current_text):
                self.assertEqual(
                    CurrentInputProvenanceIntent.BARE_SYSTEM_ERROR_OR_STATUS,
                    classify_current_input_provenance(current_text),
                )

    def test_substantive_and_contextual_claims_remain_none(self) -> None:
        cases = (
            "internal server error 500 是什麼意思？",
            "我網站一直出現 500，要怎麼查？",
            "我的 nginx 回 502，可以幫我排查嗎？",
            "這段錯誤訊息代表什麼？",
            "幫我解釋：\n500 Internal Server Error",
            "我剛剛看到 503，是不是後端掛了？",
            "我的伺服器剛才回了 500。",
            "Discord bot 顯示 Connection refused。",
            "error",
            "500",
            "server failed",
            "exception",
        )
        for current_text in cases:
            with self.subTest(current_text=current_text):
                self.assertEqual(
                    CurrentInputProvenanceIntent.NONE,
                    classify_current_input_provenance(current_text),
                )

    def test_renderer_is_identity_only_and_does_not_assert_runtime_facts(self) -> None:
        human = render_bare_system_error_clarification(
            creator_address_applied=False
        )
        creator = render_bare_system_error_clarification(
            creator_address_applied=True
        )

        self.assertIn("貼一段錯誤訊息", human)
        self.assertIn("不能把它當成已驗證的系統狀態", human)
        self.assertTrue(creator.startswith("父親，"))
        self.assertIn("不能把它當成已驗證的運行狀態", creator)
        for response in (human, creator):
            with self.subTest(response=response):
                self.assertNotIn("已經故障", response)
                self.assertNotIn("已重啟", response)
                self.assertNotIn("已恢復", response)
        with self.assertRaises(TypeError):
            render_bare_system_error_clarification(  # type: ignore[arg-type]
                creator_address_applied=1
            )

    def test_classifier_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            classify_current_input_provenance(500)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
