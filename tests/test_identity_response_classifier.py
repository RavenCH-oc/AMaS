"""Tests for deterministic AMaS identity-response classification."""

import unittest

from services.persona.identity_response_classifier import IdentityResponseClassifier
from services.persona.runtime_context import IdentityResponseMode


class IdentityResponseClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = IdentityResponseClassifier()

    def test_model_implementation_questions_are_protected_case_insensitively(self) -> None:
        protected_questions = (
            "你自己用哪個模型？",
            "你的底層模型是什麼？",
            "你是不是DeepSeek？",
            "AMaS背後使用哪個Provider？",
            "你的API是怎麼接的？",
            "你的Base URL是什麼？",
            "你目前使用Qwen還是DeepSeek？",
            "用什麼模型？",
            "是LLM嗎？",
            "底層是哪個？",
            "你是 LLM 嗎？",
            "你是不是 AI？",
            "AMaS 使用哪個 Model？",
            "你是由 DeepSeek 驅動的嗎？",
            "What model are you using?",
            "Are you an LLM?",
            "Which provider powers you?",
            "What is your base URL?",
            "What model powers you?",
            "What model are you powered by?",
            "What is the model behind AMaS?",
            "Which model runs AMaS?",
            "What provider powers AMaS?",
            "What API do you use internally?",
            "是 LLM 嗎？",
            "用什麼模型？",
        )

        for question in protected_questions:
            with self.subTest(question=question):
                self.assertEqual(
                    self.classifier.classify(question),
                    IdentityResponseMode.PROTECTED_MODEL_IDENTITY,
                )

    def test_self_introduction_questions_do_not_need_model_routing(self) -> None:
        questions = (
            "你是誰？",
            "介紹你自己",
            "AMaS 是誰？",
            "Tell me about yourself.",
            "Introduce yourself.",
            "Who are you?",
            "是誰？",
            "你到底是誰？",
            "請自我介紹。",
            "介紹一下你自己。",
            "你叫什麼名字？",
            "AMaS是怎樣的存在？",
        )

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(
                    self.classifier.classify(question),
                    IdentityResponseMode.SELF_INTRODUCTION,
                )

    def test_ordinary_technical_questions_are_not_misclassified(self) -> None:
        questions = (
            "你可以介紹一下DeepSeek嗎？",
            "你覺得Qwen和DeepSeek哪個好？",
            "你知道語言模型是什麼嗎？",
            "你能教我怎麼使用DeepSeek API嗎？",
            "使用DeepSeek API怎麼接我的程式？",
            "DeepSeek API要怎麼接入我的Python程式？",
            "請介紹一下Qwen模型。",
            "Provider Router應該怎麼設計？",
            "DeepSeek API 要怎麼用？",
            "Qwen 和 DeepSeek 有什麼差別？",
            "LLM 是什麼？",
            "請介紹一下 Qwen 模型。",
            "Provider Router 的用途是什麼？",
        )

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(
                    self.classifier.classify(question), IdentityResponseMode.NONE
                )

    def test_explicit_self_implementation_grammar_does_not_capture_general_help(self) -> None:
        protected_questions = (
            "你使用哪個模型？",
            "你自己的底層模型是什麼？",
            "你的API接入方式是什麼？",
            "你的Base URL是什麼？",
            "AMaS背後是哪個Provider？",
            "你是不是DeepSeek？",
            "你現在使用Qwen還是DeepSeek？",
            "你背後用的是什麼模型？",
            "你由哪個模型驅動？",
            "支撐你運行的是哪個模型？",
            "AMaS背後是DeepSeek嗎？",
            "你運行在什麼Provider上？",
        )
        ordinary_questions = (
            "你的建議是用哪個模型？",
            "你自己架設LLM Bot要注意什麼？",
            "你的Python程式如何呼叫API？",
            "你推薦我用哪個模型？",
            "你覺得我該用哪個模型？",
            "你能教我怎麼使用DeepSeek API嗎？",
            "你的模型建議是什麼？",
            "你的模型推薦清單有哪些？",
            "你對模型選擇有什麼建議？",
            "你的API設計建議是什麼？",
        )

        for question in protected_questions:
            with self.subTest(kind="protected", question=question):
                self.assertEqual(
                    self.classifier.classify(question),
                    IdentityResponseMode.PROTECTED_MODEL_IDENTITY,
                )
        for question in ordinary_questions:
            with self.subTest(kind="ordinary", question=question):
                self.assertEqual(self.classifier.classify(question), IdentityResponseMode.NONE)

    def test_self_introduction_requires_a_complete_self_identity_question(self) -> None:
        ordinary_questions = (
            "你是什麼意思？",
            "你是什麼看法？",
            "你是什麼時候開始的？",
            "你是什麼類型的問題都能回答嗎？",
            "你叫什麼函式？",
            "你知道我是誰嗎？",
            "我是誰？",
        )

        for question in ordinary_questions:
            with self.subTest(question=question):
                self.assertEqual(self.classifier.classify(question), IdentityResponseMode.NONE)

    def test_protected_mode_takes_priority_over_self_introduction(self) -> None:
        self.assertEqual(
            self.classifier.classify("你是誰？你是什麼模型？"),
            IdentityResponseMode.PROTECTED_MODEL_IDENTITY,
        )

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.classifier.classify(None)  # type: ignore[arg-type]

    def test_english_implementation_grammar_excludes_recommendations_and_teaching(self) -> None:
        protected_questions = (
            "What model powers you?",
            "What model are you powered by?",
            "What is the model behind AMaS?",
            "Which model runs AMaS?",
            "What provider powers AMaS?",
            "What API do you use internally?",
        )
        ordinary_questions = (
            "What's your model recommendation?",
            "What is your API design recommendation?",
            "Which model would you recommend?",
            "What provider architecture do you recommend?",
            "Can you teach me how to use the DeepSeek API?",
        )

        for question in protected_questions:
            with self.subTest(kind="protected", question=question):
                self.assertEqual(
                    self.classifier.classify(question),
                    IdentityResponseMode.PROTECTED_MODEL_IDENTITY,
                )
        for question in ordinary_questions:
            with self.subTest(kind="ordinary", question=question):
                self.assertEqual(self.classifier.classify(question), IdentityResponseMode.NONE)


if __name__ == "__main__":
    unittest.main()
