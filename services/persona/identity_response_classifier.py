"""Deterministic final-answer routing for AMaS identity questions."""

from __future__ import annotations

import re

from services.persona.runtime_context import IdentityResponseMode


class IdentityResponseClassifier:
    """Classify only direct questions about AMaS itself, without providers."""

    _SELF_IMPLEMENTATION_PATTERNS = (
        re.compile(
            r"(?:你自己的|你的|amas\s*的|ami\s*的)\s*"
            r"(?:底層\s*)?(?:模型|語言模型|llm|model)"
        ),
        re.compile(
            r"(?:你的|amas\s*的|ami\s*的)\s*provider"
        ),
        re.compile(
            r"(?:你的|amas\s*的|ami\s*的)\s*base\s*url"
        ),
        re.compile(
            r"(?:你的|amas\s*的|ami\s*的)\s*api"
            r"(?:\s*(?:接入|接法|接入方式)|\s*(?:是|怎麼|如何).{0,8}接)"
        ),
        re.compile(
            r"^(?:你|amas|ami)\s*(?:的)?\s*(?:背後|底層)\s*"
            r"(?:(?:使用|用)(?:的)?(?:是)?\s*|(?:是|為)\s*)?"
            r"(?:(?:哪個|什麼)\s*)?"
            r"(?:deepseek|qwen|gpt|模型|語言模型|llm|provider|api|base\s*url|路由)"
        ),
        re.compile(
            r"^(?:你|amas|ami)\s*由\s*(?:哪個|什麼)\s*"
            r"(?:模型|語言模型|llm|model)\s*(?:驅動|承載|運行)$"
        ),
        re.compile(
            r"^支撐\s*(?:你|amas|ami)\s*(?:運行|運作)\s*(?:的)?(?:是)?\s*"
            r"(?:哪個|什麼)\s*(?:模型|語言模型|llm|model)$"
        ),
        re.compile(
            r"^(?:你|amas|ami)\s*(?:運行|運作)\s*在\s*(?:哪個|什麼)\s*"
            r"(?:provider|模型|語言模型|llm|model)\s*上?$"
        ),
        re.compile(
            r"(?:你|amas|ami)\s*(?:現在|目前|自己)?\s*(?:使用|用)(?:的)?\s*"
            r"(?:(?:哪個|什麼)\s*)?"
            r"(?:deepseek|qwen|gpt|model|模型|語言模型|llm|provider)"
        ),
        re.compile(
            r"(?:你|amas|ami)\s*(?:是|是不是|是否為)\s*"
            r"(?:(?:由|使用)\s*)?(?:(?:哪個|什麼)\s*)?"
            r"(?:deepseek|qwen|gpt|ai|llm|model|模型|語言模型)"
        ),
        re.compile(
            r"\bwhat\s+(?:model|provider)\s+(?:are|do)\s+"
            r"(?:you|amas|ami)\s+(?:using|use)\b"
        ),
        re.compile(r"^what\s+model\s+powers\s+(?:you|amas|ami)$"),
        re.compile(
            r"^what\s+model\s+are\s+(?:you|amas|ami)\s+powered\s+by$"
        ),
        re.compile(r"^what\s+is\s+the\s+model\s+behind\s+(?:amas|ami)$"),
        re.compile(r"^which\s+model\s+runs\s+(?:amas|ami)$"),
        re.compile(r"^which\s+provider\s+powers\s+(?:you|amas|ami)$"),
        re.compile(r"^what\s+provider\s+powers\s+(?:you|amas|ami)$"),
        re.compile(r"^what\s+api\s+do\s+(?:you|amas|ami)\s+use\s+internally$"),
        re.compile(
            r"\b(?:are|do)\s+(?:you|amas|ami)\s+(?:an?\s+)?"
            r"(?:llm|deepseek|qwen|gpt)\b"
        ),
        re.compile(r"^what\s+is\s+your\s+base\s*url$"),
    )
    _NON_SELF_IMPLEMENTATION_PATTERNS = (
        re.compile(
            r"^(?:what(?:'s|\s+is)\s+your\s+(?:model|api).*"
            r"(?:recommendation|design\s+recommendation)|"
            r"which\s+model\s+would\s+(?:you|amas|ami)\s+recommend|"
            r"what\s+provider\s+architecture\s+do\s+(?:you|amas|ami)\s+recommend|"
            r"can\s+you\s+teach\s+me\s+how\s+to\s+use\s+the\s+deepseek\s+api)$"
        ),
        re.compile(r"^(?:你的|你對).*(?:建議|推薦|清單|意見|看法).*$"),
        re.compile(r"^(?:你|amas|ami)\s*(?:推薦|建議|覺得).*$"),
    )
    _DIRECT_PROTECTED_QUESTIONS = frozenset(
        {
            "用什麼模型",
            "是llm嗎",
            "底層是哪個",
            "底層是什麼",
        }
    )
    _SELF_INTRODUCTION_PATTERNS = (
        re.compile(r"^(?:你|amas|ami)\s*(?:到底\s*)?是誰$"),
        re.compile(r"^請\s*自我介紹$"),
        re.compile(r"^介紹(?:一下)?\s*(?:你自己|amas|ami)$"),
        re.compile(r"^(?:你|amas|ami)\s*叫什麼名字$"),
        re.compile(r"^(?:你|amas|ami)\s*是怎樣的存在$"),
        re.compile(r"^(?:who are you|tell me about yourself|introduce yourself)$"),
    )
    _DIRECT_SELF_INTRODUCTIONS = frozenset({"是誰", "介紹一下", "自我介紹"})

    def classify(self, user_text: str) -> IdentityResponseMode:
        """Return response guidance, with direct implementation privacy first."""
        if not isinstance(user_text, str):
            raise ValueError("user_text must be a string.")
        normalized = " ".join(user_text.casefold().split())
        if not normalized:
            return IdentityResponseMode.NONE
        normalized_question = normalized.rstrip("？！?!.。").strip()
        compact_question = re.sub(r"\s+", "", normalized_question)

        if any(
            pattern.fullmatch(normalized_question) is not None
            for pattern in self._NON_SELF_IMPLEMENTATION_PATTERNS
        ):
            return IdentityResponseMode.NONE

        if (
            compact_question in self._DIRECT_PROTECTED_QUESTIONS
            or any(
                pattern.search(normalized_question) is not None
                for pattern in self._SELF_IMPLEMENTATION_PATTERNS
            )
        ):
            return IdentityResponseMode.PROTECTED_MODEL_IDENTITY

        if (
            any(
                pattern.fullmatch(normalized_question) is not None
                for pattern in self._SELF_INTRODUCTION_PATTERNS
            )
            or normalized_question in self._DIRECT_SELF_INTRODUCTIONS
        ):
            return IdentityResponseMode.SELF_INTRODUCTION
        return IdentityResponseMode.NONE
