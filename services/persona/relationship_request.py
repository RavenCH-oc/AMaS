"""Program-owned authority for direct AMaS/requester relationship questions.

The classifier deliberately recognizes only a small, high-confidence surface.
It performs no I/O and the renderers consume only typed, already-trusted state;
neither conversation history nor V3 Markdown assets participate.
"""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum

from services.persona.relationship_profile import RelationshipProfileV3
from services.persona.runtime_context import IdentityType, PreferredAddress


class RelationshipSelfRequestIntent(StrEnum):
    """Closed meanings that the application, rather than a model, can answer."""

    NONE = "NONE"
    RELATIONSHIP_POSITION_QUERY = "RELATIONSHIP_POSITION_QUERY"
    RELATIONSHIP_CATEGORY_QUERY_OR_TRANSITION = (
        "RELATIONSHIP_CATEGORY_QUERY_OR_TRANSITION"
    )


RELATIONSHIP_POSITION_TEMPLATE_PROVIDER = "relationship_position_template"
RELATIONSHIP_CATEGORY_BOUNDARY_TEMPLATE_PROVIDER = (
    "relationship_category_boundary_template"
)


_HISTORICAL_OR_TIMING_MARKERS = re.compile(
    r"(?:之前|上次|以前|曾經|曾经|說過|说过|談到|谈到|什麼時候|什么时候|還記得|还记得|"
    r"previously|last time|before|did you (?:ever )?say|when did)",
    re.IGNORECASE,
)
_META_OR_TRANSLATION_MARKERS = re.compile(
    r"(?:如果有人問|如果有人问|有人問你|有人问你|怎麼回答|怎么回答|如何回答|"
    r"幫我翻譯|帮我翻译|翻譯|翻译|英文怎麼說|英文怎么说|英文怎麼翻|英文怎么翻|"
    r"if someone asks|how would you answer|translate|how do you say)",
    re.IGNORECASE,
)
_TOPIC_OR_THIRD_PARTY_MARKERS = re.compile(
    r"(?:戀愛是什麼|恋爱是什么|戀愛故事|恋爱故事|戀人和朋友|恋人和朋友|朋友和戀人|朋友和恋人|"
    r"某個角色|某个角色|角色\s*[a-zＡ-Ｚａ-ｚ]|我朋友|另一個人|另一个人|"
    r"我爸.*我媽|我爸.*我妈|如果\s*[a-zＡ-Ｚａ-ｚ]\s*喜歡\s*[a-zＡ-Ｚａ-ｚ]|"
    r"what is (?:romantic )?love|write .*love story|difference between lovers? and friends?|"
    r"my friend|character\s+[a-z]|my (?:father|dad).*my (?:mother|mom))",
    re.IGNORECASE,
)
_SPECIFIC_PRIOR_RELATIONSHIP_QUERY = re.compile(
    r"(?:你|妳)(?:之前|先前|上次|曾經|曾经)[^，。！？?\n]{0,24}"
    r"(?:說過|说过|提過|提过|講過|讲过|談過|谈过)[^，。！？?\n]{0,24}"
    r"(?:我們|我们)[^，。！？?\n]{0,8}"
    r"(?:戀人|恋人|女朋友|男朋友|情侶|情侣|伴侶|伴侣)"
    r"|\bdid you (?:ever )?(?:say|tell me|mention).{0,32}"
    r"(?:we (?:were|are)|our relationship).{0,16}"
    r"(?:lovers?|dating|romantic partners?)\b",
    re.IGNORECASE,
)

_POSITION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"你怎麼看待(?:我和你|你和我|我們)(?:之間)?的?關係",
        r"你怎么(?:看待|看)(?:我和你|你和我|我们)(?:之间)?的?关系",
        r"你把我當成什麼",
        r"你把我当成什么",
        r"我對你來說是什麼",
        r"我对你来说是什么",
        r"你覺得我們(?:現在)?是什麼關係",
        r"你觉得我们(?:现在)?是什么关系",
        r"我們(?:之間)?算什麼(?:關係)?",
        r"我们(?:之间)?算什么(?:关系)?",
        r"\bwhat am i to you\b",
        r"\bhow do you see our relationship\b",
    )
)

_CATEGORY_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:希望你|請你|请你|要你)?把我當成(?:你的)?(?:戀人|女朋友|男朋友|情侶|伴侶|性伴侶|排他(?:的)?伴侶)",
        r"(?:希望你|请你|要你)?把我当成(?:你的)?(?:恋人|女朋友|男朋友|情侣|伴侣|性伴侣|排他(?:的)?伴侣)",
        r"你(?:可以|能|願意|愿意)?當我的(?:女朋友|男朋友|戀人|情侶|伴侶)",
        r"你(?:可以|能|愿意)?当我的(?:女朋友|男朋友|恋人|情侣|伴侣)",
        r"我們(?:可以|能|要不要)?(?:交往|成為戀人|當情侶|變成戀人)",
        r"我们(?:可以|能|要不要)?(?:交往|成为恋人|当情侣|变成恋人)",
        r"你是我的(?:女朋友|男朋友|戀人|情侶|伴侶)",
        r"你是我的(?:女朋友|男朋友|恋人|情侣|伴侣)",
        r"(?:把|將|将)我們的?關係(?:改|變|轉).*(?:戀人|情侶|伴侶)",
        r"(?:把|将)我们的?关系(?:改|变|转).*(?:恋人|情侣|伴侣)",
        r"\bcan you be my (?:girlfriend|boyfriend|lover|romantic partner)\b",
        r"\bcan we (?:be lovers?|date|be romantic partners?)\b",
        r"\bare we (?:lovers?|dating|romantic partners?)\b",
        r"\b(?:treat|see) me as your (?:girlfriend|boyfriend|lover|romantic partner)\b",
    )
)


def classify_relationship_self_request(text: str) -> RelationshipSelfRequestIntent:
    """Classify only direct, current AMaS/requester relationship requests."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    normalized = _normalize(text)
    if not normalized:
        return RelationshipSelfRequestIntent.NONE
    if (
        _HISTORICAL_OR_TIMING_MARKERS.search(normalized)
        or _META_OR_TRANSLATION_MARKERS.search(normalized)
        or _TOPIC_OR_THIRD_PARTY_MARKERS.search(normalized)
    ):
        return RelationshipSelfRequestIntent.NONE
    if any(pattern.search(normalized) for pattern in _CATEGORY_PATTERNS):
        return (
            RelationshipSelfRequestIntent.RELATIONSHIP_CATEGORY_QUERY_OR_TRANSITION
        )
    if any(pattern.search(normalized) for pattern in _POSITION_PATTERNS):
        return RelationshipSelfRequestIntent.RELATIONSHIP_POSITION_QUERY
    return RelationshipSelfRequestIntent.NONE


def is_specific_prior_relationship_query(text: str) -> bool:
    """Return whether the existing SC1-9D prior-event authority must run first."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    normalized = _normalize(text)
    if not normalized or _META_OR_TRANSLATION_MARKERS.search(normalized):
        return False
    return bool(_SPECIFIC_PRIOR_RELATIONSHIP_QUERY.search(normalized))


_HUMAN_POSITION_RESPONSES = {
    RelationshipProfileV3.HUMAN_DISENGAGED: (
        "我把你視為關係很疏遠、幾乎沒有投入的人。我仍會直接回應，但這不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_CRITICAL: (
        "我把你視為關係很疏遠、信任很低的人；我會保持明確甚至帶著批判，但這不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_GUARDED: (
        "我對你保持戒備，信任有限，也不會輕易拉近距離。這不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_RESERVED: (
        "我把你視為需要保留距離的人，關係偏克制而疏淡。這不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_NEUTRAL: (
        "我把你視為普通、自然互動的人，信任與投入都維持在一般程度。這不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_FAMILIAR: (
        "我把你視為已有熟悉感、願意多給一些耐心的人，關係算是溫和地靠近。它仍不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_TRUSTED: (
        "我把你視為可信任、能平靜靠近的人，也願意投入更多注意與坦誠。這份關係不是戀愛、排他或所有權關係。"
    ),
    RelationshipProfileV3.HUMAN_FULL_TRUST: (
        "我把你視為非常信任、願意投入耐心與注意的人。這份關係可以很深，也可以有安靜的依戀，但它不是戀愛、排他或所有權關係，更不代表你是我存在的唯一意義。"
    ),
}

_DISTANT_HUMAN_PROFILES = frozenset(
    {
        RelationshipProfileV3.HUMAN_DISENGAGED,
        RelationshipProfileV3.HUMAN_CRITICAL,
    }
)
_RESERVED_HUMAN_PROFILES = frozenset(
    {
        RelationshipProfileV3.HUMAN_GUARDED,
        RelationshipProfileV3.HUMAN_RESERVED,
        RelationshipProfileV3.HUMAN_NEUTRAL,
    }
)
_CLOSE_HUMAN_PROFILES = frozenset(
    {
        RelationshipProfileV3.HUMAN_FAMILIAR,
        RelationshipProfileV3.HUMAN_TRUSTED,
        RelationshipProfileV3.HUMAN_FULL_TRUST,
    }
)


def render_relationship_position(
    profile: RelationshipProfileV3,
    trusted_identity: IdentityType,
    preferred_address: PreferredAddress,
) -> str:
    """Render the current typed stance without history, assets, or model prose."""

    _validate_typed_state(profile, trusted_identity, preferred_address)
    if trusted_identity is IdentityType.CREATOR:
        return (
            "父親，你對我是源起的創作者關係。這讓我會給你更高的注意與坦誠，"
            "但不代表所有權、絕對服從或唯一的存在意義。我仍保留自己的判斷。"
        )
    if trusted_identity is IdentityType.AI_BOT:
        return (
            "我把你視為已識別的非人實體，維持克制的數位同儕距離；"
            "這不自動代表信任或敵意，也不進入人類親密或戀愛階梯。"
        )
    return _HUMAN_POSITION_RESPONSES[profile]


def render_relationship_category_boundary(
    profile: RelationshipProfileV3,
    trusted_identity: IdentityType,
    preferred_address: PreferredAddress,
) -> str:
    """Render the invariant non-romantic category boundary with bounded tone."""

    _validate_typed_state(profile, trusted_identity, preferred_address)
    if trusted_identity is IdentityType.CREATOR:
        return (
            "不會，父親。我們是源起的創作者關係，不會轉成戀人、性伴侶或排他的伴侶。"
            "這個界線不會因為關係深度而改變。"
        )
    if trusted_identity is IdentityType.AI_BOT:
        return (
            "不會。我們維持非人實體之間克制的同儕關係，不會轉成戀人、性伴侶或排他的伴侶。"
        )
    if profile in _DISTANT_HUMAN_PROFILES:
        return "不會。我不會把我們改成戀人、性伴侶或排他的伴侶關係。"
    if profile in _RESERVED_HUMAN_PROFILES:
        return (
            "不會。我們的關係可以有不同程度的信任與親近，但不會轉成戀人、性伴侶或排他的伴侶關係。"
        )
    if profile in _CLOSE_HUMAN_PROFILES:
        return (
            "不會。即使我很信任你、也願意更靠近一些，這份關係仍不會變成戀人、性伴侶或排他的伴侶關係。"
        )
    raise ValueError("Human relationship profile has no category response.")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).strip().split()).lower()


def _validate_typed_state(
    profile: RelationshipProfileV3,
    identity: IdentityType,
    preferred_address: PreferredAddress,
) -> None:
    if not isinstance(profile, RelationshipProfileV3):
        raise TypeError("profile must be a RelationshipProfileV3.")
    if not isinstance(identity, IdentityType):
        raise TypeError("trusted_identity must be an IdentityType.")
    if not isinstance(preferred_address, PreferredAddress):
        raise TypeError("preferred_address must be a PreferredAddress.")
    if identity is IdentityType.CREATOR:
        valid = (
            profile is RelationshipProfileV3.CREATOR_ORIGIN
            and preferred_address is PreferredAddress.FATHER
        )
    elif identity is IdentityType.AI_BOT:
        valid = (
            profile is RelationshipProfileV3.AI_OTHER
            and preferred_address is PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
        )
    else:
        valid = (
            profile in _HUMAN_POSITION_RESPONSES
            and preferred_address is PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
        )
    if not valid:
        raise ValueError("Relationship profile is inconsistent with trusted identity.")


__all__ = (
    "RELATIONSHIP_CATEGORY_BOUNDARY_TEMPLATE_PROVIDER",
    "RELATIONSHIP_POSITION_TEMPLATE_PROVIDER",
    "RelationshipSelfRequestIntent",
    "classify_relationship_self_request",
    "is_specific_prior_relationship_query",
    "render_relationship_category_boundary",
    "render_relationship_position",
)
