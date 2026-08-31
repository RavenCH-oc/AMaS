"""Regression tests for literal, bounded SerpApi Lens title consensus."""

from __future__ import annotations

import json
import unittest

from services.search.lens_result_consensus_resolver import (
    LensResultConsensusResolver,
    build_lens_candidate_extraction_prompt,
)
from services.search.serpapi_lens_models import (
    NormalizedLensVisualMatch,
    SerpApiLensRelatedContent,
    SerpApiLensResult,
)


class _StaticExtractor:
    def __init__(self, candidates: list[dict[str, object]]) -> None:
        self._payload = json.dumps({"candidates": candidates})
        self.calls = 0
        self.last_prompt: str | None = None

    async def extract_candidates(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self._payload


class _StaticCanonicalizer:
    def __init__(self, groups: list[dict[str, object]]) -> None:
        self._payload = json.dumps({"groups": groups})
        self.calls = 0
        self.last_prompt: str | None = None

    async def canonicalize_candidates(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self._payload


class _FailingCanonicalizer:
    async def canonicalize_candidates(self, prompt: str) -> str:
        raise RuntimeError("fixture canonicalizer failure")


def _candidate(
    name: str,
    positions: list[object],
    *,
    entity_type: str = "character",
    work_name: str = "Orbit Legends",
    aliases: list[str] | None = None,
    work_aliases: list[str] | None = None,
) -> dict[str, object]:
    return {
        "entity_name": name,
        "entity_type": entity_type,
        "work_name": work_name,
        "aliases": aliases or [],
        "work_aliases": work_aliases or [],
        "supporting_result_positions": positions,
    }


def _canonical_group(
    members: list[int],
    entity_name: str = "",
    work_name: str = "",
    *,
    aliases: list[str] | None = None,
    work_aliases: list[str] | None = None,
    reason_type: str = "translation_alias",
    include_legacy_fields: bool = False,
) -> dict[str, object]:
    group: dict[str, object] = {
        "member_candidate_indices": members,
        "reason_type": reason_type,
    }
    if include_legacy_fields:
        group.update({
            "canonical_entity_name": entity_name,
            "entity_aliases": aliases or [],
            "canonical_work_name": work_name,
            "work_aliases": work_aliases or [],
        })
    return group


def _result(
    entries: list[tuple[int, str, str, bool]],
    *,
    related: tuple[SerpApiLensRelatedContent, ...] = (),
    raw_visual_match_count: int | None = None,
) -> SerpApiLensResult:
    return SerpApiLensResult(
        search_status="success",
        search_id="fixture",
        duration_ms=12,
        visual_matches=tuple(
            NormalizedLensVisualMatch(
                position=position,
                title=title,
                source=f"Source {position}",
                source_domain=domain,
                target_url=f"https://{domain}/item-{position}",
                exact_match=exact,
                result_type="exact_match" if exact else "visual_match",
            )
            for position, title, domain, exact in entries
        ),
        related_content=related,
        raw_visual_match_count=(
            raw_visual_match_count
            if raw_visual_match_count is not None else len(entries)
        ),
        provider_available=True,
        search_invoked=True,
    )


class LensResultConsensusResolverTests(unittest.IsolatedAsyncioTestCase):
    async def test_top_ranked_cross_domain_character_and_work_is_probable(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", [1, 2, 3])])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (1, "Iris Nova - Orbit Legends", "alpha.example", True),
                (2, "Orbit Legends character Iris Nova", "beta.example", False),
                (3, "Iris Nova from Orbit Legends", "gamma.example", False),
                (14, "Unrelated result", "noise.example", False),
            ]),
            None,
            "Who is this character?",
            "external_identification",
        )

        self.assertEqual("probable", result.status)
        self.assertEqual("Iris Nova", result.entity_name)
        self.assertEqual("Orbit Legends", result.work_name)
        self.assertEqual((1, 2, 3), result.supporting_result_positions)
        self.assertEqual(3, result.winner_domain_count)
        self.assertEqual("serpapi_lens_consensus", result.result_basis)

    async def test_one_domain_cannot_form_cross_domain_consensus(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", list(range(1, 11)))])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (position, f"Iris Nova - Orbit Legends {position}", "same.example", False)
                for position in range(1, 11)
            ]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("ambiguous", result.status)
        self.assertEqual(2, result.winner_support_count)
        self.assertEqual(1, result.winner_domain_count)

    async def test_single_literal_result_is_not_probable(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", [1])])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([(1, "Iris Nova - Orbit Legends", "one.example", True)]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("ambiguous", result.status)

    async def test_close_candidate_scores_are_ambiguous(self) -> None:
        extractor = _StaticExtractor([
            _candidate("Iris Nova", [1, 2, 3], work_name=""),
            _candidate("Luna Vale", [1, 2, 3], work_name=""),
        ])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (1, "Iris Nova and Luna Vale", "one.example", False),
                (2, "Luna Vale / Iris Nova", "two.example", False),
                (3, "Iris Nova versus Luna Vale", "three.example", False),
            ]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("ambiguous", result.status)
        self.assertTrue(result.consensus_conflict_detected)
        self.assertEqual(1.0, result.runner_up_score_ratio)

    async def test_exact_match_adds_weight_but_never_confirms(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", [1, 2, 3])])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (1, "Iris Nova - Orbit Legends", "one.example", True),
                (2, "Iris Nova - Orbit Legends", "two.example", False),
                (3, "Iris Nova - Orbit Legends", "three.example", False),
            ]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("probable", result.status)
        self.assertNotEqual("confirmed", result.status)
        self.assertGreater(result.confidence_score, 0.5)

    async def test_first_party_hint_only_weights_order_and_never_confirms(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", [1, 2, 3])])
        official_hint = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (1, "Official: Iris Nova - Orbit Legends", "one.example", False),
                (2, "Iris Nova - Orbit Legends", "two.example", False),
                (3, "Iris Nova - Orbit Legends", "three.example", False),
            ]),
            None,
            "Identify this.",
            "external_identification",
        )
        plain = await LensResultConsensusResolver(
            _StaticExtractor([_candidate("Iris Nova", [1, 2, 3])])
        ).resolve(
            _result([
                (1, "Iris Nova - Orbit Legends", "one.example", False),
                (2, "Iris Nova - Orbit Legends", "two.example", False),
                (3, "Iris Nova - Orbit Legends", "three.example", False),
            ]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("probable", official_hint.status)
        self.assertNotEqual("confirmed", official_hint.status)
        self.assertGreater(
            official_hint.candidates[0].weighted_score,
            plain.candidates[0].weighted_score,
        )

    async def test_related_content_can_support_the_work_relationship(self) -> None:
        extractor = _StaticExtractor([_candidate("Iris Nova", [1, 2, 3])])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result(
                [
                    (1, "Iris Nova profile", "one.example", False),
                    (2, "Iris Nova art", "two.example", False),
                    (3, "Iris Nova guide", "three.example", False),
                ],
                related=(SerpApiLensRelatedContent("Orbit Legends Iris Nova", "related.example"),),
            ),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual("probable", result.status)
        self.assertEqual("Orbit Legends", result.work_name)

    async def test_invalid_position_and_unseen_name_are_rejected(self) -> None:
        for candidate in (
            _candidate("Iris Nova", [99]),
            _candidate("Invented Name", [1]),
        ):
            with self.subTest(candidate=candidate):
                extractor = _StaticExtractor([candidate])
                result = await LensResultConsensusResolver(extractor).resolve(
                    _result([(1, "Iris Nova - Orbit Legends", "one.example", False)]),
                    None,
                    "Identify this.",
                    "external_identification",
                )
                self.assertEqual("insufficient", result.status)

    async def test_cross_language_aliases_and_numeric_positions_form_probable_consensus(self) -> None:
        entries = [
            (1, "伊洛伊 - 異環", "alpha.example", True),
            (3, "Iroi | Neverness to Everness", "beta.example", False),
            (7, "NTE character Iroi", "gamma.example", False),
            *[
                (position, f"Unrelated visual result {position}", f"noise{position}.example", False)
                for position in range(4, 16)
                if position not in {7}
            ],
        ]
        extractor = _StaticExtractor([
            _candidate(
                "伊洛伊",
                [1, "3", 7],
                work_name="異環",
                aliases=["Iroi"],
                work_aliases=["Neverness to Everness", "NTE"],
            )
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(extractor).resolve(
                _result(
                    entries,
                    related=(
                        SerpApiLensRelatedContent(
                            "Neverness to Everness Iroi", "related.example"
                        ),
                    ),
                    raw_visual_match_count=59,
                ),
                None,
                "這是哪個角色？",
                "external_identification",
            )

        self.assertEqual("probable", result.status)
        self.assertEqual(1, result.validated_candidate_count)
        self.assertGreaterEqual(result.winner_support_count, 3)
        self.assertGreaterEqual(result.winner_domain_count, 2)
        self.assertEqual((1, 3, 7), result.supporting_result_positions)
        output = "\n".join(logs.output)
        self.assertIn("supporting_position_input_type_counts=integer:2|numeric_string:1", output)
        self.assertIn("cross_language_support_count=1", output)
        self.assertNotIn("伊洛伊", output)
        self.assertNotIn("Neverness to Everness", output)

    async def test_cross_language_candidates_cluster_before_conflict_scoring(self) -> None:
        chinese_character = "\u661f\u6cb3\u4eba"
        chinese_work = "\u8ecc\u9053\u50b3\u8aaa"
        extractor = _StaticExtractor([
            _candidate(
                chinese_character,
                [1, 2],
                work_name=chinese_work,
                work_aliases=["Orbit Legends"],
            ),
            _candidate(
                "Stella",
                ["1", 3, 4],
                work_name="Orbit Legends",
                work_aliases=[chinese_work],
            ),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(extractor).resolve(
                _result(
                    [
                        (1, f"{chinese_character} / Stella - {chinese_work} / Orbit Legends", "alpha.example", True),
                        (2, f"{chinese_character} - {chinese_work}", "beta.example", False),
                        (3, "Stella - Orbit Legends", "gamma.example", False),
                        (4, "Stella profile - Orbit Legends", "delta.example", False),
                    ],
                    related=(
                        SerpApiLensRelatedContent(
                            f"{chinese_work} Orbit Legends", "related.example"
                        ),
                    ),
                ),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual("probable", result.status)
        self.assertEqual("Stella", result.entity_name)
        self.assertIn(chinese_character, result.aliases)
        self.assertEqual((1, 2, 3, 4), result.supporting_result_positions)
        self.assertEqual(1, result.validated_candidate_count)
        self.assertIsNone(result.runner_up_score_ratio)
        output = "\n".join(logs.output)
        self.assertIn("pre_cluster_candidate_count=2", output)
        self.assertIn("post_cluster_candidate_count=1", output)
        self.assertIn("merged_candidate_group_count=1", output)
        self.assertIn("cross_language_candidate_merge_count=1", output)
        self.assertIn("post_merge_conflict_detected=False", output)
        self.assertNotIn(chinese_character, output)
        self.assertNotIn("Orbit Legends", output)

    async def test_same_work_different_characters_do_not_cluster(self) -> None:
        extractor = _StaticExtractor([
            _candidate("Aster Vale", [1, 2, 3]),
            _candidate("Nova Reed", [4, 5, 6]),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(extractor).resolve(
                _result([
                    (1, "Aster Vale - Orbit Legends", "alpha.example", False),
                    (2, "Aster Vale - Orbit Legends", "beta.example", False),
                    (3, "Aster Vale - Orbit Legends", "gamma.example", False),
                    (4, "Nova Reed - Orbit Legends", "alpha.example", False),
                    (5, "Nova Reed - Orbit Legends", "epsilon.example", False),
                    (6, "Nova Reed - Orbit Legends", "zeta.example", False),
                ]),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual(2, result.validated_candidate_count)
        self.assertEqual("Aster Vale", result.entity_name)
        output = "\n".join(logs.output)
        self.assertIn("post_cluster_candidate_count=2", output)
        self.assertIn("merged_candidate_group_count=0", output)

    async def test_same_entity_type_without_shared_work_does_not_cluster(self) -> None:
        extractor = _StaticExtractor([
            _candidate("Aster Vale", [1, 2, 3], work_name="Orbit Legends"),
            _candidate("Aster Vale", [1, 2, 3], work_name="Harbor Tales"),
        ])
        result = await LensResultConsensusResolver(extractor).resolve(
            _result([
                (1, "Aster Vale - Orbit Legends - Harbor Tales", "one.example", False),
                (2, "Aster Vale - Orbit Legends - Harbor Tales", "two.example", False),
                (3, "Aster Vale - Orbit Legends - Harbor Tales", "three.example", False),
            ]),
            None,
            "Identify this.",
            "external_identification",
        )

        self.assertEqual(2, result.validated_candidate_count)
        self.assertTrue(result.consensus_conflict_detected)

    async def test_canonicalizer_merges_cross_language_candidates_before_conflict(self) -> None:
        chinese_character = "\u661f\u6cb3\u4eba"
        chinese_work = "\u8ecc\u9053\u50b3\u8aaa"
        extractor = _StaticExtractor([
            _candidate(
                chinese_character,
                [1, 2, 5],
                work_name=chinese_work,
                work_aliases=["Orbit Legends"],
            ),
            _candidate(
                "Stella Vale",
                [3, 4, 6],
                work_name="Orbit Legends",
                work_aliases=[chinese_work],
            ),
            _candidate(
                "Noise Person",
                [11, 12],
                work_name="Other Work",
            ),
        ])
        canonicalizer = _StaticCanonicalizer([
            _canonical_group(
                [0, 1],
                chinese_character,
                chinese_work,
                aliases=["Stella Vale"],
                work_aliases=["Orbit Legends"],
            ),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(
                extractor,
                candidate_canonicalizer=canonicalizer,
            ).resolve(
                _result(
                    [
                        (1, f"{chinese_character} - {chinese_work} / Orbit Legends", "alpha.example", True),
                        (2, f"{chinese_character} - {chinese_work}", "beta.example", False),
                        (3, f"Stella Vale - Orbit Legends / {chinese_work}", "gamma.example", False),
                        (4, "Stella Vale - Orbit Legends", "delta.example", False),
                        (5, f"{chinese_character} - {chinese_work}", "epsilon.example", False),
                        (6, "Stella Vale - Orbit Legends", "zeta.example", False),
                        (11, "Noise Person - Other Work", "noise-one.example", False),
                        (12, "Noise Person - Other Work", "noise-two.example", False),
                    ],
                    related=(
                        SerpApiLensRelatedContent(
                            "Orbit Legends", "related.example"
                        ),
                    ),
                    raw_visual_match_count=59,
                ),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual(1, canonicalizer.calls)
        self.assertEqual("probable", result.status)
        self.assertEqual(2, result.validated_candidate_count)
        self.assertGreaterEqual(result.winner_support_count, 4)
        self.assertGreaterEqual(result.winner_domain_count, 4)
        self.assertLess(result.runner_up_score_ratio or 1, 0.30)
        self.assertFalse(result.consensus_conflict_detected)
        self.assertIn("Stella Vale", result.aliases)
        output = "\n".join(logs.output)
        self.assertIn("canonicalizer_invoked=True", output)
        self.assertIn("canonicalizer_input_candidate_count=3", output)
        self.assertIn("canonicalizer_output_group_count=1", output)
        self.assertIn("translation_alias_group_count=1", output)
        self.assertIn("final_clustered_candidate_count=2", output)
        self.assertIn("post_canonicalization_conflict_detected=False", output)
        self.assertNotIn(chinese_character, output)
        self.assertNotIn("Orbit Legends", output)

    async def test_canonicalizer_does_not_merge_two_characters_from_one_work(self) -> None:
        extractor = _StaticExtractor([
            _candidate("Aster Vale", [1, 2, 3]),
            _candidate("Nova Reed", [4, 5, 6]),
        ])
        canonicalizer = _StaticCanonicalizer([
            _canonical_group(
                [0, 1],
                "Aster Vale",
                "Orbit Legends",
                aliases=["Nova Reed"],
            ),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(
                extractor,
                candidate_canonicalizer=canonicalizer,
            ).resolve(
                _result([
                    (1, "Aster Vale - Orbit Legends", "alpha.example", False),
                    (2, "Aster Vale - Orbit Legends", "beta.example", False),
                    (3, "Aster Vale - Orbit Legends", "gamma.example", False),
                    (4, "Nova Reed - Orbit Legends", "delta.example", False),
                    (5, "Nova Reed - Orbit Legends", "epsilon.example", False),
                    (6, "Nova Reed - Orbit Legends", "zeta.example", False),
                ]),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual(2, result.validated_candidate_count)
        output = "\n".join(logs.output)
        self.assertIn("entity_alias_link_unverified:1", output)
        self.assertIn("final_clustered_candidate_count=2", output)

    async def test_legacy_canonicalizer_names_are_ignored_in_favor_of_validated_members(self) -> None:
        chinese_character = "\u661f\u6cb3\u4eba"
        chinese_work = "\u8ecc\u9053\u50b3\u8aaa"
        extractor = _StaticExtractor([
            _candidate(
                chinese_character,
                [1, 2, 3],
                work_name=chinese_work,
                work_aliases=["Orbit Legends"],
            ),
            _candidate(
                "Stella Vale",
                [4, 5, 6],
                work_name="Orbit Legends",
                work_aliases=[chinese_work],
            ),
        ])
        canonicalizer = _StaticCanonicalizer([
            _canonical_group(
                [0, 1],
                "Invented Name",
                "Orbit Legends",
                aliases=["Another Invented Name"],
                work_aliases=["Invented Work"],
                include_legacy_fields=True,
            ),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(
                extractor,
                candidate_canonicalizer=canonicalizer,
            ).resolve(
                _result([
                    (1, f"{chinese_character} - {chinese_work} / Orbit Legends", "alpha.example", True),
                    (2, f"{chinese_character} - {chinese_work}", "beta.example", False),
                    (3, f"{chinese_character} - {chinese_work}", "gamma.example", False),
                    (4, f"Stella Vale - Orbit Legends / {chinese_work}", "delta.example", False),
                    (5, "Stella Vale - Orbit Legends", "epsilon.example", False),
                    (6, "Stella Vale - Orbit Legends", "zeta.example", False),
                ]),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual("probable", result.status)
        self.assertEqual(1, result.validated_candidate_count)
        self.assertNotEqual("Invented Name", result.entity_name)
        output = "\n".join(logs.output)
        self.assertIn("ignored_llm_canonical_field_count=4", output)
        self.assertIn("canonical_name_source=validated_member_candidate", output)
        self.assertIn("canonical_work_source=validated_member_candidate", output)
        self.assertIn("accepted_canonicalizer_group_count=1", output)

    async def test_canonicalizer_rejects_cross_language_candidates_without_entity_work_pairs(self) -> None:
        chinese_character = "\u661f\u6cb3\u4eba"
        chinese_work = "\u8ecc\u9053\u50b3\u8aaa"
        extractor = _StaticExtractor([
            _candidate(
                chinese_character,
                [1, 2, 3],
                work_name=chinese_work,
                work_aliases=["Orbit Legends"],
            ),
            _candidate(
                "Stella Vale",
                [4, 5, 6],
                work_name="Orbit Legends",
                work_aliases=[chinese_work],
            ),
        ])
        canonicalizer = _StaticCanonicalizer([
            _canonical_group(
                [0, 1],
                chinese_character,
                chinese_work,
                aliases=["Stella Vale"],
                work_aliases=["Orbit Legends"],
            ),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(
                extractor,
                candidate_canonicalizer=canonicalizer,
            ).resolve(
                _result(
                    [
                        (1, f"{chinese_character} artwork", "alpha.example", True),
                        (2, f"{chinese_character} gallery", "beta.example", False),
                        (3, f"{chinese_character} profile", "gamma.example", False),
                        (4, "Stella Vale artwork", "delta.example", False),
                        (5, "Stella Vale gallery", "epsilon.example", False),
                        (6, "Stella Vale profile", "zeta.example", False),
                    ],
                    related=(
                        SerpApiLensRelatedContent(
                            f"{chinese_work} Orbit Legends", "related.example"
                        ),
                    ),
                ),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual(2, result.validated_candidate_count)
        self.assertIn(
            "entity_work_relation_unverified:1", "\n".join(logs.output)
        )

    async def test_canonicalizer_failure_keeps_original_ambiguous_candidates(self) -> None:
        extractor = _StaticExtractor([
            _candidate("Iris Nova", [1, 2, 3], work_name=""),
            _candidate("Luna Vale", [1, 2, 3], work_name=""),
        ])
        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(
                extractor,
                candidate_canonicalizer=_FailingCanonicalizer(),
            ).resolve(
                _result([
                    (1, "Iris Nova and Luna Vale", "one.example", False),
                    (2, "Luna Vale / Iris Nova", "two.example", False),
                    (3, "Iris Nova versus Luna Vale", "three.example", False),
                ]),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual("ambiguous", result.status)
        self.assertEqual(2, result.validated_candidate_count)
        output = "\n".join(logs.output)
        self.assertIn("canonicalizer_failed:1", output)
        self.assertIn("final_clustered_candidate_count=2", output)

    async def test_candidate_rejection_log_is_safe_and_individual_failures_do_not_discard_valid_candidate(self) -> None:
        valid = _candidate("Iris Nova", [1, 2, 3])
        invalid_position = _candidate("Iris Nova", ["not-a-position"])
        unseen_name = _candidate("Invented Name", [1])
        generic = _candidate("anime", [1])
        extractor = _StaticExtractor([valid, invalid_position, unseen_name, generic])

        with self.assertLogs(
            "services.search.lens_result_consensus_resolver", level="INFO"
        ) as logs:
            result = await LensResultConsensusResolver(extractor).resolve(
                _result([
                    (1, "Iris Nova - Orbit Legends", "one.example", True),
                    (2, "Iris Nova - Orbit Legends", "two.example", False),
                    (3, "Iris Nova - Orbit Legends", "three.example", False),
                ]),
                None,
                "Identify this.",
                "external_identification",
            )

        self.assertEqual("probable", result.status)
        self.assertEqual(1, result.validated_candidate_count)
        output = "\n".join(logs.output)
        self.assertIn("supporting_position_type_invalid:1", output)
        self.assertIn("entity_name_not_found_in_titles:1", output)
        self.assertIn("generic_candidate:1", output)
        self.assertNotIn("Invented Name", output)

    async def test_prompt_is_title_only_and_never_contains_match_target_urls(self) -> None:
        result = _result([(1, "Iris Nova - Orbit Legends", "one.example", False)])
        prompt = build_lens_candidate_extraction_prompt(
            result, user_question="Identify this.", intent="external_identification"
        )

        self.assertIn("Iris Nova", prompt)
        self.assertIn("one.example", prompt)
        self.assertNotIn("https://one.example/item-1", prompt)


if __name__ == "__main__":
    unittest.main()
