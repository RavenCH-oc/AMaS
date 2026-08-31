"""Text-search trace retention tests; no Discord, provider, or network calls."""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from services.search.lyric_evidence import resolve_lyric_evidence
from services.search.lyric_identification import detect_lyric_identification
from services.search.models import (
    EvidenceLevel,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SourceType,
)
from services.text_search_debug_trace import (
    TextSearchDebugTraceRepository,
    TextSearchDiagnosticTraceSettings,
    TextSearchTracePayload,
    make_trace_payload,
)


class TextSearchTraceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.repository = TextSearchDebugTraceRepository(
            Path(self._directory.name) / "usage.sqlite3",
            TextSearchDiagnosticTraceSettings(retention_minutes=60, max_records=2),
        )
        await self.repository.initialize()

    async def asyncTearDown(self) -> None:
        self._directory.cleanup()

    async def test_trace_is_bounded_and_lookup_uses_response_message_id(self) -> None:
        payload = TextSearchTracePayload(
            request_id="r1", request_message_id=10, intent="lyrics_identification",
            search_mode="required", reason_codes=("lyric_identification",),
            normalized_query_plan=({
                "source": "lyric_exact",
                "normalized_query": '"bounded lyric phrase"',
            },),
            normalized_search_results=({"title": "Song", "target_url": "https://safe.example"},),
            selected_evidence=({"title": "Song", "source_domain": "safe.example", "target_url": "https://safe.example"},),
            rejected_evidence_diagnostics={}, answer_claims=({"evidence_type": "snippet_supported"},),
            final_answer="這句出自《Song》。", citations=(), lyric_match_type="exact_phrase",
        )
        await self.repository.write(payload, 20)
        trace = await self.repository.get_by_response_message_id(20)
        assert trace is not None
        self.assertEqual("lyrics_identification", trace.intent)
        self.assertEqual("exact_phrase", trace.lyric_match_type)
        self.assertEqual(1, len(trace.selected_evidence))
        self.assertEqual(
            '"bounded lyric phrase"',
            trace.normalized_query_plan[0]["normalized_query"],
        )
        raw = (Path(self._directory.name) / "usage.sqlite3").read_bytes()
        self.assertNotIn(b"DISCORD_TOKEN", raw)
        self.assertNotIn(b"GOOGLE_CLOUD_VISION_API_KEY", raw)

    async def test_lyric_trace_keeps_only_the_provisional_hint_count(self) -> None:
        lyric = "are the words spoken on their last breaths"
        identification = detect_lyric_identification(f'lyrics "{lyric}"')
        assert identification is not None
        bundle = SearchEvidenceBundle(
            query_summary="fixture",
            evidence_level=EvidenceLevel.MODERATE,
            items=(
                SearchEvidenceItem(
                    citation_id=1, result_id="one", title="Game: Example Quest",
                    source_domain="one.example.test", url="https://one.example.test/lyrics",
                    snippet=lyric, published_at=None, rank=1,
                    source_type=SourceType.NEWS, originating_query_index=1,
                ),
                SearchEvidenceItem(
                    citation_id=2, result_id="two", title="Featured in: Example Quest",
                    source_domain="two.example.test", url="https://two.example.test/lyrics",
                    snippet=lyric, published_at=None, rank=2,
                    source_type=SourceType.NEWS, originating_query_index=1,
                ),
            ),
            generated_at_utc=datetime.now(timezone.utc),
            searched_freshness=(), limitations=(),
        )
        resolution = resolve_lyric_evidence(identification, bundle)
        payload = make_trace_payload(
            request_id="r2", request_message_id=11, intent="lyrics_identification",
            search_mode="required", reason_codes=("lyric_identification",),
            plan=None, bundle=bundle, final_answer="查不到可靠的出處。",
            lyric_resolution=resolution,
        )

        await self.repository.write(payload, 21)
        trace = await self.repository.get_by_response_message_id(21)

        assert trace is not None
        self.assertEqual(
            1,
            trace.rejected_evidence_diagnostics["youtube_search_hint_count"],
        )
        self.assertFalse(resolution.work_name_verified)
        self.assertNotIn("Example Quest", str(trace.rejected_evidence_diagnostics))


if __name__ == "__main__":
    unittest.main()
