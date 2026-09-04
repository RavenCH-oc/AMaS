"""B2 registry completeness tests against the offline Discord command tree."""

from __future__ import annotations

from collections import Counter
import unittest

from discord import app_commands

from services.command_metadata import (
    COMMAND_METADATA,
    CommandAudience,
    HelpVisibility,
    duplicate_registry_paths,
    registry_paths,
)


def _flatten_executable_paths(
    commands: list[app_commands.Command[object, ..., object] | app_commands.Group],
    parts: tuple[str, ...] = (),
) -> set[str]:
    paths: set[str] = set()
    for command in commands:
        next_parts = parts + (command.name,)
        if isinstance(command, app_commands.Group):
            paths.update(_flatten_executable_paths(command.commands, next_parts))
            continue
        paths.add("/" + " ".join(next_parts))
    return paths


class CommandMetadataRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import main

        cls.main = main
        cls.runtime_paths = _flatten_executable_paths(main.bot.tree.get_commands())

    def test_registry_exactly_matches_all_runtime_executable_paths(self) -> None:
        self.assertEqual(len(self.runtime_paths), 57)
        self.assertEqual(len(COMMAND_METADATA), 57)
        self.assertSetEqual(self.runtime_paths, set(registry_paths()))

    def test_structural_groups_are_not_registry_command_records(self) -> None:
        structural_groups = {
            "/ami-debug",
            "/ami-debug image-trace",
            "/ami-debug search-trace",
            "/ami-debug status",
            "/usage",
            "/admin",
            "/admin user-help",
        }

        self.assertTrue(structural_groups.isdisjoint(registry_paths()))

    def test_registry_has_no_duplicate_paths(self) -> None:
        self.assertEqual(duplicate_registry_paths(), frozenset())

    def test_representative_access_metadata_matches_characterized_gates(self) -> None:
        audience_by_path = {record.path: record.audience for record in COMMAND_METADATA}

        self.assertIs(audience_by_path["/ping"], CommandAudience.PUBLIC)
        self.assertIs(audience_by_path["/ask"], CommandAudience.OWNER_ADMIN)
        self.assertIs(
            audience_by_path["/ami-debug maintenance-on"],
            CommandAudience.CREATOR_ADMIN,
        )
        self.assertIs(
            audience_by_path["/ami-debug resonance-set"],
            CommandAudience.OWNER_CREATOR_ADMIN,
        )
        self.assertIs(audience_by_path["/admin help"], CommandAudience.OWNER_ADMIN)
        self.assertIs(
            audience_by_path["/admin user-help preview"], CommandAudience.OWNER_ADMIN
        )
        self.assertIs(audience_by_path["/help"], CommandAudience.PUBLIC)

    def test_visibility_counts_are_exact(self) -> None:
        counts = Counter(record.help_visibility for record in COMMAND_METADATA)

        self.assertEqual(counts[HelpVisibility.ADMIN_HELP], 45)
        self.assertEqual(counts[HelpVisibility.INTERNAL_ONLY], 7)
        self.assertEqual(counts[HelpVisibility.LEGACY_RETIRED], 0)
        self.assertEqual(counts[HelpVisibility.USER_HELP], 5)

    def test_ask_registration_and_metadata_are_provider_neutral(self) -> None:
        ask = next(command for command in self.main.bot.tree.get_commands() if command.name == "ask")
        record = next(record for record in COMMAND_METADATA if record.path == "/ask")

        self.assertNotIn("DeepSeek", ask.description)
        self.assertTrue(
            all("DeepSeek" not in parameter.description for parameter in ask.parameters)
        )
        self.assertNotIn("DeepSeek", record.summary)
        self.assertEqual(
            record.summary,
            "Send a routed chat request to AMaS from the admin channel.",
        )

    def test_admin_group_and_existing_ami_debug_tree_shape_are_preserved(self) -> None:
        tree_commands = {command.name: command for command in self.main.bot.tree.get_commands()}
        ami_debug = tree_commands["ami-debug"]
        admin = tree_commands["admin"]

        self.assertEqual(len(ami_debug.commands), 18)
        self.assertEqual({command.name for command in admin.commands}, {"help", "user-help"})
        children = {command.name: command for command in ami_debug.commands}
        self.assertEqual(
            {command.name for command in children["image-trace"].commands},
            {"recent", "message", "search", "trace"},
        )
        self.assertEqual(
            {command.name for command in children["search-trace"].commands},
            {"recent", "message", "search"},
        )
        self.assertEqual(
            {command.name for command in children["status"].commands},
            {"admin", "preview", "publish"},
        )
        admin_children = {command.name: command for command in admin.commands}
        self.assertEqual(
            {command.name for command in admin_children["user-help"].commands},
            {"preview", "publish"},
        )
        self.assertNotIn("status-preview", children)
        self.assertNotIn("status-publish", children)
        for name in (
            "update-upload",
            "update-status",
            "update-diagnostics",
            "update-discard",
            "update-apply",
            "update-rollback",
            "update-finalize",
        ):
            self.assertNotIn(name, children)


if __name__ == "__main__":
    unittest.main()
