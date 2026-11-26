"""Unit tests for the Phase 3 Smart Meme Engine."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from phoneguard.config import MemeEngineConfig, PlaybackConfig, RarityProbabilitiesConfig
from phoneguard.event_bus import Event, EventBus
from phoneguard.meme_engine import (
    EmptyMemeLibraryError,
    MemeEngine,
    MemeItem,
    RarityTier,
)


def _item(name: str, rarity: RarityTier = RarityTier.COMMON, weight: float = 1.0, enabled: bool = True) -> MemeItem:
    return MemeItem(path=f"memes/{rarity.value}/{name}", name=name, rarity=rarity, weight=weight, enabled=enabled)


class TestMemeEngine(unittest.TestCase):
    """Tests for rarity rolls, weights, anti-repeat, penalties, pity timer, and edge cases."""

    def test_rarity_selection_and_legendary_banner_event(self) -> None:
        bus = EventBus()
        seen_events: list[Event] = []
        bus.subscribe("*", seen_events.append)

        items = [
            _item("c1.mp4", RarityTier.COMMON),
            _item("r1.mp4", RarityTier.RARE),
            _item("e1.mp4", RarityTier.EPIC),
            _item("l1.mp4", RarityTier.LEGENDARY),
        ]
        play_cfg = PlaybackConfig(show_legendary_banner=True, legendary_banner_text="LEGENDARY ENCOUNTER!")
        # Force Legendary roll by assigning probability 1.0 to legendary.
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=0.0, rare=0.0, epic=0.0, legendary=1.0),
            max_rarity_streak=10,
        )
        engine = MemeEngine(play_cfg, eng_cfg, event_bus=bus, rng=random.Random(42), items=items)

        selection = engine.select_next()
        self.assertEqual(selection.selected_tier, RarityTier.LEGENDARY)
        self.assertTrue(selection.is_legendary)
        self.assertEqual(selection.banner_title, "LEGENDARY ENCOUNTER!")
        self.assertIn("meme.selected", [e.name for e in seen_events])
        self.assertIn("meme.legendary", [e.name for e in seen_events])

    def test_weighted_selection_favors_higher_weight_item(self) -> None:
        items = [
            _item("heavy.mp4", RarityTier.COMMON, weight=50.0),
            _item("light.mp4", RarityTier.COMMON, weight=1.0),
        ]
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=1.0, rare=0.0, epic=0.0, legendary=0.0),
            cycle_before_repeat=False,
            recent_play_penalty=1.0,
            recent_history_size=0,
        )
        # Allow consecutive repeat by using custom check? Wait: anti-repeat excludes last item when len > 1,
        # so add a 3rd tiny-weight item so heavy vs light compete cleanly.
        items.append(_item("tiny.mp4", RarityTier.COMMON, weight=0.01))
        engine = MemeEngine(PlaybackConfig(), eng_cfg, rng=random.Random(7), items=items)

        counts = {"heavy.mp4": 0, "light.mp4": 0, "tiny.mp4": 0}
        for _ in range(120):
            sel = engine.select_next()
            counts[sel.primary.name] += 1

        self.assertGreater(counts["heavy.mp4"], counts["light.mp4"])

    def test_anti_repeat_and_cycle_before_repeat(self) -> None:
        items = [
            _item("a.mp4", RarityTier.COMMON),
            _item("b.mp4", RarityTier.COMMON),
            _item("c.mp4", RarityTier.COMMON),
        ]
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=1.0, rare=0.0, epic=0.0, legendary=0.0),
            cycle_before_repeat=True,
        )
        engine = MemeEngine(PlaybackConfig(), eng_cfg, rng=random.Random(123), items=items)

        first_cycle = [engine.select_next().primary.name for _ in range(3)]
        self.assertEqual(set(first_cycle), {"a.mp4", "b.mp4", "c.mp4"})

        previous = first_cycle[-1]
        for _ in range(25):
            current = engine.select_next().primary.name
            self.assertNotEqual(current, previous)
            previous = current

    def test_recent_history_penalty_reduces_recent_item_probability(self) -> None:
        items = [
            _item("v1.mp4", RarityTier.COMMON, weight=1.0),
            _item("v2.mp4", RarityTier.COMMON, weight=1.0),
            _item("v3.mp4", RarityTier.COMMON, weight=1.0),
        ]
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=1.0, rare=0.0, epic=0.0, legendary=0.0),
            cycle_before_repeat=False,
            recent_history_size=2,
            recent_play_penalty=0.01,
        )
        engine = MemeEngine(PlaybackConfig(), eng_cfg, rng=random.Random(99), items=items)
        # Seed recent history with v1 and v2 keys so recent-play penalty applies cleanly.
        engine._recent_history.extend([items[0].key, items[1].key])

        picks = []
        for _ in range(40):
            item, _ = engine._pick_item_from_pool(items)
            picks.append(item.name)
        self.assertGreater(picks.count("v3.mp4"), picks.count("v1.mp4"))

    def test_pity_timer_triggers_rare_plus_and_epic_plus(self) -> None:
        items = [
            _item("c1.mp4", RarityTier.COMMON),
            _item("c2.mp4", RarityTier.COMMON),
            _item("r1.mp4", RarityTier.RARE),
            _item("e1.mp4", RarityTier.EPIC),
        ]
        # Configure 100% common normally, so only pity timer forces Rare+ / Epic+.
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=1.0, rare=0.0, epic=0.0, legendary=0.0),
            max_rarity_streak=99,
            pity_rare_plus_threshold=3,
            pity_epic_plus_threshold=5,
        )
        engine = MemeEngine(PlaybackConfig(), eng_cfg, rng=random.Random(5), items=items)

        s1 = engine.select_next()
        s2 = engine.select_next()
        s3 = engine.select_next()
        self.assertEqual([s1.selected_tier, s2.selected_tier, s3.selected_tier], [RarityTier.COMMON] * 3)

        # 4th pull hits pity_rare_plus_threshold=3 -> forced Rare+.
        s4 = engine.select_next()
        self.assertEqual(s4.pity_triggered, "rare_plus")
        self.assertIn(s4.selected_tier, {RarityTier.RARE, RarityTier.EPIC, RarityTier.LEGENDARY})

        # Force since_epic_plus up to threshold 5 and confirm Epic+ pity fires.
        engine._since_epic_plus = 5
        s_epic = engine.select_next()
        self.assertEqual(s_epic.pity_triggered, "epic_plus")
        self.assertIn(s_epic.selected_tier, {RarityTier.EPIC, RarityTier.LEGENDARY})

    def test_empty_tiers_fallback_small_library_and_disabled_videos(self) -> None:
        # Library only has 1 enabled Rare video and 1 disabled Common video.
        items = [
            _item("disabled.mp4", RarityTier.COMMON, enabled=False),
            _item("only_rare.mp4", RarityTier.RARE, enabled=True),
        ]
        eng_cfg = MemeEngineConfig(
            rarity_probabilities=RarityProbabilitiesConfig(common=0.9, rare=0.1, epic=0.0, legendary=0.0),
            disabled_videos=("also_disabled.mp4",),
        )
        engine = MemeEngine(PlaybackConfig(), eng_cfg, rng=random.Random(1), items=items)

        # Should gracefully pick only_rare.mp4 twice in a row when library size is 1.
        self.assertEqual(engine.select_next().primary.name, "only_rare.mp4")
        self.assertEqual(engine.select_next().primary.name, "only_rare.mp4")

        # Empty enabled library raises clear EmptyMemeLibraryError.
        empty_engine = MemeEngine(PlaybackConfig(), eng_cfg, items=[_item("off.mp4", enabled=False)])
        with self.assertRaises(EmptyMemeLibraryError):
            empty_engine.select_next()

    def test_filesystem_scan_unicode_metadata_disabled_and_reels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "common").mkdir()
            (root / "jackpot").mkdir()
            arabic_file = root / "common" / "ميم_مضحك.mp4"
            disabled_file = root / "common" / "blocked.mp4"
            jackpot_file = root / "jackpot" / "win.mp4"
            arabic_file.write_bytes(b"fake-video")
            disabled_file.write_bytes(b"fake-video")
            jackpot_file.write_bytes(b"fake-video")

            meta_path = root / "library.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "common/ميم_مضحك.mp4": {"weight": 3.0, "is_vertical": True},
                        "common/blocked.mp4": {"enabled": False},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            play_cfg = PlaybackConfig(memes_dir=str(root), jackpot_dir=str(root / "jackpot"))
            eng_cfg = MemeEngineConfig(
                metadata_file=str(meta_path),
                reel_mode_enabled=True,
                reel_sequence_min=2,
                reel_sequence_max=3,
            )
            engine = MemeEngine(play_cfg, eng_cfg, rng=random.Random(11))
            self.assertEqual(len(engine.enabled_items), 2)

            sel = engine.select_next()
            self.assertGreaterEqual(len(sel.items), 2)
            self.assertLessEqual(len(sel.items), 3)
            self.assertNotEqual(sel.items[0].key, sel.items[1].key)


if __name__ == "__main__":
    unittest.main()
