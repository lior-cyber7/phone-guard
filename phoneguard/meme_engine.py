"""Smart meme selection engine with rarity tiers, anti-repeat, pity timer, and reel sequences."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import json
import logging
from pathlib import Path
import random
import threading
from typing import Any, Iterable, Optional, Sequence

from phoneguard.config import MemeEngineConfig, PlaybackConfig
from phoneguard.event_bus import EventBus


class RarityTier(str, Enum):
    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"
    LEGENDARY = "legendary"


TIER_ORDER: tuple[RarityTier, ...] = (RarityTier.COMMON, RarityTier.RARE, RarityTier.EPIC, RarityTier.LEGENDARY)


class EmptyMemeLibraryError(RuntimeError):
    """Raised when no enabled meme videos exist to select from."""


@dataclass(frozen=True)
class MemeItem:
    path: str
    name: str
    rarity: RarityTier = RarityTier.COMMON
    weight: float = 1.0
    enabled: bool = True
    is_vertical: bool = False
    tags: tuple[str, ...] = ()
    volume_override: Optional[int] = None

    @property
    def key(self) -> str:
        return str(Path(self.path))


@dataclass(frozen=True)
class MemeSelection:
    items: tuple[MemeItem, ...]
    selected_tier: RarityTier
    pity_triggered: Optional[str] = None
    is_legendary: bool = False
    banner_title: Optional[str] = None
    cycle_reset: bool = False

    @property
    def primary(self) -> MemeItem:
        return self.items[0]


def _tier_from_string(raw: str, default: RarityTier = RarityTier.COMMON) -> RarityTier:
    norm = raw.strip().lower()
    if norm == "jackpot":
        return RarityTier.LEGENDARY
    return next((t for t in TIER_ORDER if t.value == norm), default)


def _infer_tier_from_path(file_path: Path, memes_root: Path, jackpot_root: Path) -> RarityTier:
    resolved = file_path.resolve()
    try:
        resolved.relative_to(jackpot_root.resolve())
        return RarityTier.LEGENDARY
    except ValueError:
        pass
    try:
        rel_parts = [p.lower() for p in resolved.relative_to(memes_root.resolve()).parts[:-1]]
    except ValueError:
        rel_parts = [p.lower() for p in file_path.parts[:-1]]
    for part in rel_parts:
        if part in {"legendary", "jackpot"}:
            return RarityTier.LEGENDARY
        if part in {"epic", "rare", "common"}:
            return RarityTier(part)
    return RarityTier.COMMON


def _load_library_metadata(metadata_file: str) -> dict[str, dict[str, Any]]:
    path = Path(metadata_file)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception as exc:
        logging.getLogger("phoneguard.meme_engine").warning("Could not parse meme metadata file '%s': %s", metadata_file, exc)
    return {}


class MemeEngine:
    """Selects meme videos using weighted rarity tiers, anti-repeat, penalties, and pity timers."""

    def __init__(
        self,
        playback_config: PlaybackConfig,
        engine_config: MemeEngineConfig,
        event_bus: Optional[EventBus] = None,
        rng: Optional[random.Random] = None,
        items: Optional[Sequence[MemeItem]] = None,
    ) -> None:
        self._playback_cfg = playback_config
        self._engine_cfg = engine_config
        self._event_bus = event_bus
        self._rng = rng or random.Random()
        self._logger = logging.getLogger("phoneguard.meme_engine")
        self._lock = threading.RLock()

        self._library: list[MemeItem] = []
        self._last_played_key: Optional[str] = None
        self._recent_history: deque[str] = deque(maxlen=max(0, engine_config.recent_history_size))
        self._played_in_cycle: set[str] = set()
        self._last_rarity: Optional[RarityTier] = None
        self._rarity_streak: int = 0
        self._since_rare_plus: int = 0
        self._since_epic_plus: int = 0

        if items is not None:
            self.set_library(items)
        else:
            self.reload_library()

    @property
    def library(self) -> tuple[MemeItem, ...]:
        with self._lock:
            return tuple(self._library)

    @property
    def enabled_items(self) -> tuple[MemeItem, ...]:
        with self._lock:
            return tuple(item for item in self._library if item.enabled)

    @property
    def since_rare_plus(self) -> int:
        with self._lock:
            return self._since_rare_plus

    @property
    def since_epic_plus(self) -> int:
        with self._lock:
            return self._since_epic_plus

    def set_library(self, items: Iterable[MemeItem]) -> None:
        disabled = {entry.strip().lower() for entry in self._engine_cfg.disabled_videos}
        cleaned: list[MemeItem] = []
        seen: set[str] = set()
        for item in items:
            if item.key in seen:
                continue
            seen.add(item.key)
            cfg_off = item.name.lower() in disabled or Path(item.path).as_posix().lower() in disabled
            cleaned.append(
                MemeItem(
                    path=item.path, name=item.name, rarity=item.rarity,
                    weight=max(0.01, float(item.weight)), enabled=bool(item.enabled) and not cfg_off,
                    is_vertical=item.is_vertical, tags=tuple(str(t).strip().lower() for t in item.tags),
                    volume_override=item.volume_override,
                )
            )
        with self._lock:
            self._library = cleaned

    def apply_config(self, playback_config: PlaybackConfig, engine_config: MemeEngineConfig) -> None:
        with self._lock:
            prev_pb, prev_eng = self._playback_cfg, self._engine_cfg
            library_changed = (
                (prev_pb.memes_dir, prev_pb.jackpot_dir, prev_pb.supported_extensions, prev_eng.metadata_file, prev_eng.disabled_videos)
                != (playback_config.memes_dir, playback_config.jackpot_dir, playback_config.supported_extensions, engine_config.metadata_file, engine_config.disabled_videos)
            )
            self._playback_cfg, self._engine_cfg = playback_config, engine_config
            if prev_eng.recent_history_size != engine_config.recent_history_size:
                self._recent_history = deque(self._recent_history, maxlen=max(0, engine_config.recent_history_size))
        if library_changed:
            self.reload_library()

    def boost_score(self, key_or_name: str, delta: float = 0.25) -> Optional[MemeItem]:
        if delta <= 0:
            return None
        target = key_or_name.strip().lower()
        updated_item: Optional[MemeItem] = None
        with self._lock:
            for idx, item in enumerate(self._library):
                if item.key.lower() == target or item.name.lower() == target:
                    updated_item = MemeItem(
                        path=item.path, name=item.name, rarity=item.rarity,
                        weight=round(item.weight + float(delta), 4), enabled=item.enabled,
                        is_vertical=item.is_vertical, tags=item.tags, volume_override=item.volume_override,
                    )
                    self._library[idx] = updated_item
                    break

        if updated_item is not None and self._event_bus is not None:
            self._event_bus.publish(
                "meme.liked",
                payload={"name": updated_item.name, "path": updated_item.path, "new_weight": updated_item.weight, "delta": float(delta)},
                source="meme_engine",
            )
        return updated_item

    def reload_library(self) -> int:
        memes_root = Path(self._playback_cfg.memes_dir)
        jackpot_root = Path(self._playback_cfg.jackpot_dir)
        extensions = {ext.lower() for ext in self._playback_cfg.supported_extensions}
        metadata = _load_library_metadata(self._engine_cfg.metadata_file)
        disabled_cfg = {entry.strip().lower() for entry in self._engine_cfg.disabled_videos}

        discovered: list[MemeItem] = []
        seen_paths: set[Path] = set()
        for root in (memes_root, jackpot_root):
            if not root.exists():
                continue
            for file_path in sorted(root.rglob("*")):
                if not file_path.is_file() or file_path.suffix.lower() not in extensions:
                    continue
                resolved = file_path.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    rel_posix = file_path.relative_to(memes_root).as_posix()
                except ValueError:
                    rel_posix = file_path.name

                meta = metadata.get(rel_posix) or metadata.get(file_path.name) or {}
                tier = _tier_from_string(str(meta.get("rarity", "")), default=_infer_tier_from_path(file_path, memes_root, jackpot_root))
                cfg_off = file_path.name.lower() in disabled_cfg or rel_posix.lower() in disabled_cfg
                raw_tags = meta.get("tags", [])
                raw_vol = meta.get("volume_override")
                discovered.append(
                    MemeItem(
                        path=str(file_path),
                        name=file_path.name,
                        rarity=tier,
                        weight=max(0.01, float(meta.get("weight", 1.0))),
                        enabled=bool(meta.get("enabled", True)) and not cfg_off,
                        is_vertical=bool(meta.get("is_vertical", "reel" in rel_posix.lower() or "vertical" in rel_posix.lower())),
                        tags=tuple(str(t).strip().lower() for t in raw_tags) if isinstance(raw_tags, list) else (),
                        volume_override=max(0, min(100, int(raw_vol))) if raw_vol is not None else None,
                    )
                )

        with self._lock:
            self._library = discovered
        enabled_cnt = sum(1 for i in discovered if i.enabled)
        self._logger.info("Meme library scanned: %d total files (%d enabled).", len(discovered), enabled_cnt)
        if self._event_bus is not None:
            self._event_bus.publish("meme.library_scanned", payload={"total_files": len(discovered), "enabled_files": enabled_cnt}, source="meme_engine")
        return len(discovered)

    def _choose_tier(
        self,
        enabled: list[MemeItem],
        rarity_multipliers: Optional[dict[RarityTier, float]] = None,
    ) -> tuple[RarityTier, Optional[str]]:
        available = [t for t in TIER_ORDER if any(item.rarity == t for item in enabled)]
        if not available:
            raise EmptyMemeLibraryError("No enabled meme videos found in library.")

        pity_triggered: Optional[str] = None
        candidates = list(available)
        epic_plus = [t for t in (RarityTier.EPIC, RarityTier.LEGENDARY) if t in available]
        rare_plus = [t for t in (RarityTier.RARE, RarityTier.EPIC, RarityTier.LEGENDARY) if t in available]

        if self._since_epic_plus >= self._engine_cfg.pity_epic_plus_threshold and epic_plus:
            candidates, pity_triggered = epic_plus, "epic_plus"
        elif self._since_rare_plus >= self._engine_cfg.pity_rare_plus_threshold and rare_plus:
            candidates, pity_triggered = rare_plus, "rare_plus"

        if self._last_rarity is not None and self._rarity_streak >= self._engine_cfg.max_rarity_streak and self._last_rarity in candidates and len(candidates) > 1:
            candidates = [t for t in candidates if t != self._last_rarity]

        if len(enabled) > 1 and self._last_played_key is not None:
            non_repeating = [t for t in candidates if any(i.rarity == t and i.key != self._last_played_key for i in enabled)]
            if non_repeating:
                candidates = non_repeating

        probs = self._engine_cfg.rarity_probabilities
        prob_map = {RarityTier.COMMON: probs.common, RarityTier.RARE: probs.rare, RarityTier.EPIC: probs.epic, RarityTier.LEGENDARY: probs.legendary}
        mults = rarity_multipliers or {}
        weights = [max(0.0, prob_map[t] * max(0.0, float(mults.get(t, 1.0)))) for t in candidates]
        if sum(weights) <= 0.0:
            return candidates[0], pity_triggered
        return self._rng.choices(candidates, weights=weights, k=1)[0], pity_triggered

    def _pick_item_from_pool(self, pool: Sequence[MemeItem]) -> tuple[MemeItem, bool]:
        cycle_reset = False
        candidates = list(pool)
        if self._engine_cfg.cycle_before_repeat:
            unplayed = [item for item in candidates if item.key not in self._played_in_cycle]
            if unplayed:
                candidates = unplayed
            else:
                self._played_in_cycle.clear()
                cycle_reset = True

        penalty = self._engine_cfg.recent_play_penalty
        recent_list = list(self._recent_history)
        weights = [
            max(1e-6, item.weight * ((penalty ** hits) if (hits := recent_list.count(item.key)) > 0 else 1.0))
            for item in candidates
        ]
        return self._rng.choices(candidates, weights=weights, k=1)[0], cycle_reset

    def _update_counters(self, chosen: MemeItem, chosen_tier: RarityTier) -> None:
        self._last_played_key = chosen.key
        if self._recent_history.maxlen and self._recent_history.maxlen > 0:
            self._recent_history.append(chosen.key)
        self._played_in_cycle.add(chosen.key)

        self._rarity_streak = (self._rarity_streak + 1) if self._last_rarity == chosen_tier else 1
        self._last_rarity = chosen_tier
        if chosen_tier in (RarityTier.EPIC, RarityTier.LEGENDARY):
            self._since_epic_plus = self._since_rare_plus = 0
        elif chosen_tier == RarityTier.RARE:
            self._since_rare_plus = 0
            self._since_epic_plus += 1
        else:
            self._since_rare_plus += 1
            self._since_epic_plus += 1

    def select_next(
        self,
        sequence_length: Optional[int] = None,
        preferred_tag: Optional[str] = None,
        rarity_multipliers: Optional[dict[RarityTier, float]] = None,
    ) -> MemeSelection:
        """Select the next meme (or 2-3 video reel sequence when reel mode is enabled)."""
        with self._lock:
            enabled = [item for item in self._library if item.enabled]
            if not enabled:
                raise EmptyMemeLibraryError(f"No enabled meme videos found in '{self._playback_cfg.memes_dir}'.")

            if preferred_tag:
                tagged = [item for item in enabled if preferred_tag.strip().lower() in item.tags]
                if tagged:
                    enabled = tagged

            if sequence_length is not None:
                target_count = max(1, sequence_length)
            elif self._engine_cfg.reel_mode_enabled:
                target_count = self._rng.randint(self._engine_cfg.reel_sequence_min, self._engine_cfg.reel_sequence_max)
            else:
                target_count = 1

            chosen_tier, pity_triggered = self._choose_tier(enabled, rarity_multipliers=rarity_multipliers)
            exclude = {self._last_played_key} if (len(enabled) > 1 and self._last_played_key is not None) else set()
            tier_pool = [i for i in enabled if i.rarity == chosen_tier and i.key not in exclude]
            if not tier_pool:
                tier_pool = [i for i in enabled if i.key not in exclude] or enabled

            first_item, cycle_reset = self._pick_item_from_pool(tier_pool)
            self._update_counters(first_item, first_item.rarity)
            selected: list[MemeItem] = [first_item]

            while len(selected) < target_count and len(enabled) > 1:
                reel_pool = [i for i in enabled if i.key != selected[-1].key]
                candidate_pool = [i for i in reel_pool if i.is_vertical] or reel_pool
                next_item, next_reset = self._pick_item_from_pool(candidate_pool)
                cycle_reset = cycle_reset or next_reset
                self._update_counters(next_item, next_item.rarity)
                selected.append(next_item)

            is_legendary = any(i.rarity == RarityTier.LEGENDARY for i in selected)
            banner_title = (
                self._playback_cfg.legendary_banner_text
                if (is_legendary and self._playback_cfg.show_legendary_banner)
                else (f"{selected[0].rarity.value.upper()} MEME!" if self._playback_cfg.show_rarity_banner else None)
            )
            selection = MemeSelection(tuple(selected), selected[0].rarity, pity_triggered, is_legendary, banner_title, cycle_reset)

        if self._event_bus is not None:
            self._event_bus.publish(
                "meme.selected",
                payload={
                    "names": [i.name for i in selection.items], "paths": [i.path for i in selection.items],
                    "rarity": selection.selected_tier.value, "is_legendary": selection.is_legendary,
                    "pity_triggered": selection.pity_triggered, "reel_count": len(selection.items),
                },
                source="meme_engine",
            )
            if selection.is_legendary:
                self._event_bus.publish(
                    "meme.legendary",
                    payload={"name": selection.primary.name, "banner_title": selection.banner_title or self._playback_cfg.legendary_banner_text},
                    source="meme_engine",
                )
        return selection
