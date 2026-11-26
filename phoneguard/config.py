"""Typed YAML configuration loading, merging, validation, and shared path/time helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import yaml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - used when PyYAML is not yet installed
    yaml = None  # type: ignore


class ConfigError(ValueError):
    """Raised when configuration syntax or values are invalid."""


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_directory(path: str | Path) -> Path:
    """Create a directory (and missing parents) if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def parse_source(raw: str | int) -> int | str:
    """Convert numeric strings like '0' into integers while keeping URLs/paths as strings."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    text = str(raw).strip()
    return int(text) if text.isdigit() else text


@dataclass(frozen=True)
class AppInfoConfig:
    name: str = "PhoneGuard Memes"
    environment: str = "development"


@dataclass(frozen=True)
class CameraConfig:
    source: int | str = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    loop_video_file: bool = True
    start_paused: bool = False
    reconnect_delay_sec: float = 2.0
    max_reconnect_delay_sec: float = 30.0
    read_timeout_sec: float = 5.0


@dataclass(frozen=True)
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    device: str = "auto"
    confidence_threshold: float = 0.45
    high_confidence_threshold: float = 0.72
    person_confidence_threshold: float = 0.35
    strategy: str = "hybrid"
    proximity_margin_ratio: float = 0.25
    person_upper_body_ratio: float = 0.75
    process_every_n_frames: int = 1
    input_size: int = 640
    roi: Optional[tuple[float, float, float, float]] = None
    confirm_frames: int = 8
    absence_timeout_sec: float = 3.0


@dataclass(frozen=True)
class RarityProbabilitiesConfig:
    common: float = 0.60
    rare: float = 0.25
    epic: float = 0.12
    legendary: float = 0.03


@dataclass(frozen=True)
class MemeEngineConfig:
    rarity_probabilities: RarityProbabilitiesConfig = field(default_factory=RarityProbabilitiesConfig)
    recent_history_size: int = 5
    recent_play_penalty: float = 0.25
    max_rarity_streak: int = 2
    pity_rare_plus_threshold: int = 5
    pity_epic_plus_threshold: int = 12
    cycle_before_repeat: bool = True
    metadata_file: str = "./memes/library.json"
    disabled_videos: tuple[str, ...] = ()
    reel_mode_enabled: bool = False
    reel_sequence_min: int = 2
    reel_sequence_max: int = 3


@dataclass(frozen=True)
class PlaybackConfig:
    memes_dir: str = "./memes"
    jackpot_dir: str = "./memes/jackpot"
    jackpot_chance: float = 0.05
    mode: str = "until_gone"
    cooldown_sec: float = 10.0
    monitor_index: int = 0
    volume: int = 85
    muted: bool = False
    fit_mode: str = "blur_pad"
    preferred_backend: str = "auto"
    show_rarity_banner: bool = True
    show_legendary_banner: bool = True
    legendary_banner_text: str = "LEGENDARY ENCOUNTER!"
    legendary_banner_sec: float = 2.5
    supported_extensions: tuple[str, ...] = (".mp4", ".mkv", ".webm", ".mov", ".gif")


@dataclass(frozen=True)
class GesturesConfig:
    enabled: bool = True
    hold_duration_sec: float = 0.7
    cooldown_sec: float = 2.0
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.60
    stability_frames: int = 3
    process_every_n_frames: int = 2
    like_score_delta: float = 0.25
    thumbs_up_action: str = "like"
    enabled_gestures: tuple[str, ...] = ("OPEN_PALM", "PEACE_SIGN", "FIST", "THUMBS_UP")


@dataclass(frozen=True)
class HeadPoseConfig:
    enabled: bool = False
    explicit_opt_in: bool = False
    yaw_threshold_deg: float = 20.0
    pitch_up_threshold_deg: float = 15.0
    pitch_down_threshold_deg: float = -15.0
    hold_duration_sec: float = 1.5
    cooldown_sec: float = 8.0
    stability_frames: int = 3
    process_every_n_frames: int = 3
    min_detection_confidence: float = 0.60
    min_tracking_confidence: float = 0.60
    emit_looking_down: bool = True
    emit_looking_away: bool = True
    emit_looking_forward: bool = False
    mapped_tag: Optional[str] = None
    rarity_boost_tier: Optional[str] = None
    rarity_boost_multiplier: float = 1.5


@dataclass(frozen=True)
class DashboardConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    allow_public_bind: bool = False
    language: str = "ar"
    max_upload_mb: int = 100
    thumbnails_dir: str = "./data/thumbnails"
    auto_watch_memes_dir: bool = True
    watch_interval_sec: float = 2.0
    privacy_blur_camera: bool = False
    privacy_hide_paths: bool = True


@dataclass(frozen=True)
class FocusConfig:
    focus_minutes: int = 25
    short_break_minutes: int = 5
    long_break_minutes: int = 15
    rounds_before_long_break: int = 4
    phone_behavior_during_focus: str = "gentle_reminder"
    break_fun_enabled: bool = True
    break_allow_memes: bool = True
    hotkey_toggle: str = "ctrl+shift+f"


@dataclass(frozen=True)
class DatabaseConfig:
    path: str = "./data/phoneguard.db"
    wal_mode: bool = True


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "./logs"
    max_bytes: int = 5_242_880
    backup_count: int = 3


@dataclass(frozen=True)
class AppConfig:
    """Root application configuration object."""

    app: AppInfoConfig = field(default_factory=AppInfoConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    meme_engine: MemeEngineConfig = field(default_factory=MemeEngineConfig)
    gestures: GesturesConfig = field(default_factory=GesturesConfig)
    head_pose: HeadPoseConfig = field(default_factory=HeadPoseConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    focus: FocusConfig = field(default_factory=FocusConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# --- Minimal fallback YAML parser & serializer (when PyYAML is not installed) ---

def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "Null", "NULL", "~", ""):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_scalar(part) for part in inner.split(",")] if inner else []
    try:
        return float(val) if "." in val else int(val)
    except ValueError:
        return val


def _strip_yaml_comment(line: str) -> str:
    in_single = in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _fallback_parse_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any] | list[Any]]] = [(-1, root)]
    lines = text.splitlines()

    for idx, raw_line in enumerate(lines):
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()

        container = stack[-1][1]
        if stripped.startswith("- "):
            if not isinstance(container, list):
                raise ConfigError(f"Unexpected list item at line {idx + 1}.")
            container.append(_parse_scalar(stripped[2:]))
            continue

        if ":" not in stripped or not isinstance(container, dict):
            raise ConfigError(f"Invalid YAML line {idx + 1}: {stripped}")

        key, rest = (part.strip() for part in stripped.split(":", 1))
        if rest == "":
            next_is_list = False
            for future in lines[idx + 1 :]:
                future_clean = _strip_yaml_comment(future).strip()
                if future_clean:
                    next_is_list = future_clean.startswith("- ")
                    break
            child: dict[str, Any] | list[Any] = [] if next_is_list else {}
            container[key] = child
            stack.append((indent, child))
        else:
            container[key] = _parse_scalar(rest)
    return root


def _parse_yaml_text(text: str, source_label: str) -> dict[str, Any]:
    if yaml is not None:
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML '{source_label}': {exc}") from exc
    else:
        loaded = _fallback_parse_yaml(text)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Top-level YAML in '{source_label}' must be a mapping.")
    return loaded


# --- Field parsers & validation ---

def _parse_roi(raw_roi: Any) -> Optional[tuple[float, float, float, float]]:
    if raw_roi is None:
        return None
    if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
        raise ConfigError("detection.roi must be null or a 4-item list [x1, y1, x2, y2].")
    try:
        coords = tuple(float(v) for v in raw_roi)
    except (TypeError, ValueError) as exc:
        raise ConfigError("detection.roi values must be numeric.") from exc
    x1, y1, x2, y2 = coords
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ConfigError("detection.roi must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0.")
    return coords  # type: ignore[return-value]


def _parse_extensions(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ConfigError("playback.supported_extensions must be a list.")
    return tuple(str(e).lower() if str(e).startswith(".") else f".{str(e).lower()}" for e in raw)


def _parse_str_tuple(raw: Any, field_name: str, *, upper: bool = False) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"{field_name} must be a list.")
    return tuple(str(x).strip().upper() if upper else str(x) for x in raw)


def _opt_str(raw: Any, *, lower: bool = False, strip_null: bool = False) -> Optional[str]:
    if raw is None or (strip_null and raw in ("", "null")):
        return None
    text = str(raw).strip()
    if strip_null and not text:
        return None
    return text.lower() if lower else text


def _build_section(cls: type[Any], raw: dict[str, Any], base: Any = None, parsers: Optional[dict[str, Callable[[Any], Any]]] = None) -> Any:
    """Populate a config dataclass from a dict, preserving defaults/base for omitted keys."""
    current = base if base is not None else cls()
    parsers = parsers or {}
    updates: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        val = raw[f.name]
        if f.name in parsers:
            updates[f.name] = parsers[f.name](val)
        else:
            cur_val = getattr(current, f.name)
            if isinstance(cur_val, bool):
                updates[f.name] = bool(val)
            elif isinstance(cur_val, int):
                updates[f.name] = int(val)
            elif isinstance(cur_val, float):
                updates[f.name] = float(val)
            elif isinstance(cur_val, str):
                updates[f.name] = str(val)
            else:
                updates[f.name] = val
    return replace(current, **updates)


def _section_parsers(base_meme: MemeEngineConfig) -> dict[str, dict[str, Callable[[Any], Any]]]:
    return {
        "camera": {"source": parse_source},
        "detection": {
            "model_path": lambda v: str(v).strip(),
            "device": lambda v: str(v).strip().lower(),
            "strategy": lambda v: str(v).strip().lower(),
            "roi": _parse_roi,
        },
        "playback": {
            "mode": lambda v: str(v).strip(),
            "fit_mode": lambda v: str(v).strip(),
            "preferred_backend": lambda v: str(v).strip().lower(),
            "supported_extensions": _parse_extensions,
        },
        "meme_engine": {
            "rarity_probabilities": lambda v: _parse_probs(v, base_meme.rarity_probabilities),
            "disabled_videos": lambda v: _parse_str_tuple(v, "meme_engine.disabled_videos"),
        },
        "gestures": {
            "enabled_gestures": lambda v: _parse_str_tuple(v, "gestures.enabled_gestures", upper=True),
        },
        "head_pose": {
            "mapped_tag": lambda v: _opt_str(v, strip_null=True),
            "rarity_boost_tier": lambda v: _opt_str(v, lower=True, strip_null=True),
        },
        "dashboard": {
            "host": lambda v: str(v).strip(),
            "language": lambda v: str(v).strip().lower(),
        },
        "focus": {
            "phone_behavior_during_focus": lambda v: str(v).strip().lower(),
            "hotkey_toggle": lambda v: str(v).strip().lower(),
        },
        "logging": {"level": lambda v: str(v).strip().upper()},
    }


def _parse_probs(raw: Any, base: RarityProbabilitiesConfig) -> RarityProbabilitiesConfig:
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise ConfigError("meme_engine.rarity_probabilities must be a YAML mapping.")
    return _build_section(RarityProbabilitiesConfig, raw, base=base)


def _check_range(val: float | int, low: Optional[float | int], high: Optional[float | int], msg: str) -> None:
    if (low is not None and val < low) or (high is not None and val > high):
        raise ConfigError(msg)


def _check_choice(val: Any, choices: set[Any], msg: str) -> None:
    if val not in choices:
        raise ConfigError(msg)


def validate_config(cfg: AppConfig) -> AppConfig:
    """Validate all configuration sections and raise ConfigError on invalid values."""
    if not cfg.app.name.strip():
        raise ConfigError("app.name must not be empty.")
    _check_choice(cfg.app.environment, {"development", "production", "test"}, "app.environment must be 'development', 'production', or 'test'.")

    _check_range(cfg.camera.width, 1, None, "camera.width and camera.height must be positive integers.")
    _check_range(cfg.camera.height, 1, None, "camera.width and camera.height must be positive integers.")
    _check_range(cfg.camera.fps, 1, None, "camera.fps must be a positive integer.")
    if cfg.camera.reconnect_delay_sec <= 0 or cfg.camera.max_reconnect_delay_sec < cfg.camera.reconnect_delay_sec:
        raise ConfigError("Invalid camera reconnect delay values.")
    if cfg.camera.read_timeout_sec <= 0:
        raise ConfigError("camera.read_timeout_sec must be > 0.")

    d = cfg.detection
    _check_range(d.confidence_threshold, 0.05, 0.99, "detection.confidence_threshold must be between 0.05 and 0.99.")
    _check_range(d.high_confidence_threshold, 0.05, 0.99, "detection.high_confidence_threshold must be between 0.05 and 0.99.")
    _check_range(d.person_confidence_threshold, 0.05, 0.99, "detection.person_confidence_threshold must be between 0.05 and 0.99.")
    _check_choice(d.device.lower(), {"auto", "cpu", "cuda"}, "detection.device must be 'auto', 'cpu', or 'cuda'.")
    _check_choice(d.strategy, {"proximity", "sustained", "hybrid"}, "detection.strategy must be 'proximity', 'sustained', or 'hybrid'.")
    _check_range(d.proximity_margin_ratio, 0.0, None, "detection.proximity_margin_ratio must be >= 0.0.")
    _check_range(d.person_upper_body_ratio, 0.1, 1.0, "detection.person_upper_body_ratio must be between 0.1 and 1.0.")
    _check_range(d.process_every_n_frames, 1, None, "detection.process_every_n_frames must be >= 1.")
    _check_range(d.input_size, 160, None, "detection.input_size must be >= 160.")
    _check_range(d.confirm_frames, 1, None, "detection.confirm_frames must be >= 1.")
    _check_range(d.absence_timeout_sec, 0.0, None, "detection.absence_timeout_sec must be >= 0.")

    p = cfg.playback
    _check_range(p.jackpot_chance, 0.0, 1.0, "playback.jackpot_chance must be between 0.0 and 1.0.")
    _check_choice(p.mode, {"until_gone", "play_once"}, "playback.mode must be 'until_gone' or 'play_once'.")
    _check_range(p.cooldown_sec, 0.0, None, "playback.cooldown_sec must be >= 0.")
    _check_range(p.monitor_index, 0, None, "playback.monitor_index must be >= 0.")
    _check_range(p.volume, 0, 100, "playback.volume must be between 0 and 100.")
    _check_choice(p.fit_mode, {"blur_pad", "contain", "cover"}, "playback.fit_mode must be 'blur_pad', 'contain', or 'cover'.")
    _check_choice(p.preferred_backend, {"auto", "vlc", "opencv"}, "playback.preferred_backend must be 'auto', 'vlc', or 'opencv'.")
    _check_range(p.legendary_banner_sec, 0.0, None, "playback.legendary_banner_sec must be >= 0.")
    if not p.supported_extensions:
        raise ConfigError("playback.supported_extensions must not be empty.")

    m = cfg.meme_engine
    tier_values = (m.rarity_probabilities.common, m.rarity_probabilities.rare, m.rarity_probabilities.epic, m.rarity_probabilities.legendary)
    if any(prob < 0.0 or prob > 1.0 for prob in tier_values):
        raise ConfigError("meme_engine.rarity_probabilities values must be between 0.0 and 1.0.")
    if abs(sum(tier_values) - 1.0) > 1e-4:
        raise ConfigError("meme_engine.rarity_probabilities must sum to 1.0.")
    _check_range(m.recent_history_size, 0, None, "meme_engine.recent_history_size must be >= 0.")
    _check_range(m.recent_play_penalty, 0.0, 1.0, "meme_engine.recent_play_penalty must be between 0.0 and 1.0.")
    _check_range(m.max_rarity_streak, 1, None, "meme_engine.max_rarity_streak must be >= 1.")
    _check_range(m.pity_rare_plus_threshold, 1, None, "meme_engine.pity_rare_plus_threshold must be >= 1.")
    _check_range(m.pity_epic_plus_threshold, 1, None, "meme_engine.pity_epic_plus_threshold must be >= 1.")
    if m.reel_sequence_min < 1 or m.reel_sequence_max < m.reel_sequence_min:
        raise ConfigError("meme_engine reel_sequence_min/max bounds are invalid.")

    g = cfg.gestures
    _check_range(g.hold_duration_sec, 0.0, None, "gestures.hold_duration_sec must be >= 0.")
    _check_range(g.cooldown_sec, 0.0, None, "gestures.cooldown_sec must be >= 0.")
    _check_range(g.min_detection_confidence, 0.05, 0.99, "gestures.min_detection_confidence must be between 0.05 and 0.99.")
    _check_range(g.min_tracking_confidence, 0.05, 0.99, "gestures.min_tracking_confidence must be between 0.05 and 0.99.")
    _check_range(g.stability_frames, 1, None, "gestures.stability_frames must be >= 1.")
    _check_range(g.process_every_n_frames, 1, None, "gestures.process_every_n_frames must be >= 1.")
    if g.like_score_delta <= 0:
        raise ConfigError("gestures.like_score_delta must be > 0.")
    _check_choice(g.thumbs_up_action, {"like", "replay", "like_and_replay"}, "gestures.thumbs_up_action must be 'like', 'replay', or 'like_and_replay'.")
    if any(name not in {"OPEN_PALM", "PEACE_SIGN", "FIST", "THUMBS_UP"} for name in g.enabled_gestures):
        raise ConfigError("gestures.enabled_gestures contains an unknown gesture name.")

    hp = cfg.head_pose
    if hp.enabled and not hp.explicit_opt_in:
        raise ConfigError("head_pose.explicit_opt_in must be true before enabling head pose estimation.")
    if hp.yaw_threshold_deg <= 0:
        raise ConfigError("head_pose.yaw_threshold_deg must be > 0.")
    if hp.pitch_up_threshold_deg <= 0 or hp.pitch_down_threshold_deg >= 0:
        raise ConfigError("head_pose pitch thresholds must be positive (up) and negative (down).")
    _check_range(hp.hold_duration_sec, 0.0, None, "head_pose hold_duration_sec and cooldown_sec must be >= 0.")
    _check_range(hp.cooldown_sec, 0.0, None, "head_pose hold_duration_sec and cooldown_sec must be >= 0.")
    _check_range(hp.stability_frames, 1, None, "head_pose stability_frames and process_every_n_frames must be >= 1.")
    _check_range(hp.process_every_n_frames, 1, None, "head_pose stability_frames and process_every_n_frames must be >= 1.")
    _check_range(hp.min_detection_confidence, 0.05, 0.99, "head_pose.min_detection_confidence must be between 0.05 and 0.99.")
    _check_range(hp.min_tracking_confidence, 0.05, 0.99, "head_pose.min_tracking_confidence must be between 0.05 and 0.99.")
    if hp.rarity_boost_tier is not None and hp.rarity_boost_tier not in {"common", "rare", "epic", "legendary"}:
        raise ConfigError("head_pose.rarity_boost_tier must be null or one of common/rare/epic/legendary.")
    _check_range(hp.rarity_boost_multiplier, 1.0, None, "head_pose.rarity_boost_multiplier must be >= 1.0.")

    db = cfg.dashboard
    host_norm = db.host.strip().lower()
    if not host_norm:
        raise ConfigError("dashboard.host must not be empty.")
    if host_norm not in {"127.0.0.1", "localhost", "::1"} and not db.allow_public_bind:
        raise ConfigError("dashboard.host must remain bound to localhost (127.0.0.1/localhost/::1) unless dashboard.allow_public_bind is true.")
    _check_range(db.port, 1, 65535, "dashboard.port must be between 1 and 65535.")
    _check_choice(db.language, {"ar", "en"}, "dashboard.language must be 'ar' or 'en'.")
    _check_range(db.max_upload_mb, 1, 2048, "dashboard.max_upload_mb must be between 1 and 2048.")
    if not db.thumbnails_dir.strip():
        raise ConfigError("dashboard.thumbnails_dir must not be empty.")
    _check_range(db.watch_interval_sec, 0.2, None, "dashboard.watch_interval_sec must be >= 0.2.")

    f = cfg.focus
    _check_range(f.focus_minutes, 1, 180, "focus.focus_minutes must be between 1 and 180.")
    _check_range(f.short_break_minutes, 1, 60, "focus.short_break_minutes must be between 1 and 60.")
    _check_range(f.long_break_minutes, 1, 120, "focus.long_break_minutes must be between 1 and 120.")
    _check_range(f.rounds_before_long_break, 1, 12, "focus.rounds_before_long_break must be between 1 and 12.")
    _check_choice(f.phone_behavior_during_focus, {"silent", "gentle_reminder"}, "focus.phone_behavior_during_focus must be 'silent' or 'gentle_reminder'.")

    if not cfg.database.path.strip():
        raise ConfigError("database.path must not be empty.")
    _check_choice(cfg.logging.level.upper(), {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}, "logging.level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
    _check_range(cfg.logging.max_bytes, 1024, None, "logging.max_bytes must be >= 1024.")
    _check_range(cfg.logging.backup_count, 0, None, "logging.backup_count must be >= 0.")
    return cfg


def update_config_from_dict(base_cfg: AppConfig, payload: dict[str, Any]) -> AppConfig:
    """Apply a nested section dictionary onto base_cfg and validate the result."""
    parsers = _section_parsers(base_cfg.meme_engine)
    updates: dict[str, Any] = {}
    try:
        for f in fields(AppConfig):
            if f.name not in payload:
                continue
            section_val = payload[f.name]
            if section_val is None:
                continue
            if not isinstance(section_val, dict):
                raise ConfigError(f"Section '{f.name}' must be a YAML mapping.")
            cur_section = getattr(base_cfg, f.name)
            updates[f.name] = _build_section(type(cur_section), section_val, base=cur_section, parsers=parsers.get(f.name))
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"Invalid configuration value type: {exc}") from exc

    return validate_config(replace(base_cfg, **updates))


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load configuration from a YAML file (or use defaults when None) and validate it."""
    if config_path is None:
        return validate_config(AppConfig())
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw_data = _parse_yaml_text(path.read_text(encoding="utf-8"), str(path))
    return update_config_from_dict(AppConfig(), raw_data)


def config_to_dict(cfg: AppConfig) -> dict[str, Any]:
    """Convert an AppConfig instance to a JSON/YAML-safe nested dictionary."""
    data = asdict(cfg)
    if data.get("detection", {}).get("roi") is not None:
        data["detection"]["roi"] = list(data["detection"]["roi"])
    for sec, key in (
        ("playback", "supported_extensions"),
        ("meme_engine", "disabled_videos"),
        ("gestures", "enabled_gestures"),
    ):
        data[sec][key] = list(data[sec][key])
    return data


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _dump_yaml_fallback(data: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    prefix = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(_dump_yaml_fallback(value, indent=indent + 2))
        elif isinstance(value, (list, tuple)):
            if not value or not all(not isinstance(item, (dict, list, tuple)) for item in value):
                lines.append(f"{prefix}{key}: []")
            else:
                lines.append(f"{prefix}{key}:")
                lines.extend(f"{prefix}  - {_format_yaml_scalar(item)}" for item in value)
        else:
            lines.append(f"{prefix}{key}: {_format_yaml_scalar(value)}")
    return "\n".join(lines)


def save_config(cfg: AppConfig, config_path: str | Path) -> Path:
    """Validate and persist an AppConfig object back to YAML."""
    payload = config_to_dict(validate_config(cfg))
    target = Path(config_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = (
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        if yaml is not None
        else _dump_yaml_fallback(payload) + "\n"
    )
    target.write_text(rendered, encoding="utf-8")
    return target
