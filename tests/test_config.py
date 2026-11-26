"""Unit tests for typed YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from phoneguard.config import (
    AppConfig,
    ConfigError,
    load_config,
    parse_source,
    validate_config,
)


class TestConfigLoadingAndValidation(unittest.TestCase):
    """Tests for configuration defaults, YAML loading, and validation rules."""

    def test_load_default_config_without_file(self) -> None:
        cfg = load_config(None)
        self.assertIsInstance(cfg, AppConfig)
        self.assertEqual(cfg.app.name, "PhoneGuard Memes")
        self.assertEqual(cfg.camera.source, 0)
        self.assertEqual(cfg.detection.strategy, "hybrid")
        self.assertEqual(cfg.playback.mode, "until_gone")
        self.assertTrue(cfg.database.wal_mode)
        self.assertEqual(cfg.logging.level, "INFO")

    def test_load_workspace_config_yaml(self) -> None:
        repo_config = Path(__file__).resolve().parent.parent / "config.yaml"
        cfg = load_config(repo_config)
        self.assertEqual(cfg.app.environment, "development")
        self.assertEqual(cfg.camera.width, 1280)
        self.assertEqual(cfg.camera.height, 720)
        self.assertEqual(cfg.detection.confirm_frames, 8)
        self.assertEqual(cfg.playback.supported_extensions, (".mp4", ".mkv", ".webm", ".mov", ".gif"))
        self.assertEqual(cfg.dashboard.host, "127.0.0.1")
        self.assertEqual(cfg.dashboard.port, 8000)
        self.assertEqual(cfg.dashboard.language, "ar")
        self.assertEqual(cfg.focus.focus_minutes, 25)
        self.assertEqual(cfg.focus.rounds_before_long_break, 4)

    def test_load_custom_yaml_with_roi_and_url_source(self) -> None:
        yaml_text = """
app:
  name: "Custom Guard"
  environment: "test"
camera:
  source: "http://192.168.1.50:8080/video"
  width: 640
  height: 480
detection:
  device: "cpu"
  strategy: "sustained"
  roi: [0.1, 0.2, 0.9, 0.8]
playback:
  mode: "play_once"
  volume: 50
  supported_extensions:
    - "mp4"
    - ".GIF"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "custom.yaml"
            cfg_path.write_text(yaml_text, encoding="utf-8")
            cfg = load_config(cfg_path)

        self.assertEqual(cfg.app.name, "Custom Guard")
        self.assertEqual(cfg.app.environment, "test")
        self.assertEqual(cfg.camera.source, "http://192.168.1.50:8080/video")
        self.assertEqual(cfg.detection.roi, (0.1, 0.2, 0.9, 0.8))
        self.assertEqual(cfg.playback.supported_extensions, (".mp4", ".gif"))

    def test_missing_config_file_raises_config_error(self) -> None:
        with self.assertRaises(ConfigError):
            load_config("non_existent_config_file.yaml")

    def test_invalid_section_type_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "bad_section.yaml"
            cfg_path.write_text("camera: not_a_mapping\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(cfg_path)

    def test_invalid_thresholds_and_enums_raise_config_error(self) -> None:
        base = load_config(None)

        bad_cases = [
            replace(base, app=replace(base.app, name="   ")),
            replace(base, app=replace(base.app, environment="staging")),
            replace(base, camera=replace(base.camera, width=0)),
            replace(base, camera=replace(base.camera, fps=0)),
            replace(base, camera=replace(base.camera, reconnect_delay_sec=10.0, max_reconnect_delay_sec=5.0)),
            replace(base, detection=replace(base.detection, confidence_threshold=1.5)),
            replace(base, detection=replace(base.detection, person_confidence_threshold=0.0)),
            replace(base, detection=replace(base.detection, device="tpu")),
            replace(base, detection=replace(base.detection, strategy="magic")),
            replace(base, detection=replace(base.detection, proximity_margin_ratio=-0.1)),
            replace(base, detection=replace(base.detection, person_upper_body_ratio=1.5)),
            replace(base, detection=replace(base.detection, input_size=64)),
            replace(base, playback=replace(base.playback, jackpot_chance=1.2)),
            replace(base, playback=replace(base.playback, mode="loop_forever")),
            replace(base, playback=replace(base.playback, volume=105)),
            replace(base, playback=replace(base.playback, fit_mode="stretch_me")),
            replace(base, playback=replace(base.playback, preferred_backend="mpv")),
            replace(base, playback=replace(base.playback, supported_extensions=())),
            replace(
                base,
                meme_engine=replace(
                    base.meme_engine,
                    rarity_probabilities=replace(base.meme_engine.rarity_probabilities, common=0.9),
                ),
            ),
            replace(base, meme_engine=replace(base.meme_engine, recent_play_penalty=1.5)),
            replace(base, meme_engine=replace(base.meme_engine, max_rarity_streak=0)),
            replace(base, meme_engine=replace(base.meme_engine, reel_sequence_min=4, reel_sequence_max=2)),
            replace(base, gestures=replace(base.gestures, thumbs_up_action="delete_all")),
            replace(base, gestures=replace(base.gestures, enabled_gestures=("UNKNOWN",))),
            replace(base, gestures=replace(base.gestures, like_score_delta=0.0)),
            replace(base, head_pose=replace(base.head_pose, enabled=True, explicit_opt_in=False)),
            replace(base, head_pose=replace(base.head_pose, yaw_threshold_deg=0.0)),
            replace(base, head_pose=replace(base.head_pose, pitch_down_threshold_deg=5.0)),
            replace(base, head_pose=replace(base.head_pose, rarity_boost_tier="mythic")),
            replace(base, dashboard=replace(base.dashboard, host="0.0.0.0", allow_public_bind=False)),
            replace(base, dashboard=replace(base.dashboard, port=0)),
            replace(base, dashboard=replace(base.dashboard, language="fr")),
            replace(base, dashboard=replace(base.dashboard, max_upload_mb=0)),
            replace(base, focus=replace(base.focus, focus_minutes=0)),
            replace(base, focus=replace(base.focus, rounds_before_long_break=0)),
            replace(base, focus=replace(base.focus, phone_behavior_during_focus="alarm")),
            replace(base, database=replace(base.database, path="  ")),
            replace(base, logging=replace(base.logging, level="TRACE")),
            replace(base, logging=replace(base.logging, max_bytes=128)),
            replace(base, logging=replace(base.logging, backup_count=-1)),
        ]

        for bad_cfg in bad_cases:
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ConfigError):
                    validate_config(bad_cfg)

    def test_invalid_roi_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "bad_roi.yaml"
            cfg_path.write_text("detection:\n  roi: [0.6, 0.2, 0.4, 0.9]\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(cfg_path)

    def test_parse_source_numeric_vs_url(self) -> None:
        self.assertEqual(parse_source("0"), 0)
        self.assertEqual(parse_source(" 2 "), 2)
        self.assertEqual(parse_source(1), 1)
        self.assertEqual(parse_source("rtsp://127.0.0.1:554/stream"), "rtsp://127.0.0.1:554/stream")


if __name__ == "__main__":
    unittest.main()
