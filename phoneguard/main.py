"""CLI entrypoint for PhoneGuard Memes."""

from __future__ import annotations

import argparse
import signal
import sys
from typing import Any, Optional

from phoneguard.app import PhoneGuardApp
from phoneguard.config import ConfigError, load_config, update_config_from_dict


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="phoneguard",
        description="PhoneGuard Memes (Camera, Computer Vision & Phone Detection)",
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--log-level", type=str, default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    parser.add_argument("--source", type=str, default=None, help="Camera source (index, RTSP/HTTP URL, or video path).")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model", type=str, default=None, help="YOLO model path (e.g. yolov8n.pt).")
    parser.add_argument("--confidence", type=float, default=None, help="Phone detection confidence (0.05..0.99).")
    parser.add_argument("--start-paused", action="store_true", help="Start with camera capture paused.")
    parser.add_argument("--mode", type=str, default=None, choices=["until_gone", "play_once"])
    parser.add_argument("--monitor", type=int, default=None, help="Target monitor index for fullscreen playback.")
    parser.add_argument("--volume", type=int, default=None, help="Playback volume (0..100).")
    parser.add_argument("--mute", action="store_true", help="Mute meme playback audio.")
    parser.add_argument("--backend", type=str, default=None, choices=["auto", "vlc", "opencv"])
    parser.add_argument("--reel", action="store_true", help="Enable 2-3 video reel sequence mode.")
    parser.add_argument("--no-gestures", action="store_true", help="Disable MediaPipe hand gesture controls.")
    parser.add_argument("--enable-head-pose", action="store_true", help="Opt in and enable head-pose events.")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable the local web dashboard.")
    parser.add_argument("--dashboard-only", action="store_true", help="Run only the local web dashboard.")
    parser.add_argument("--host", type=str, default=None, help="Dashboard bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Dashboard port (default: 8000).")
    parser.add_argument("--check-only", action="store_true", help="Verify services startup/shutdown and exit.")
    return parser.parse_args(argv)


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    raw_map: dict[str, dict[str, Any]] = {
        "camera": {"source": args.source, "start_paused": True if args.start_paused else None},
        "detection": {"device": args.device, "model_path": args.model, "confidence_threshold": args.confidence},
        "playback": {
            "mode": args.mode,
            "monitor_index": args.monitor,
            "volume": args.volume,
            "muted": True if args.mute else None,
            "preferred_backend": args.backend,
        },
        "meme_engine": {"reel_mode_enabled": True if args.reel else None},
        "gestures": {"enabled": False if args.no_gestures else None},
        "head_pose": {"enabled": True, "explicit_opt_in": True} if args.enable_head_pose else {},
        "dashboard": {"enabled": False if args.no_dashboard else None, "host": args.host, "port": args.port},
        "logging": {"level": args.log_level},
    }
    return {sec: {k: v for k, v in vals.items() if v is not None} for sec, vals in raw_map.items() if any(v is not None for v in vals.values())}


def run(argv: Optional[list[str]] = None) -> int:
    """Load configuration, start lifecycle/vision/playback services, and handle graceful shutdown."""
    args = parse_args(argv)
    try:
        cfg = update_config_from_dict(load_config(args.config), _cli_overrides(args))
    except ConfigError as exc:
        print(f"[ERROR] Configuration error: {exc}", file=sys.stderr)
        return 2

    enable_vision = not args.check_only and not args.dashboard_only
    enable_dashboard = not args.check_only and cfg.dashboard.enabled

    app = PhoneGuardApp(
        cfg,
        enable_vision=enable_vision,
        enable_playback=enable_vision,
        enable_dashboard=enable_dashboard,
        config_path=args.config,
    )

    def _on_signal(_signum: int, _frame: object) -> None:
        app.request_shutdown()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    with app:
        if not args.check_only:
            app.wait_for_shutdown()
    return 0


def main() -> None:
    """Console script entrypoint."""
    sys.exit(run())


if __name__ == "__main__":
    main()
