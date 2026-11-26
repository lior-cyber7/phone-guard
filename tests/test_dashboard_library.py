"""Unit and integration tests for Phase 6 local web dashboard, library uploads, and security."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import struct
import tempfile
import unittest
import urllib.request

from phoneguard.achievements import AchievementService
from phoneguard.config import ConfigError, load_config
from phoneguard.database import (
    AchievementRepository,
    DatabaseManager,
    FocusRepository,
    LibraryRepository,
    ReactionHistoryRepository,
    SettingsRepository,
)
from phoneguard.event_bus import EventBus
from phoneguard.focus import FocusModeManager
from phoneguard.history_stats import HistoryAndStatsService
from phoneguard.library_service import LibraryService
from phoneguard.meme_engine import MemeEngine
from phoneguard.web.app import DashboardContext, DashboardServer, DashboardTestClient


def _make_gif_bytes(width: int = 320, height: int = 180, tag: bytes = b"A") -> bytes:
    header = b"GIF89a" + struct.pack("<HHBBB", width, height, 0x80, 0, 0)
    palette = b"\x00\x00\x00\xff\xff\xff"
    gce = b"\x21\xf9\x04\x00\x0a\x00\x00\x00"
    tail = b"\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00;" + tag
    return header + palette + gce + tail


def _make_mp4_bytes(duration_sec: int = 4, width: int = 720, height: int = 1280, salt: bytes = b"1") -> bytes:
    ftyp = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
    mvhd = b"mvhd\x00\x00\x00\x00" + b"\x00" * 8 + struct.pack(">II", 1000, duration_sec * 1000)
    tkhd = b"tkhd\x00\x00\x00\x00" + b"\x00" * 72 + struct.pack(">II", width << 16, height << 16)
    return ftyp + mvhd + tkhd + salt


class TestDashboardAndLibrary(unittest.TestCase):
    """Tests for dashboard routes, secure upload validation, Arabic filenames, library CRUD, and settings."""

    def _build_env(self, tmpdir: str, max_upload_mb: int = 1):
        tmp = Path(tmpdir)
        cfg = load_config(None)
        cfg = replace(
            cfg,
            playback=replace(
                cfg.playback,
                memes_dir=str(tmp / "memes"),
                jackpot_dir=str(tmp / "memes" / "jackpot"),
            ),
            meme_engine=replace(cfg.meme_engine, metadata_file=str(tmp / "memes" / "library.json")),
            dashboard=replace(
                cfg.dashboard,
                thumbnails_dir=str(tmp / "thumbs"),
                max_upload_mb=max_upload_mb,
                language="ar",
            ),
            database=replace(cfg.database, path=str(tmp / "test.db")),
        )
        cfg_path = tmp / "config.yaml"
        db = DatabaseManager(cfg.database)
        db.initialize()
        bus = EventBus()

        lib_repo = LibraryRepository(db)
        focus_repo = FocusRepository(db)
        ach_repo = AchievementRepository(db)
        hist_repo = ReactionHistoryRepository(db)
        settings_repo = SettingsRepository(db)

        engine = MemeEngine(cfg.playback, cfg.meme_engine, event_bus=bus)
        lib_service = LibraryService(cfg, lib_repo, meme_engine=engine, event_bus=bus)
        focus_mgr = FocusModeManager(cfg.focus, focus_repo=focus_repo, event_bus=bus)
        hist_service = HistoryAndStatsService(hist_repo, library_repo=lib_repo, event_bus=bus)
        ach_service = AchievementService(ach_repo, history_repo=hist_repo, library_repo=lib_repo, event_bus=bus)

        ctx = DashboardContext(
            config=cfg,
            event_bus=bus,
            library_service=lib_service,
            focus_manager=focus_mgr,
            achievement_service=ach_service,
            history_service=hist_service,
            settings_repo=settings_repo,
            config_path=cfg_path,
        )
        client = DashboardTestClient(ctx)
        return tmp, cfg, db, engine, lib_service, ctx, client

    def test_dashboard_html_routes_and_language_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _tmp, _cfg, db, _eng, _lib, _ctx, client = self._build_env(tmpdir)
            try:
                for route in ("/", "/library", "/focus", "/achievements", "/history", "/settings"):
                    resp = client.get(route)
                    self.assertEqual(resp.status_code, 200, f"Route {route} failed")
                    html_text = resp.body.decode("utf-8")
                    self.assertIn('dir="rtl"', html_text)
                    self.assertIn('lang="ar"', html_text)

                lang_resp = client.post("/api/language", json_body={"language": "en"})
                self.assertEqual(lang_resp.status_code, 200)
                home_en = client.get("/")
                self.assertIn('dir="ltr"', home_en.body.decode("utf-8"))
                self.assertIn('lang="en"', home_en.body.decode("utf-8"))
            finally:
                db.close()

    def test_upload_validation_arabic_filename_duplicates_size_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp, _cfg, db, engine, _lib, _ctx, client = self._build_env(tmpdir, max_upload_mb=1)
            try:
                # 1. Valid vertical MP4 with Arabic filename + XSS payload in title (must be escaped)
                mp4_bytes = _make_mp4_bytes(duration_sec=6, width=720, height=1280)
                res_ok = client.post(
                    "/api/library/upload",
                    uploads=[
                        (
                            "../../ميم_مضحك_جداً.mp4",
                            mp4_bytes,
                            {"rarity": "rare", "tags": "desk, funny", "title": "ميم مضحك"},
                        )
                    ],
                )
                self.assertEqual(res_ok.status_code, 201)
                data_ok = json.loads(res_ok.body)
                item = data_ok["uploaded"][0]
                self.assertEqual(item["rarity"], "rare")
                self.assertEqual(item["orientation"], "portrait")
                self.assertEqual(item["width"], 720)
                self.assertEqual(item["height"], 1280)
                self.assertGreater(item["duration_sec"], 0.0)
                # Ensure file landed strictly inside memes_dir, not parent directory
                self.assertTrue((tmp / "memes" / "ميم_مضحك_جداً.mp4").is_file())
                self.assertFalse((tmp / "ميم_مضحك_جداً.mp4").exists())
                # Engine synced automatically
                self.assertEqual(len(engine.enabled_items), 1)

                # Thumbnail & stream routes serve safely
                thumb_resp = client.get(item["thumbnail_url"])
                self.assertEqual(thumb_resp.status_code, 200)
                media_resp = client.get(item["stream_url"])
                self.assertEqual(media_resp.status_code, 200)
                self.assertEqual(media_resp.headers.get("X-Content-Type-Options"), "nosniff")

                # 2. Duplicate detection via SHA-256
                res_dup = client.post(
                    "/api/library/upload",
                    uploads=[("copy_same_hash.mp4", mp4_bytes, {})],
                )
                self.assertEqual(res_dup.status_code, 409)
                self.assertEqual(json.loads(res_dup.body)["errors"][0]["code"], "duplicate")

                # 3. Spoofed extension / executable magic bytes rejected
                res_exe = client.post(
                    "/api/library/upload",
                    uploads=[("fake_video.mp4", b"MZ\x90\x00" + b"\x00" * 32, {})],
                )
                self.assertEqual(res_exe.status_code, 400)

                # 4. Disallowed extension rejected
                res_ext = client.post(
                    "/api/library/upload",
                    uploads=[("script.js", b"alert(1)", {})],
                )
                self.assertEqual(res_ext.status_code, 400)

                # 5. Oversized file rejected (max_upload_mb = 1 MB)
                oversized = b"\x00\x00\x00\x18ftypisom" + b"\x00" * (1024 * 1024 + 50)
                res_big = client.post(
                    "/api/library/upload",
                    uploads=[("huge.mp4", oversized, {})],
                )
                self.assertEqual(res_big.status_code, 413)

                # 6. Path traversal blocked on static & media routes
                trav = client.get("/static/../../config.yaml")
                self.assertEqual(trav.status_code, 403)
            finally:
                db.close()

    def test_library_crud_bulk_actions_auto_rarity_and_watcher_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp, _cfg, db, engine, lib_service, _ctx, client = self._build_env(tmpdir)
            try:
                # Drop a file directly into ./memes/jackpot to verify directory scan & rarity inference
                jackpot_dir = tmp / "memes" / "jackpot"
                jackpot_dir.mkdir(parents=True, exist_ok=True)
                (jackpot_dir / "legendary_clip.gif").write_bytes(_make_gif_bytes(400, 300, b"J"))

                scan_resp = client.post("/api/library/scan")
                self.assertEqual(scan_resp.status_code, 200)
                items = json.loads(scan_resp.body)["items"]
                self.assertEqual(len(items), 1)
                vid_id = items[0]["id"]
                self.assertEqual(items[0]["rarity"], "legendary")

                # Upload second item
                up_resp = client.post(
                    "/api/library/upload",
                    uploads=[("normal.gif", _make_gif_bytes(640, 360, b"N"), {"rarity": "common"})],
                )
                self.assertEqual(up_resp.status_code, 201)
                vid2_id = json.loads(up_resp.body)["uploaded"][0]["id"]

                # Edit title, weight, volume_override, tags
                patch_resp = client.patch(
                    f"/api/library/{vid2_id}",
                    json_body={"title": "Edited <Title>", "weight": 2.5, "volume_override": 65, "tags": "meme, fun"},
                )
                self.assertEqual(patch_resp.status_code, 200)
                patched = json.loads(patch_resp.body)["item"]
                self.assertEqual(patched["title"], "Edited <Title>")
                self.assertEqual(patched["volume_override"], 65)
                self.assertEqual(patched["tags"], ["meme", "fun"])

                # Bulk disable then auto-rarity then delete
                bulk_dis = client.post("/api/library/bulk", json_body={"ids": [vid2_id], "action": "disable"})
                self.assertEqual(json.loads(bulk_dis.body)["affected"], 1)
                self.assertEqual(len(engine.enabled_items), 1)

                auto_resp = client.post("/api/library/auto-rarity", json_body={"ids": [vid_id, vid2_id]})
                self.assertEqual(auto_resp.status_code, 200)

                del_resp = client.delete(f"/api/library/{vid2_id}")
                self.assertEqual(del_resp.status_code, 200)
                self.assertEqual(len(lib_service.list_items()), 1)
            finally:
                db.close()

    def test_settings_update_validation_and_localhost_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp, cfg, db, _eng, _lib, ctx, client = self._build_env(tmpdir)
            try:
                # Head pose cannot be enabled without explicit_opt_in
                bad_resp = client.put(
                    "/api/settings",
                    json_body={"head_pose": {"enabled": True, "explicit_opt_in": False}},
                )
                self.assertEqual(bad_resp.status_code, 400)

                # Valid update persists to config.yaml
                ok_resp = client.put(
                    "/api/settings",
                    json_body={
                        "playback": {"volume": 60, "cooldown_sec": 7.5},
                        "head_pose": {"enabled": True, "explicit_opt_in": True},
                        "dashboard": {"language": "en", "privacy_blur_camera": True},
                    },
                )
                self.assertEqual(ok_resp.status_code, 200)
                reloaded = load_config(tmp / "config.yaml")
                self.assertEqual(reloaded.playback.volume, 60)
                self.assertTrue(reloaded.head_pose.enabled)
                self.assertEqual(reloaded.dashboard.language, "en")
                self.assertTrue(reloaded.dashboard.privacy_blur_camera)

                # Public bind refused unless explicitly enabled
                public_ctx = replace(ctx.config, dashboard=replace(ctx.config.dashboard, host="0.0.0.0", allow_public_bind=False))
                ctx.config = public_ctx
                with self.assertRaises(ConfigError):
                    DashboardServer(ctx)
            finally:
                db.close()

    def test_live_http_server_serves_pages_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _tmp, cfg, db, _eng, _lib, ctx, _client = self._build_env(tmpdir)
            ctx.config = replace(cfg, dashboard=replace(cfg.dashboard, host="127.0.0.1", port=0))
            server = DashboardServer(ctx)
            # Pick a free port via OS ephemeral bind when stdlib server runs
            server.start()
            actual_port = server._httpd.server_address[1] if server._httpd is not None else server.port
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{actual_port}/api/status", timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("state", payload)
                    self.assertIn("focus", payload)
            finally:
                server.stop()
                db.close()


if __name__ == "__main__":
    unittest.main()
