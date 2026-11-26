"""Local web dashboard package (FastAPI + Jinja2 with stdlib compatibility)."""

from __future__ import annotations

from phoneguard.web.app import DashboardContext, DashboardServer, create_dashboard_app

__all__ = ["DashboardContext", "DashboardServer", "create_dashboard_app"]
