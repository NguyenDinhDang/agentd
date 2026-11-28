"""Playwright UI tester controlling Cốc Cốc browser strictly on local task workspace HTML files."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel


class BrowserTestResult(BaseModel):
    ok: bool
    browser_executable: str
    url: str
    page_title: str
    filled_email: str
    submitted: bool
    visible_result_text: str
    screenshot_path: str


class BrowserTester(Protocol):
    async def test_login_page(
        self,
        task_id: str,
        caller_workspace: Path,
        task_workspaces_root: Path,
        html_path: str,
        email: str,
        password: str,
    ) -> BrowserTestResult: ...

    async def abort_task_browsers(self, task_id: str) -> None: ...


def resolve_coccoc_executable(configured_path: str | None = None) -> Path:
    """Locates the Cốc Cốc browser executable on Windows."""
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "CocCoc" / "Browser" / "Application" / "browser.exe")

    candidates.extend(
        [
            Path(r"C:\Program Files\CocCoc\Browser\Application\browser.exe"),
            Path(r"C:\Program Files (x86)\CocCoc\Browser\Application\browser.exe"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Cốc Cốc browser executable not found in standard paths. "
        "Set AGENTD_COCCOC_PATH to browser.exe."
    )


def resolve_jailed_html_file(
    task_workspaces_root: Path,
    caller_workspace: Path,
    html_path: str,
) -> Path:
    """Ensures the HTML target strictly resides inside `.data/workspaces/<task_id>/`."""
    if html_path.startswith(("http://", "https://")):
        raise ValueError("Network URLs are forbidden; browser_test_login only opens local workspace HTML files.")

    root_resolved = task_workspaces_root.resolve()
    raw = Path(html_path)

    if raw.is_absolute():
        candidate = raw.resolve()
    else:
        direct = (caller_workspace / raw).resolve()
        if direct.is_file():
            candidate = direct
        else:
            # Search sibling agent workspaces within the SAME task (e.g. `coder` sub-agent's `login.html`)
            matches = [
                p.resolve()
                for p in root_resolved.rglob(raw.name)
                if p.is_file() and p.resolve().is_relative_to(root_resolved)
            ]
            if not matches:
                raise FileNotFoundError(
                    f"HTML file '{html_path}' not found inside task workspace {root_resolved}."
                )
            candidate = matches[0]

    if not candidate.is_relative_to(root_resolved):
        raise ValueError(
            f"Security violation: '{html_path}' resolves outside task workspace {root_resolved}."
        )
    if candidate.suffix.lower() not in (".html", ".htm"):
        raise ValueError(f"Only .html/.htm files are permitted (got '{candidate.name}').")
    if not candidate.is_file():
        raise FileNotFoundError(f"HTML file does not exist: {candidate}")
    return candidate


class CocCocBrowserTester:
    """Drives Cốc Cốc browser via Playwright with offline network route blocking."""

    def __init__(
        self,
        coccoc_path: str | None = None,
        headless: bool = False,
        slow_mo_ms: int = 400,
        typing_delay_ms: int = 90,
        hold_open_seconds: float = 5.0,
    ) -> None:
        self.coccoc_path = coccoc_path
        self.headless = headless
        self.slow_mo_ms = slow_mo_ms
        self.typing_delay_ms = typing_delay_ms
        self.hold_open_seconds = hold_open_seconds
        self._active_browsers: dict[str, list[Any]] = {}

    async def test_login_page(
        self,
        task_id: str,
        caller_workspace: Path,
        task_workspaces_root: Path,
        html_path: str,
        email: str,
        password: str,
    ) -> BrowserTestResult:
        from playwright.async_api import async_playwright

        target_html = resolve_jailed_html_file(
            task_workspaces_root=task_workspaces_root,
            caller_workspace=caller_workspace,
            html_path=html_path,
        )
        coccoc_exe = resolve_coccoc_executable(self.coccoc_path)
        file_uri = target_html.as_uri()
        caller_workspace.mkdir(parents=True, exist_ok=True)
        screenshot_file = (caller_workspace / "coccoc_login_test.png").resolve()

        launch_args = ["--new-window", "--start-maximized"] if not self.headless else []
        if os.name == "nt" and not self.headless:
            try:
                import ctypes

                ctypes.windll.user32.AllowSetForegroundWindow(-1)
            except Exception:
                pass

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                executable_path=str(coccoc_exe),
                headless=self.headless,
                slow_mo=self.slow_mo_ms,
                args=launch_args,
            )
            self._active_browsers.setdefault(task_id, []).append(browser)
            try:
                vp = None if not self.headless else {"width": 1100, "height": 760}
                context = await browser.new_context(viewport=vp, no_viewport=not self.headless)

                # Strict offline guard: block any non-file:// / non-data: network request!
                async def _offline_route(route: Any) -> None:
                    url = route.request.url
                    if url.startswith(("file://", "data:", "about:")):
                        await route.continue_()
                    else:
                        await route.abort("blockedbyclient")

                await context.route("**/*", _offline_route)
                page = await context.new_page()
                await page.goto(file_uri, wait_until="domcontentloaded")
                if not self.headless:
                    await page.bring_to_front()

                email_locator = page.locator(
                    'input[type="email"], input[name="email"], input[name="username"], #email, #username, input[type="text"]'
                ).first
                await email_locator.click()
                await email_locator.fill("")
                if self.typing_delay_ms > 0 and not self.headless:
                    await email_locator.press_sequentially(email, delay=self.typing_delay_ms)
                else:
                    await email_locator.fill(email)

                pwd_locator = page.locator(
                    'input[type="password"], input[name="password"], #password'
                ).first
                await pwd_locator.click()
                await pwd_locator.fill("")
                if self.typing_delay_ms > 0 and not self.headless:
                    await pwd_locator.press_sequentially(password, delay=self.typing_delay_ms)
                else:
                    await pwd_locator.fill(password)

                btn_locator = page.locator(
                    'button[type="submit"], input[type="submit"], button'
                ).first
                await btn_locator.click()

                if self.hold_open_seconds > 0:
                    await asyncio.sleep(self.hold_open_seconds)

                await page.screenshot(path=str(screenshot_file), full_page=True)
                title = await page.title()
                body_text = (await page.locator("body").inner_text()).strip()
                compact_text = " | ".join(line.strip() for line in body_text.splitlines() if line.strip())

                return BrowserTestResult(
                    ok=True,
                    browser_executable=str(coccoc_exe),
                    url=file_uri,
                    page_title=title,
                    filled_email=email,
                    submitted=True,
                    visible_result_text=compact_text[:400],
                    screenshot_path=screenshot_file.as_posix(),
                )
            finally:
                bucket = self._active_browsers.get(task_id, [])
                if browser in bucket:
                    bucket.remove(browser)
                try:
                    await browser.close()
                except Exception:
                    pass

    async def abort_task_browsers(self, task_id: str) -> None:
        browsers = list(self._active_browsers.pop(task_id, []))
        for b in browsers:
            try:
                await b.close()
            except Exception:
                pass
