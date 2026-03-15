"""
ChatGPT client - core interaction logic.

Sends messages, waits for responses, manages conversations.
Handles selector fallbacks and integrates human-like behavior.
"""

from __future__ import annotations

import asyncio
import re
import time

from patchright.async_api import Page

from src.browser.human import human_click, human_type, random_delay
from src.chatgpt.detector import (
    ResponseTarget,
    count_assistant_messages,
    extract_last_response_via_copy,
    wait_for_response_complete,
)
from src.chatgpt.image_handler import extract_images_from_response
from src.chatgpt.models import ChatResponse
from src.config import Config
from src.log import setup_logging
from src.selectors import Selectors

log = setup_logging("chatgpt_client")


class ChatGPTClient:
    """High-level client for interacting with the ChatGPT web interface."""

    def __init__(self, page: Page) -> None:
        self._page = page

    @property
    def page(self) -> Page:
        return self._page

    async def send_message(
        self,
        text: str,
        image_paths: list[str] | None = None,
        file_paths: list[str] | None = None,
    ) -> ChatResponse:
        """Send a message to ChatGPT and return the completed response."""
        all_attachments = (image_paths or []) + (file_paths or [])
        log.info(
            f"Sending message ({len(text)} chars, {len(all_attachments)} attachments): {text[:80]}..."
        )
        start_time = time.time()

        pre_count = await count_assistant_messages(self._page)
        log.debug(f"Assistant messages before send: {pre_count}")

        await random_delay(500, 1200)

        if all_attachments:
            await self._upload_files(all_attachments)

        input_selector = await self._find_selector(Selectors.CHAT_INPUT, "chat input")
        if not input_selector:
            raise RuntimeError("Could not find chat input element")

        await human_type(self._page, input_selector, text)
        await random_delay(300, 600)

        sent = await self._click_send()
        if not sent:
            log.info("Send button not found, trying Enter key")
            await self._page.keyboard.press("Enter")

        log.info("Waiting for ChatGPT response...")
        expected_count = pre_count + 1
        target = await wait_for_response_complete(
            self._page,
            expected_msg_count=expected_count,
        )
        if target is None:
            log.warning("Response may not be complete (timeout)")

        await asyncio.sleep(1.0)

        images = await extract_images_from_response(self._page, target)
        has_images = len(images) > 0

        if has_images:
            response_text = await self._extract_image_turn_text(target)
            log.info(f"Response contains {len(images)} generated image(s)")
            for img in images:
                source_label = img.source_kind or "unknown_source"
                log.info(
                    f"  Image: {img.alt or img.prompt_title} -> {img.local_path} ({source_label})"
                )
        else:
            response_text = await extract_last_response_via_copy(self._page, target)

        elapsed_ms = int((time.time() - start_time) * 1000)
        thread_id = self._extract_thread_id()

        log.info(
            f"Response received ({elapsed_ms}ms, {len(response_text)} chars"
            f"{f', {len(images)} images' if has_images else ''}): "
            f"{response_text[:80]}..."
        )

        return ChatResponse(
            message=response_text,
            thread_id=thread_id,
            response_time_ms=elapsed_ms,
            images=images,
            has_images=has_images,
        )

    async def new_chat(self) -> None:
        """Start a new conversation by navigating to the home page."""
        log.info("Starting new chat...")
        await self._page.goto(Config.CHATGPT_URL, wait_until="domcontentloaded")
        await asyncio.sleep(3)

        for selector in Selectors.CHAT_INPUT:
            try:
                await self._page.wait_for_selector(
                    selector,
                    timeout=10000,
                    state="visible",
                )
                log.debug(f"Chat input ready: {selector}")
                break
            except Exception:
                continue

        await random_delay(500, 1000)
        log.info("New chat started (navigated to home)")

    async def navigate_to_thread(self, thread_id: str) -> None:
        """Navigate to an existing conversation thread."""
        url = f"{Config.CHATGPT_URL}/c/{thread_id}"
        log.info(f"Navigating to thread: {thread_id}")
        await self._page.goto(url, wait_until="domcontentloaded")
        await random_delay(1500, 3000)
        log.info(f"Thread {thread_id} loaded")

    async def get_current_thread_url(self) -> str:
        """Get the current page URL."""
        return self._page.url

    async def list_threads(self) -> list[dict]:
        """Scrape the sidebar for recent conversation threads."""
        threads = []
        for selector in Selectors.SIDEBAR_THREAD_LINKS:
            try:
                elements = await self._page.query_selector_all(selector)
                for el in elements:
                    href = await el.get_attribute("href") or ""
                    title = (await el.inner_text()).strip()
                    match = re.search(r"/c/([a-f0-9-]+)", href)
                    if match:
                        threads.append(
                            {
                                "id": match.group(1),
                                "title": title,
                                "url": f"{Config.CHATGPT_URL}{href}",
                            }
                        )
                if threads:
                    break
            except Exception as exc:
                log.debug(f"Sidebar scrape with {selector} failed: {exc}")

        log.info(f"Found {len(threads)} threads in sidebar")
        return threads

    async def _extract_image_turn_text(
        self,
        target: ResponseTarget | None = None,
    ) -> str:
        """Extract descriptive text from an image response turn."""
        article_index = target.article_index if target is not None else None
        text = await self._page.evaluate(
            """
            (articleIndex) => {
                const articles = Array.from(document.querySelectorAll('article'));
                let turn = null;

                if (articleIndex !== null && articleIndex !== undefined) {
                    turn = articles[articleIndex] || null;
                }
                if (!turn && articles.length) {
                    turn = articles[articles.length - 1];
                }
                if (!turn) {
                    return '';
                }

                const parts = [];
                for (const span of turn.querySelectorAll('span')) {
                    const text = (span.innerText || '').trim();
                    if (
                        text &&
                        text.length > 3 &&
                        text.length < 300 &&
                        !text.includes('ChatGPT') &&
                        !text.includes('said')
                    ) {
                        parts.push(text);
                    }
                }
                if (parts.length) {
                    return parts.join(' ');
                }

                const fullText = (turn.innerText || '').trim();
                return fullText.replace(/^ChatGPT said:\s*/i, '').trim();
            }
            """,
            article_index,
        )
        return text or ""

    async def _find_selector(self, selectors: list[str], name: str) -> str | None:
        """Try each selector in order and return the first visible match."""
        for selector in selectors:
            try:
                el = await self._page.wait_for_selector(
                    selector,
                    timeout=Config.SELECTOR_TIMEOUT,
                    state="visible",
                )
                if el:
                    log.debug(f"Found {name} via: {selector}")
                    return selector
            except Exception:
                log.debug(f"Selector miss for {name}: {selector}")
                continue

        log.warning(f"No working selector found for: {name}")
        return None

    async def _click_send(self) -> bool:
        """Try to click the send button using selector fallbacks."""
        selector = await self._find_selector(Selectors.SEND_BUTTON, "send button")
        if selector:
            await human_click(self._page, selector)
            log.debug("Send button clicked")
            return True
        return False

    async def _upload_files(self, file_paths: list[str]) -> None:
        """Upload files to ChatGPT's input area."""
        from pathlib import Path

        valid_paths = []
        for path_text in file_paths:
            path = Path(path_text)
            if path.exists() and path.is_file():
                valid_paths.append(str(path.resolve()))
            else:
                log.warning(f"File not found, skipping: {path_text}")

        if not valid_paths:
            log.warning("No valid files to upload")
            return

        log.info(f"Uploading {len(valid_paths)} file(s)...")

        file_input = None
        for selector in Selectors.FILE_UPLOAD_INPUT:
            try:
                elements = await self._page.query_selector_all(selector)
                if elements:
                    file_input = elements[0]
                    log.debug(f"Found file input: {selector}")
                    break
            except Exception:
                continue

        if file_input:
            await file_input.set_input_files(valid_paths)
            log.info(f"Set {len(valid_paths)} file(s) on file input")
        else:
            log.info("No file input found via selectors, trying broad input[type=file]")
            try:
                await self._page.set_input_files("input[type='file']", valid_paths)
                log.info(f"Set {len(valid_paths)} file(s) via broad selector")
            except Exception as exc:
                log.error(f"Failed to upload files: {exc}")
                raise RuntimeError(f"Could not upload files: {exc}")

        await asyncio.sleep(3)
        if len(valid_paths) > 1:
            await asyncio.sleep(len(valid_paths))
        log.info("File upload complete")

    def _extract_thread_id(self) -> str:
        """Extract the thread ID from the current URL."""
        url = self._page.url
        match = re.search(r"/c/([a-f0-9-]+)", url)
        return match.group(1) if match else ""
