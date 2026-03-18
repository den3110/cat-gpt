"""
Response completion detector - knows when ChatGPT has finished streaming.

Primary strategy: wait for the target assistant turn to show either:
- a copy button (text completion), or
- a generated image (image completion)

Fallback strategies:
1. Stop button lifecycle
2. Text stability polling
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from patchright.async_api import Page

from src.browser.human import idle_mouse_movement
from src.config import Config
from src.log import setup_logging
from src.selectors import Selectors

log = setup_logging("detector")


@dataclass
class ResponseTarget:
    """Identifies the assistant turn produced by the current request."""

    article_index: int
    assistant_turn_index: int
    completion_kind: str


async def get_assistant_turn_article_indices(page: Page) -> list[int]:
    """Return article indices that contain assistant content."""
    indices = await page.evaluate(
        """
        () => {
            const articles = Array.from(document.querySelectorAll('article'));
            const result = [];
            articles.forEach((article, idx) => {
                if (
                    article.matches('.agent-turn') ||
                    article.querySelector('[data-message-author-role="assistant"]') ||
                    article.querySelector('.agent-turn')
                ) {
                    result.push(idx);
                }
            });
            return result;
        }
        """
    )
    return [int(idx) for idx in (indices or [])]


async def count_assistant_messages(page: Page) -> int:
    """Count assistant turns on the page."""
    return len(await get_assistant_turn_article_indices(page))


async def _find_assistant_turn_article_index(
    page: Page,
    expected_msg_count: int | None,
) -> int | None:
    """Find the article index for the nth assistant turn (1-based)."""
    indices = await get_assistant_turn_article_indices(page)
    if expected_msg_count is None or expected_msg_count < 1:
        return indices[-1] if indices else None
    if len(indices) < expected_msg_count:
        return None
    return indices[expected_msg_count - 1]


async def _find_latest_assistant_turn_article_index(page: Page) -> int | None:
    indices = await get_assistant_turn_article_indices(page)
    return indices[-1] if indices else None


async def _build_response_target(
    page: Page,
    article_index: int | None,
    expected_msg_count: int | None,
    completion_kind: str,
) -> ResponseTarget | None:
    if article_index is None:
        return None

    if expected_msg_count and expected_msg_count > 0:
        assistant_turn_index = expected_msg_count - 1
    else:
        indices = await get_assistant_turn_article_indices(page)
        try:
            assistant_turn_index = indices.index(article_index)
        except ValueError:
            assistant_turn_index = max(len(indices) - 1, 0)

    return ResponseTarget(
        article_index=article_index,
        assistant_turn_index=assistant_turn_index,
        completion_kind=completion_kind,
    )


async def _get_turn_state(page: Page, article_index: int) -> dict:
    """Return whether a specific turn has a copy button or generated images."""
    state = await page.evaluate(
        """
        (articleIndex) => {
            const articles = Array.from(document.querySelectorAll('article'));
            const turn = articles[articleIndex];
            if (!turn) {
                return { exists: false, hasCopy: false, hasImage: false };
            }

            const hasCopy = !!turn.querySelector(
                'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
            );

            let hasImage = !!turn.querySelector('img[alt="Generated image"]');
            if (!hasImage && turn.querySelector('div[id^="image-"]')) {
                hasImage = true;
            }
            if (!hasImage) {
                const imgs = turn.querySelectorAll('img');
                for (const img of imgs) {
                    const width = img.naturalWidth || img.width || 0;
                    const src = img.currentSrc || img.src || '';
                    if (
                        width > 200 &&
                        (src.includes('backend-api/estuary') || src.includes('chatgpt.com'))
                    ) {
                        hasImage = true;
                        break;
                    }
                }
            }

            return { exists: true, hasCopy, hasImage };
        }
        """,
        article_index,
    )
    return state or {"exists": False, "hasCopy": False, "hasImage": False}


async def wait_for_response_complete(
    page: Page,
    expected_msg_count: int | None = None,
    timeout_ms: int | None = None,
) -> ResponseTarget | None:
    """Wait until ChatGPT finishes generating a response and return its turn."""
    timeout = timeout_ms or Config.RESPONSE_TIMEOUT
    log.info(f"Waiting for response (timeout: {timeout}ms)...")

    locate_timeout_ms = min(timeout, 30000)
    locate_elapsed_ms = 0
    target_article_index: int | None = None

    if expected_msg_count is not None:
        log.debug(f"Waiting for assistant message #{expected_msg_count}...")
    while locate_elapsed_ms < locate_timeout_ms and target_article_index is None:
        target_article_index = await _find_assistant_turn_article_index(
            page, expected_msg_count
        )
        if target_article_index is not None:
            log.debug(
                f"Target assistant turn located at article #{target_article_index}"
            )
            break
        await asyncio.sleep(0.5)
        locate_elapsed_ms += 500

    remaining_timeout = max(timeout - locate_elapsed_ms, 1000)
    primary_timeout = min(remaining_timeout, 120_000)
    target = await _wait_for_target_turn_completion(
        page=page,
        target_article_index=target_article_index,
        expected_msg_count=expected_msg_count,
        timeout_ms=primary_timeout,
    )
    if target is not None:
        log.info(f"Response complete - {target.completion_kind} detected")
        return target

    log.info("Primary turn detection timed out, trying stop-button strategy...")
    try:
        if await _wait_via_stop_button(page, timeout):
            target_article_index = target_article_index or await _find_assistant_turn_article_index(
                page, expected_msg_count
            )
            target_article_index = target_article_index or await _find_latest_assistant_turn_article_index(page)
            target = await _build_response_target(
                page,
                target_article_index,
                expected_msg_count,
                "stop_button",
            )
            if target is not None:
                return target
    except Exception as exc:
        log.debug(f"Stop button strategy failed: {exc}")

    copy_probe_timeout = min(max(timeout // 6, 15_000), 90_000)
    log.info("Trying copy-button probe fallback...")
    try:
        if await _wait_via_copy_button_probe(page, copy_probe_timeout, target_article_index):
            target_article_index = target_article_index or await _find_assistant_turn_article_index(
                page, expected_msg_count
            )
            target_article_index = target_article_index or await _find_latest_assistant_turn_article_index(page)
            target = await _build_response_target(
                page,
                target_article_index,
                expected_msg_count,
                "copy_button_probe",
            )
            if target is not None:
                return target
    except Exception as exc:
        log.debug(f"Copy-button probe strategy failed: {exc}")

    log.info("Falling back to text-stability detection...")
    try:
        text_stability_timeout = min(timeout, 60_000)
        if await _wait_via_text_stability(page, text_stability_timeout, target_article_index):
            target_article_index = target_article_index or await _find_assistant_turn_article_index(
                page, expected_msg_count
            )
            target_article_index = target_article_index or await _find_latest_assistant_turn_article_index(page)
            target = await _build_response_target(
                page,
                target_article_index,
                expected_msg_count,
                "text_stability",
            )
            if target is not None:
                return target
    except Exception as exc:
        log.error(f"All strategies failed: {exc}")

    return None


async def _wait_for_target_turn_completion(
    page: Page,
    target_article_index: int | None,
    expected_msg_count: int | None,
    timeout_ms: int,
) -> ResponseTarget | None:
    """Wait for copy or image completion signals on the target turn only."""
    elapsed = 0.0
    poll_interval = 1.0
    heartbeat = 10

    while elapsed * 1000 < timeout_ms:
        if target_article_index is None:
            target_article_index = await _find_assistant_turn_article_index(
                page, expected_msg_count
            )

        if target_article_index is not None:
            state = await _get_turn_state(page, target_article_index)
            if state.get("exists"):
                if state.get("hasCopy"):
                    log.debug(
                        f"Copy button detected in target article #{target_article_index}"
                    )
                    return await _build_response_target(
                        page,
                        target_article_index,
                        expected_msg_count,
                        "copy_button",
                    )
                if state.get("hasImage"):
                    await asyncio.sleep(1.5)
                    log.debug(
                        f"Generated image detected in target article #{target_article_index}"
                    )
                    return await _build_response_target(
                        page,
                        target_article_index,
                        expected_msg_count,
                        "image",
                    )

        if elapsed > 0 and elapsed % heartbeat == 0:
            log.debug(f"Still waiting for target turn completion... ({int(elapsed)}s)")
            await idle_mouse_movement(page)

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.warning(f"Target turn did not complete after {int(elapsed)}s")
    return None


async def _wait_via_stop_button(page: Page, timeout_ms: int) -> bool:
    """Wait for the stop button to appear and then disappear."""
    stop_selector = ", ".join(Selectors.STOP_BUTTON)
    log.debug("Waiting for stop button to appear...")

    try:
        await page.wait_for_selector(stop_selector, state="visible", timeout=15000)
        log.info("Stop button appeared - response is streaming")
    except Exception:
        log.debug("Stop button never appeared (short response or selector changed)")
        return False

    log.debug("Waiting for stop button to disappear...")
    heartbeat_interval = 10
    elapsed = 0

    while elapsed * 1000 < timeout_ms:
        try:
            await page.wait_for_selector(
                stop_selector,
                state="hidden",
                timeout=heartbeat_interval * 1000,
            )
            log.info("Stop button disappeared - streaming done")
            return True
        except Exception:
            elapsed += heartbeat_interval
            log.debug(f"Still streaming... ({elapsed}s elapsed)")
            await idle_mouse_movement(page)

    log.warning(f"Timed out after {elapsed}s waiting for stop button")
    return False


async def _has_copy_button_available(
    page: Page,
    article_index: int | None = None,
) -> bool:
    """Check whether the target or latest assistant turn already exposes a copy button."""
    return bool(
        await page.evaluate(
            """
            (articleIndex) => {
                const hasCopyButton = (root) => {
                    if (!root) return false;
                    return !!root.querySelector(
                        'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
                    );
                };

                const articles = Array.from(document.querySelectorAll('article'));
                if (articleIndex !== null && articleIndex !== undefined) {
                    const target = articles[articleIndex] || null;
                    if (hasCopyButton(target)) {
                        return true;
                    }
                }

                let assistantEl = null;
                for (const selector of [
                    "div[data-message-author-role='assistant']",
                    "[data-message-author-role='assistant']",
                    "div.agent-turn",
                ]) {
                    const nodes = Array.from(document.querySelectorAll(selector));
                    if (nodes.length) {
                        assistantEl = nodes[nodes.length - 1];
                        break;
                    }
                }

                if (!assistantEl) {
                    return false;
                }

                let container = assistantEl;
                for (let i = 0; i < 10; i += 1) {
                    if (!container?.parentElement) break;
                    container = container.parentElement;
                    if (
                        container.tagName === "ARTICLE" ||
                        container.getAttribute("data-testid")?.includes("conversation-turn")
                    ) {
                        break;
                    }
                }

                return hasCopyButton(container);
            }
            """,
            article_index,
        )
    )


async def _wait_via_copy_button_probe(
    page: Page,
    timeout_ms: int,
    article_index: int | None = None,
) -> bool:
    """Poll for a copy button before falling back to slow text-stability waits."""
    elapsed = 0.0
    poll_interval = 1.0

    while elapsed * 1000 < timeout_ms:
        try:
            if await _has_copy_button_available(page, article_index):
                log.info("Copy button appeared on the latest assistant turn")
                return True
        except Exception as exc:
            log.debug(f"Copy button probe error: {exc}")

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.debug(f"Copy button probe timed out after {int(elapsed)}s")
    return False


async def _wait_via_text_stability(
    page: Page,
    timeout_ms: int,
    article_index: int | None = None,
) -> bool:
    """Poll a turn until its text stops changing for 5 consecutive seconds."""
    js_code = """
    (articleIndex) => {
        const articles = Array.from(document.querySelectorAll('article'));
        let turn = null;

        if (articleIndex !== null && articleIndex !== undefined) {
            turn = articles[articleIndex] || null;
        }

        if (!turn) {
            const assistantTurns = articles.filter((article) =>
                article.matches('.agent-turn') ||
                article.querySelector('[data-message-author-role="assistant"]') ||
                article.querySelector('.agent-turn')
            );
            turn = assistantTurns[assistantTurns.length - 1] || null;
        }

        if (!turn) {
            return null;
        }

        return turn.innerText || turn.textContent || '';
    }
    """

    stable_count = 0
    required_stable = 5
    last_text = ""
    elapsed = 0.0
    poll_interval = 1.0

    while elapsed * 1000 < timeout_ms:
        try:
            current_text = await page.evaluate(js_code, article_index)
            if current_text is None:
                stable_count = 0
            elif current_text == last_text and len(current_text) > 0:
                stable_count += 1
                log.debug(f"Text stable ({stable_count}/{required_stable})")
                if stable_count >= required_stable:
                    log.info("Response text stabilized - complete")
                    return True
            else:
                stable_count = 0
                last_text = current_text
        except Exception as exc:
            log.debug(f"Polling error: {exc}")

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.warning(f"Text stability timed out after {int(elapsed)}s")
    return False


async def _click_copy_button_in_article(page: Page, article_index: int) -> bool:
    """Click the copy button in a specific article."""
    return bool(
        await page.evaluate(
            """
            (articleIndex) => {
                const articles = Array.from(document.querySelectorAll('article'));
                const turn = articles[articleIndex];
                if (!turn) {
                    return false;
                }
                const button = turn.querySelector(
                    'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
                );
                if (!button) {
                    return false;
                }
                button.click();
                return true;
            }
            """,
            article_index,
        )
    )


async def extract_last_response_via_copy(
    page: Page,
    target: ResponseTarget | None = None,
) -> str:
    """Extract assistant response text using the turn's copy button when possible."""
    log.debug("Attempting extraction via copy button...")

    try:
        await page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        await page.evaluate("navigator.clipboard.writeText('')")

        if target is not None and await _click_copy_button_in_article(
            page, target.article_index
        ):
            await asyncio.sleep(0.8)
            content = await page.evaluate("navigator.clipboard.readText()")
            if content and content.strip():
                log.info(f"Extracted via copy button (targeted): {len(content)} chars")
                return content.strip()
            log.debug("Clipboard empty after targeted copy button click")

        last_assistant = None
        for selector in Selectors.ASSISTANT_MESSAGE:
            elements = await page.query_selector_all(selector)
            if elements:
                last_assistant = elements[-1]
                break

        if not last_assistant:
            agents = await page.query_selector_all(".agent-turn")
            if agents:
                last_assistant = agents[-1]

        if last_assistant:
            copy_button = await page.evaluate(
                """
                (assistantEl) => {
                    let container = assistantEl;
                    for (let i = 0; i < 10; i++) {
                        if (!container.parentElement) break;
                        container = container.parentElement;
                        if (
                            container.tagName === 'ARTICLE' ||
                            container.getAttribute('data-testid')?.includes('conversation-turn')
                        ) {
                            break;
                        }
                    }
                    const btn = container.querySelector(
                        'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
                    );
                    if (btn) {
                        btn.click();
                        return true;
                    }
                    return false;
                }
                """,
                last_assistant,
            )

            if copy_button:
                await asyncio.sleep(0.8)
                content = await page.evaluate("navigator.clipboard.readText()")
                if content and content.strip():
                    log.info(f"Extracted via copy button (scoped): {len(content)} chars")
                    return content.strip()
                log.debug("Clipboard empty after scoped copy button click")

        for selector in Selectors.COPY_BUTTON:
            buttons = await page.query_selector_all(selector)
            if not buttons:
                continue
            for btn in reversed(buttons):
                await page.evaluate("navigator.clipboard.writeText('')")
                await page.evaluate("button => button.click()", btn)
                await asyncio.sleep(0.8)
                content = await page.evaluate("navigator.clipboard.readText()")
                if content and content.strip():
                    log.info(f"Extracted via copy button (fallback): {len(content)} chars")
                    return content.strip()

    except Exception as exc:
        log.warning(f"Copy button extraction failed: {exc}")

    log.info("Falling back to DOM text extraction...")
    return await _extract_via_dom(page, target)


async def _extract_via_dom(
    page: Page,
    target: ResponseTarget | None = None,
) -> str:
    """Fallback extraction using DOM text from the targeted or latest turn."""
    if target is not None:
        try:
            text = await page.evaluate(
                """
                (articleIndex) => {
                    const articles = Array.from(document.querySelectorAll('article'));
                    const turn = articles[articleIndex];
                    if (!turn) {
                        return '';
                    }
                    return (turn.innerText || '').trim();
                }
                """,
                target.article_index,
            )
            if text:
                log.debug(f"Extracted via DOM (target article): {len(text)} chars")
                return text
        except Exception:
            pass

    for selector in Selectors.ASSISTANT_MARKDOWN:
        try:
            elements = await page.query_selector_all(selector)
            if elements:
                last = elements[-1]
                text = await last.inner_text()
                if text and text.strip():
                    log.debug(f"Extracted via DOM ({selector}): {len(text)} chars")
                    return text.strip()
        except Exception:
            continue

    for selector in Selectors.ASSISTANT_MESSAGE:
        try:
            elements = await page.query_selector_all(selector)
            if elements:
                last = elements[-1]
                text = await last.inner_text()
                if text and text.strip():
                    log.debug(f"Extracted via DOM ({selector}): {len(text)} chars")
                    return text.strip()
        except Exception:
            continue

    try:
        agents = await page.query_selector_all(".agent-turn")
        if agents:
            last = agents[-1]
            text = await last.inner_text()
            if text and text.strip():
                log.debug(f"Extracted via DOM (.agent-turn): {len(text)} chars")
                return text.strip()
    except Exception:
        pass

    try:
        text = await page.evaluate(
            """
            () => {
                const articles = document.querySelectorAll('article');
                if (articles.length === 0) return '';
                const last = articles[articles.length - 1];
                return (last.innerText || '').trim();
            }
            """
        )
        if text:
            log.debug(f"Extracted via DOM (last article): {len(text)} chars")
            return text
    except Exception:
        pass

    log.error("Could not extract any assistant response")
    return ""


extract_last_response = extract_last_response_via_copy
