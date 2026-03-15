"""
Image handler - extracts generated images from a targeted assistant turn.

This module:
1. Collects image metadata from the response turn produced by the current request
2. Waits for the visible image candidate to stabilize so we do not capture a stale or transitional asset
3. Prefers the turn's exact download asset when available
4. Falls back to the rendered DOM image before using a raw preview fetch
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urlparse

from patchright.async_api import Page

from src.chatgpt.detector import ResponseTarget
from src.chatgpt.models import ImageInfo
from src.config import Config
from src.log import setup_logging

log = setup_logging("image_handler")

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
_IMAGE_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _sanitize_filename_hint(filename_hint: str, fallback_key: str = "") -> str:
    hint = filename_hint.strip()
    if not hint:
        base = fallback_key or str(int(time.time()))
        return hashlib.md5(base.encode("utf-8")).hexdigest()[:12]

    if hint.lower().startswith("generated image:"):
        hint = hint.split(":", 1)[1].strip()

    safe_name = re.sub(r"[^\w\s-]", "", hint)[:60].strip()
    safe_name = re.sub(r"\s+", "_", safe_name)
    return safe_name or hashlib.md5(hint.encode("utf-8")).hexdigest()[:12]


def _pick_extension(content_type: str = "", filename: str = "", url: str = "") -> str:
    normalized_type = content_type.split(";", 1)[0].strip().lower()
    if normalized_type in _IMAGE_MIME_TO_EXT:
        return _IMAGE_MIME_TO_EXT[normalized_type]

    candidate_name = filename.strip()
    if candidate_name:
        suffix = Path(candidate_name).suffix.lower()
        if suffix in _IMAGE_EXTENSIONS:
            return suffix

    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix in _IMAGE_EXTENSIONS:
        return suffix

    return ".png"


def _is_valid_image_payload(content_type: str = "", filename: str = "", url: str = "") -> bool:
    normalized_type = content_type.split(";", 1)[0].strip().lower()
    if normalized_type.startswith("image/"):
        return True
    return _pick_extension(content_type, filename, url) in _IMAGE_EXTENSIONS


def _build_output_path(filename_hint: str, extension: str, fallback_key: str = "") -> Path:
    Config.ensure_dirs()
    safe_name = _sanitize_filename_hint(filename_hint, fallback_key=fallback_key)
    ts = int(time.time())
    return Config.IMAGES_DIR / f"{safe_name}_{ts}{extension}"


def _clean_title(title: str, alt: str) -> str:
    cleaned = (title or "").strip()
    if cleaned:
        return cleaned
    cleaned_alt = (alt or "").strip()
    if cleaned_alt.lower().startswith("generated image:"):
        return cleaned_alt.split(":", 1)[1].strip()
    return cleaned_alt


def _decode_data_url(data_url: str) -> tuple[str, bytes] | None:
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        return None

    try:
        header, b64_data = data_url.split(",", 1)
        content_type = header[5:].split(";", 1)[0].strip().lower()
        raw_bytes = base64.b64decode(b64_data)
    except Exception:
        return None

    if not raw_bytes:
        return None

    return content_type, raw_bytes


def _write_image_bytes(
    raw_bytes: bytes,
    filename_hint: str,
    *,
    content_type: str = "",
    filename_seed: str = "",
    url: str = "",
    source_kind: str,
    fallback_key: str = "",
) -> str:
    if not raw_bytes:
        return ""

    extension = _pick_extension(content_type, filename_seed, url)
    local_path = _build_output_path(
        filename_hint,
        extension,
        fallback_key=fallback_key or url or filename_seed or str(time.time()),
    )
    local_path.write_bytes(raw_bytes)

    size_kb = len(raw_bytes) / 1024
    log.info(f"Image saved via {source_kind}: {local_path} ({size_kb:.1f} KB)")
    return str(local_path)


async def _fetch_as_data_url(page: Page, url: str) -> dict | None:
    if not url:
        return None

    payload = await page.evaluate(
        """
        async (resourceUrl) => {
            try {
                const response = await fetch(resourceUrl, { credentials: 'include' });
                if (!response.ok) {
                    return {
                        ok: false,
                        status: response.status,
                        contentType: response.headers.get('content-type') || '',
                        dataUrl: '',
                    };
                }

                const blob = await response.blob();
                const reader = new FileReader();
                const dataUrl = await new Promise((resolve) => {
                    reader.onloadend = () => resolve(reader.result || '');
                    reader.readAsDataURL(blob);
                });

                return {
                    ok: true,
                    status: response.status,
                    contentType: response.headers.get('content-type') || blob.type || '',
                    dataUrl,
                };
            } catch (error) {
                return {
                    ok: false,
                    status: 0,
                    contentType: '',
                    dataUrl: '',
                    error: String(error),
                };
            }
        }
        """,
        url,
    )
    return payload or None


async def _download_via_fetch(
    page: Page,
    url: str,
    filename_hint: str,
    source_kind: str,
    filename_seed: str = "",
) -> str:
    payload = await _fetch_as_data_url(page, url)
    if not payload or not payload.get("ok"):
        if payload:
            log.warning(
                f"Fetch failed for {source_kind}: status={payload.get('status')} url={url[:120]}"
            )
        return ""

    data_url = payload.get("dataUrl", "")
    decoded = _decode_data_url(data_url)
    if decoded is None:
        log.warning(f"Fetch returned invalid data URL for {source_kind}: {url[:120]}")
        return ""

    content_type, raw_bytes = decoded
    if not _is_valid_image_payload(content_type, filename_seed, url):
        log.warning(
            f"Rejected non-image payload for {source_kind}: content-type={content_type!r}"
        )
        return ""

    return _write_image_bytes(
        raw_bytes,
        filename_hint,
        content_type=content_type,
        filename_seed=filename_seed,
        url=url,
        source_kind=source_kind,
        fallback_key=url,
    )


async def _download_via_turn_click(
    page: Page,
    article_index: int,
    control_index: int,
    filename_hint: str,
) -> str:
    if article_index < 0:
        return ""

    try:
        async with page.expect_download(timeout=12000) as download_info:
            clicked = await page.evaluate(
                """
                ({ articleIndex, controlIndex }) => {
                    const articles = Array.from(document.querySelectorAll('article'));
                    const turn = articles[articleIndex];
                    if (!turn) {
                        return false;
                    }

                    const isVisible = (el) => {
                        if (!el) {
                            return false;
                        }
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return (
                            style.display !== 'none' &&
                            style.visibility !== 'hidden' &&
                            Number(style.opacity || '1') > 0.01 &&
                            rect.width > 2 &&
                            rect.height > 2
                        );
                    };

                    const controls = Array.from(
                        turn.querySelectorAll('a, button, [role="button"], [role="menuitem"]')
                    ).filter((el) => {
                        const label = [
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('title') || '',
                            el.getAttribute('download') || '',
                            el.getAttribute('data-testid') || '',
                            el.innerText || '',
                            el.textContent || '',
                        ].join(' ').toLowerCase();
                        return isVisible(el) && (
                            el.hasAttribute('download') ||
                            label.includes('download') ||
                            label.includes('save image') ||
                            label.includes('save')
                        );
                    });

                    const control = controls[controlIndex] || controls[0];
                    if (!control) {
                        return false;
                    }

                    control.scrollIntoView({ block: 'center', inline: 'center' });
                    control.click();
                    return true;
                }
                """,
                {"articleIndex": article_index, "controlIndex": control_index},
            )
            if not clicked:
                return ""

        download = await download_info.value
        suggested_filename = getattr(download, "suggested_filename", "") or ""
        extension = _pick_extension("", suggested_filename, "")
        local_path = _build_output_path(
            filename_hint or suggested_filename,
            extension,
            fallback_key=f"{article_index}:{control_index}:{time.time()}",
        )
        await download.save_as(str(local_path))

        if not local_path.exists() or local_path.stat().st_size == 0:
            log.warning("Turn download produced an empty file")
            return ""

        log.info(
            f"Image saved via exact_download_click: {local_path} ({local_path.stat().st_size / 1024:.1f} KB)"
        )
        return str(local_path)
    except Exception as exc:
        log.warning(f"Exact download click failed: {exc}")
        return ""


async def _download_via_container_action(
    page: Page,
    article_index: int,
    img_data: dict,
    filename_hint: str,
) -> str:
    if article_index < 0:
        return ""

    container_id = str(img_data.get("container_id", ""))
    container_order = int(img_data.get("container_order", -1) or -1)

    try:
        async with page.expect_download(timeout=12000) as download_info:
            clicked = await page.evaluate(
                """
                ({ articleIndex, containerId, containerOrder }) => {
                    const articles = Array.from(document.querySelectorAll('article'));
                    const turn = articles[articleIndex];
                    if (!turn) {
                        return false;
                    }

                    let container = null;
                    if (containerId) {
                        container = turn.querySelector('[id="' + containerId + '"]');
                    }
                    if (!container && containerOrder >= 0) {
                        container = Array.from(
                            turn.querySelectorAll("div[id^='image-'], [class*='imagegen'], figure")
                        )[containerOrder] || null;
                    }
                    if (!container) {
                        return false;
                    }

                    const isVisible = (el) => {
                        if (!el) {
                            return false;
                        }
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return (
                            style.display !== 'none' &&
                            style.visibility !== 'hidden' &&
                            Number(style.opacity || '1') > 0.01 &&
                            rect.width > 2 &&
                            rect.height > 2
                        );
                    };

                    const containerRect = container.getBoundingClientRect();
                    const controls = Array.from(
                        container.querySelectorAll('a, button, [role="button"], [role="menuitem"]')
                    )
                        .filter(isVisible)
                        .map((el, index) => {
                            const rect = el.getBoundingClientRect();
                            const area = Math.max(1, rect.width * rect.height);
                            const label = [
                                el.getAttribute('aria-label') || '',
                                el.getAttribute('title') || '',
                                el.getAttribute('download') || '',
                                el.getAttribute('data-testid') || '',
                                el.innerText || '',
                                el.textContent || '',
                            ].join(' ').toLowerCase();
                            const distance = Math.hypot(containerRect.right - rect.right, containerRect.bottom - rect.bottom);
                            const nearRight = rect.right >= containerRect.right - Math.max(48, containerRect.width * 0.3);
                            const nearBottom = rect.bottom >= containerRect.bottom - Math.max(48, containerRect.height * 0.3);
                            const score =
                                (el.hasAttribute('download') ? 8e6 : 0) +
                                ((label.includes('download') || label.includes('save')) ? 6e6 : 0) +
                                (nearRight ? 2e6 : 0) +
                                (nearBottom ? 2e6 : 0) +
                                (area <= 8000 ? 5e5 : 0) -
                                distance * 100 -
                                area +
                                index;
                            return { el, score };
                        })
                        .sort((left, right) => right.score - left.score);

                    const control = controls[0]?.el;
                    if (!control) {
                        return false;
                    }

                    control.scrollIntoView({ block: 'center', inline: 'center' });
                    control.click();
                    return true;
                }
                """,
                {
                    "articleIndex": article_index,
                    "containerId": container_id,
                    "containerOrder": container_order,
                },
            )
            if not clicked:
                return ""

        download = await download_info.value
        suggested_filename = getattr(download, "suggested_filename", "") or ""
        extension = _pick_extension("", suggested_filename, "")
        local_path = _build_output_path(
            filename_hint or suggested_filename,
            extension,
            fallback_key=f"container-download:{article_index}:{container_id}:{container_order}:{time.time()}",
        )
        await download.save_as(str(local_path))

        if not local_path.exists() or local_path.stat().st_size == 0:
            log.warning("Container action download produced an empty file")
            return ""

        log.info(
            f"Image saved via container_download_click: {local_path} ({local_path.stat().st_size / 1024:.1f} KB)"
        )
        return str(local_path)
    except Exception as exc:
        log.warning(f"Container action download failed: {exc}")
        return ""

async def _capture_container_screenshot(
    page: Page,
    article_index: int,
    img_data: dict,
    filename_hint: str,
) -> str:
    if article_index < 0:
        return ""

    container_id = str(img_data.get("container_id", ""))
    container_order = int(img_data.get("container_order", -1) or -1)
    img_width = int(img_data.get("width", 0) or 0)
    img_height = int(img_data.get("height", 0) or 0)
    article = page.locator("article").nth(article_index)

    locator = None
    if container_id:
        candidate = article.locator(f"[id='{container_id}']").first
        if await candidate.count():
            locator = candidate

    if locator is None and container_order >= 0:
        candidate = article.locator("div[id^='image-'], [class*='imagegen'], figure").nth(container_order)
        if await candidate.count():
            locator = candidate

    if locator is None:
        return ""

    hidden_handles = []
    try:
        await locator.scroll_into_view_if_needed()
        handle = await locator.element_handle()
        if handle is None:
            return ""

        hidden_handles = await page.evaluate(
            """
            (container) => {
                let counter = 0;
                const hidden = [];
                const markAndHide = (el, prefix) => {
                    const marker = `${prefix}-${counter++}`;
                    el.setAttribute('data-catgpt-hidden-marker', marker);
                    hidden.push({
                        marker,
                        visibility: el.style.visibility || '',
                        opacity: el.style.opacity || '',
                        pointerEvents: el.style.pointerEvents || '',
                    });
                    el.style.visibility = 'hidden';
                    el.style.opacity = '0';
                    el.style.pointerEvents = 'none';
                };

                const controls = Array.from(
                    container.querySelectorAll('button, a, [role="button"], [role="menuitem"]')
                );
                controls.forEach((el) => markAndHide(el, 'control'));

                const overlays = Array.from(document.body.querySelectorAll('*')).filter((el) => {
                    if (container.contains(el) || el.contains(container)) {
                        return false;
                    }
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    if (
                        style.display === 'none' ||
                        style.visibility === 'hidden' ||
                        Number(style.opacity || '1') <= 0.01 ||
                        rect.width <= 2 ||
                        rect.height <= 2
                    ) {
                        return false;
                    }

                    const text = (el.innerText || '').trim();
                    const aria = (el.getAttribute('aria-label') || '').trim();
                    return (
                        text.includes('Memory full') ||
                        text.includes('Ask anything') ||
                        aria.includes('Ask anything') ||
                        aria.includes('Send prompt') ||
                        el.id === 'prompt-textarea' ||
                        el.matches('form') ||
                        !!el.querySelector('#prompt-textarea')
                    );
                });
                overlays.forEach((el) => markAndHide(el, 'overlay'));
                return hidden;
            }
            """,
            handle,
        )

        box = await locator.bounding_box()
        if not box:
            return ""

        clip_width = max(float(box.get("width", 0.0)), 1.0)
        clip_height = max(float(box.get("height", 0.0)), 1.0)
        if img_width > 0 and img_height > 0:
            clip_height = min(clip_height, clip_width * (img_height / img_width))

        stable_hits = 0
        last_digest = ""
        last_bytes = b""
        best_bytes = b""
        best_size = 0
        elapsed_ms = 0
        min_wait_ms = 8000
        timeout_ms = 18000

        while elapsed_ms < timeout_ms:
            png_bytes = await page.screenshot(
                clip={
                    "x": float(box.get("x", 0.0)),
                    "y": float(box.get("y", 0.0)),
                    "width": clip_width,
                    "height": clip_height,
                },
                animations="disabled",
            )
            if png_bytes:
                digest = hashlib.md5(png_bytes).hexdigest()
                if digest == last_digest:
                    stable_hits += 1
                else:
                    stable_hits = 0
                    last_digest = digest
                last_bytes = png_bytes
                if len(png_bytes) >= best_size:
                    best_bytes = png_bytes
                    best_size = len(png_bytes)
                log.info(
                    "Rendered container sample: article=%s container=%r bytes=%s stable_hits=%s elapsed_ms=%s",
                    article_index,
                    container_id or container_order,
                    len(png_bytes),
                    stable_hits,
                    elapsed_ms,
                )
                if stable_hits >= 2 and elapsed_ms >= min_wait_ms:
                    break
            await asyncio.sleep(1.0)
            elapsed_ms += 1000

        final_bytes = last_bytes or best_bytes
        if not final_bytes:
            return ""


        local_path = Path(
            _write_image_bytes(
                final_bytes,
                filename_hint,
                content_type="image/png",
                filename_seed="rendered_container.png",
                source_kind="rendered_container_screenshot",
                fallback_key=f"container:{article_index}:{container_id}:{container_order}:{time.time()}",
            )
        )
        if not local_path.exists() or local_path.stat().st_size == 0:
            return ""

        return str(local_path)
    except Exception as exc:
        log.warning(f"Rendered container screenshot failed: {exc}")
        return ""
    finally:
        if hidden_handles:
            try:
                await page.evaluate(
                    """
                    (hidden) => {
                        hidden.forEach((entry) => {
                            const el = document.querySelector(
                                `[data-catgpt-hidden-marker="${entry.marker}"]`
                            );
                            if (!el) {
                                return;
                            }
                            el.style.visibility = entry.visibility;
                            el.style.opacity = entry.opacity;
                            el.style.pointerEvents = entry.pointerEvents;
                            el.removeAttribute('data-catgpt-hidden-marker');
                        });
                    }
                    """,
                    hidden_handles,
                )
            except Exception:
                pass


async def _resolve_current_preview_url(
    page: Page,
    article_index: int,
    group_key: str,
    preview_url: str,
) -> str:
    if article_index < 0:
        return ""

    result = await page.evaluate(
        """
        ({ articleIndex, groupKey, previewUrl }) => {
            const articles = Array.from(document.querySelectorAll('article'));
            const turn = articles[articleIndex];
            if (!turn) {
                return '';
            }

            const parseNumber = (value, fallback = 0) => {
                const num = Number(value);
                return Number.isFinite(num) ? num : fallback;
            };

            const blurAmount = (filter) => {
                const match = String(filter || '').match(/blur\(([^)]+)px\)/i);
                return match ? parseNumber(match[1], 0) : 0;
            };

            const visibilityStats = (el) => {
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return {
                    style,
                    rect,
                    visible:
                        style.display !== 'none' &&
                        style.visibility !== 'hidden' &&
                        parseNumber(style.opacity, 1) > 0.01 &&
                        rect.width > 2 &&
                        rect.height > 2,
                };
            };

            const containerRefs = [];
            const getContainerInfo = (img) => {
                const container =
                    img.closest('div[id^="image-"]') ||
                    img.closest('[class*="imagegen"]') ||
                    img.closest('figure') ||
                    img.parentElement;
                if (!container) {
                    return { key: '', order: -1 };
                }
                let order = containerRefs.indexOf(container);
                if (order === -1) {
                    containerRefs.push(container);
                    order = containerRefs.length - 1;
                }
                const rawId = container.id || `${container.tagName.toLowerCase()}-${order}`;
                return { key: `container:${order}:${rawId}`, order };
            };

            const candidates = Array.from(turn.querySelectorAll('img')).map((img, domIndex) => {
                const src = img.currentSrc || img.src || '';
                const width = img.naturalWidth || img.width || 0;
                const height = img.naturalHeight || img.height || 0;
                if (!src || width <= 200) {
                    return null;
                }
                const { key } = getContainerInfo(img);
                const stats = visibilityStats(img);
                const renderedArea = Math.max(0, stats.rect.width) * Math.max(0, stats.rect.height);
                const naturalArea = width * height;
                const filter = stats.style.filter || '';
                const opacity = parseNumber(stats.style.opacity, 1);
                const altText = (img.alt || '').toLowerCase();
                const ariaHidden =
                    img.getAttribute('aria-hidden') === 'true' ||
                    img.closest('[aria-hidden="true"]') !== null;
                const zIndex = parseNumber(stats.style.zIndex, 0);
                const score =
                    (altText.startsWith('generated image') ? 6e12 : 0) +
                    (!ariaHidden ? 2e12 : -3e12) +
                    (stats.visible ? 3e12 : 0) +
                    (img.complete && width > 0 ? 2e12 : 0) +
                    Math.max(zIndex, 0) * 1e6 +
                    Math.min(renderedArea, 1e8) * 1e4 +
                    Math.min(naturalArea, 1e8) +
                    opacity * 1e6 +
                    domIndex -
                    blurAmount(filter) * 1e9;
                return { key, src, score };
            }).filter(Boolean);

            let matching = candidates.filter((candidate) => candidate.key === groupKey);
            if (!matching.length && previewUrl) {
                matching = candidates.filter((candidate) => candidate.src === previewUrl);
            }
            if (!matching.length) {
                return '';
            }
            matching.sort((a, b) => b.score - a.score);
            return matching[0].src || '';
        }
        """,
        {"articleIndex": article_index, "groupKey": group_key, "previewUrl": preview_url},
    )
    return str(result or "")


async def _capture_via_dom_canvas(
    page: Page,
    article_index: int,
    group_key: str,
    preview_url: str,
    filename_hint: str,
) -> str:
    if article_index < 0:
        return ""

    payload = await page.evaluate(
        """
        async ({ articleIndex, groupKey, previewUrl }) => {
            const articles = Array.from(document.querySelectorAll('article'));
            const turn = articles[articleIndex];
            if (!turn) {
                return { ok: false, error: 'missing_turn' };
            }

            const isCandidateImage = (img) => {
                const src = img.currentSrc || img.src || '';
                const width = img.naturalWidth || img.width || 0;
                const altText = (img.alt || '').toLowerCase();
                return Boolean(src) && (
                    altText.startsWith('generated image') ||
                    width > 200 ||
                    src.includes('backend-api/estuary') ||
                    src.includes('chatgpt.com') ||
                    src.includes('oaistatic.com')
                );
            };

            const parseNumber = (value, fallback = 0) => {
                const num = Number(value);
                return Number.isFinite(num) ? num : fallback;
            };

            const visibilityStats = (el) => {
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return {
                    style,
                    rect,
                    visible:
                        style.display !== 'none' &&
                        style.visibility !== 'hidden' &&
                        parseNumber(style.opacity, 1) > 0.01 &&
                        rect.width > 2 &&
                        rect.height > 2,
                };
            };

            const blurAmount = (filter) => {
                const match = String(filter || '').match(/blur\(([^)]+)px\)/i);
                return match ? parseNumber(match[1], 0) : 0;
            };

            const containerRefs = [];
            const getContainerInfo = (img) => {
                const container =
                    img.closest('div[id^="image-"]') ||
                    img.closest('[class*="imagegen"]') ||
                    img.closest('figure') ||
                    img.parentElement;
                if (!container) {
                    return { key: '', order: -1 };
                }
                let order = containerRefs.indexOf(container);
                if (order === -1) {
                    containerRefs.push(container);
                    order = containerRefs.length - 1;
                }
                const rawId = container.id || `${container.tagName.toLowerCase()}-${order}`;
                return { key: `container:${order}:${rawId}`, order };
            };

            const candidates = Array.from(turn.querySelectorAll('img'))
                .filter(isCandidateImage)
                .map((img, domIndex) => {
                    const { key, order } = getContainerInfo(img);
                    const stats = visibilityStats(img);
                    const naturalWidth = img.naturalWidth || img.width || 0;
                    const naturalHeight = img.naturalHeight || img.height || 0;
                    const renderedArea = Math.max(0, stats.rect.width) * Math.max(0, stats.rect.height);
                    const naturalArea = naturalWidth * naturalHeight;
                    const filter = stats.style.filter || '';
                    const opacity = parseNumber(stats.style.opacity, 1);
                    const altText = (img.alt || '').toLowerCase();
                    const ariaHidden =
                        img.getAttribute('aria-hidden') === 'true' ||
                        img.closest('[aria-hidden="true"]') !== null;
                    const zIndex = parseNumber(stats.style.zIndex, 0);
                    const score =
                        (altText.startsWith('generated image') ? 6e12 : 0) +
                        (!ariaHidden ? 2e12 : -3e12) +
                        (stats.visible ? 3e12 : 0) +
                        (img.complete && naturalWidth > 0 ? 2e12 : 0) +
                        Math.max(zIndex, 0) * 1e6 +
                        Math.min(renderedArea, 1e8) * 1e4 +
                        Math.min(naturalArea, 1e8) +
                        opacity * 1e6 +
                        domIndex -
                        blurAmount(filter) * 1e9;

                    return {
                        img,
                        groupKey: key,
                        url: img.currentSrc || img.src || '',
                        score,
                        naturalWidth,
                        naturalHeight,
                        visible: stats.visible,
                    };
                });

            let matching = candidates.filter((candidate) => candidate.groupKey === groupKey);
            if (!matching.length && previewUrl) {
                matching = candidates.filter((candidate) => candidate.url === previewUrl);
            }
            if (!matching.length) {
                return { ok: false, error: 'matching_candidate_not_found' };
            }

            matching.sort((a, b) => b.score - a.score);
            const selected = matching[0];
            const img = selected.img;

            if (typeof img.decode === 'function') {
                try {
                    await img.decode();
                } catch (error) {
                }
            }

            if (!img.complete || !selected.naturalWidth || !selected.naturalHeight) {
                return {
                    ok: false,
                    error: 'image_not_ready',
                    width: selected.naturalWidth,
                    height: selected.naturalHeight,
                };
            }

            try {
                const canvas = document.createElement('canvas');
                canvas.width = selected.naturalWidth;
                canvas.height = selected.naturalHeight;
                const context = canvas.getContext('2d');
                if (!context) {
                    return { ok: false, error: 'missing_canvas_context' };
                }
                context.drawImage(img, 0, 0, canvas.width, canvas.height);
                const dataUrl = canvas.toDataURL('image/png');
                return {
                    ok: true,
                    dataUrl,
                    width: canvas.width,
                    height: canvas.height,
                    selectedUrl: selected.url,
                    visible: selected.visible,
                };
            } catch (error) {
                return { ok: false, error: String(error || 'canvas_capture_failed') };
            }
        }
        """,
        {
            "articleIndex": article_index,
            "groupKey": group_key,
            "previewUrl": preview_url,
        },
    )

    if not payload or not payload.get("ok"):
        if payload:
            log.warning(
                "DOM canvas capture failed: %s",
                payload.get("error", "unknown_error"),
            )
        return ""

    decoded = _decode_data_url(str(payload.get("dataUrl", "")))
    if decoded is None:
        log.warning("DOM canvas capture returned invalid data URL")
        return ""

    content_type, raw_bytes = decoded
    local_path = _write_image_bytes(
        raw_bytes,
        filename_hint,
        content_type=content_type,
        filename_seed="rendered.png",
        url=str(payload.get("selectedUrl", preview_url or "")),
        source_kind="preview_dom_canvas",
        fallback_key=f"{article_index}:{group_key}:{preview_url}",
    )
    if local_path:
        log.info(
            "Captured rendered DOM image via canvas (%sx%s)",
            payload.get("width", 0),
            payload.get("height", 0),
        )
    return local_path


async def _collect_turn_images(page: Page, article_index: int) -> list[dict]:
    images = await page.evaluate(
        """
        (articleIndex) => {
            const articles = Array.from(document.querySelectorAll('article'));
            const turn = articles[articleIndex];
            if (!turn) {
                return [];
            }

            const parseTitle = (text) => {
                const lines = String(text || '')
                    .split('\\n')
                    .map((line) => line.trim())
                    .filter(Boolean);
                if (!lines.length) {
                    return '';
                }
                if (lines.length >= 2 && /image/i.test(lines[0])) {
                    return lines[lines.length - 1];
                }
                if (lines.length === 1 && lines[0].length > 5 && lines[0].length < 200) {
                    return lines[0];
                }
                return '';
            };

            const findTurnTitle = () => {
                const candidates = [];
                for (const button of turn.querySelectorAll('button')) {
                    const title = parseTitle(button.innerText || '');
                    if (title) {
                        candidates.push(title);
                    }
                }
                if (candidates.length) {
                    return candidates[0];
                }
                for (const span of turn.querySelectorAll('span')) {
                    const text = (span.innerText || '').trim();
                    if (text.length > 5 && text.length < 200) {
                        return text;
                    }
                }
                return '';
            };

            const parseNumber = (value, fallback = 0) => {
                const num = Number(value);
                return Number.isFinite(num) ? num : fallback;
            };

            const isVisible = (el) => {
                if (!el) {
                    return false;
                }
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return (
                    style.display !== 'none' &&
                    style.visibility !== 'hidden' &&
                    parseNumber(style.opacity, 1) > 0.01 &&
                    rect.width > 2 &&
                    rect.height > 2
                );
            };

            const blurAmount = (filter) => {
                const match = String(filter || '').match(/blur\(([^)]+)px\)/i);
                return match ? parseNumber(match[1], 0) : 0;
            };

            const isCandidateImage = (img) => {
                const src = img.currentSrc || img.src || '';
                const width = img.naturalWidth || img.width || 0;
                const altText = (img.alt || '').toLowerCase();
                return Boolean(src) && (
                    altText.startsWith('generated image') ||
                    width > 200 ||
                    src.includes('backend-api/estuary') ||
                    src.includes('chatgpt.com') ||
                    src.includes('oaistatic.com')
                );
            };

            const turnTitle = findTurnTitle();
            const interactive = Array.from(
                turn.querySelectorAll('a, button, [role="button"], [role="menuitem"]')
            );
            const downloadControls = interactive.filter((el) => {
                const label = [
                    el.getAttribute('aria-label') || '',
                    el.getAttribute('title') || '',
                    el.getAttribute('download') || '',
                    el.getAttribute('data-testid') || '',
                    el.innerText || '',
                    el.textContent || '',
                ].join(' ').toLowerCase();
                return isVisible(el) && (
                    el.hasAttribute('download') ||
                    label.includes('download') ||
                    label.includes('save image') ||
                    label.includes('save')
                );
            });

            const containerRefs = [];
            const getContainerInfo = (img) => {
                const container =
                    img.closest('div[id^="image-"]') ||
                    img.closest('[class*="imagegen"]') ||
                    img.closest('figure') ||
                    img.parentElement;
                if (!container) {
                    return { container: null, key: '', order: -1 };
                }
                let order = containerRefs.indexOf(container);
                if (order === -1) {
                    containerRefs.push(container);
                    order = containerRefs.length - 1;
                }
                const rawId = container.id || `${container.tagName.toLowerCase()}-${order}`;
                return { container, key: `container:${order}:${rawId}`, order };
            };

            const rawCandidates = Array.from(turn.querySelectorAll('img'))
                .filter(isCandidateImage)
                .map((img, domIndex) => {
                    const info = getContainerInfo(img);
                    const style = window.getComputedStyle(img);
                    const rect = img.getBoundingClientRect();
                    const visible = isVisible(img);
                    const naturalWidth = img.naturalWidth || img.width || 0;
                    const naturalHeight = img.naturalHeight || img.height || 0;
                    const renderedArea = Math.max(0, rect.width) * Math.max(0, rect.height);
                    const naturalArea = naturalWidth * naturalHeight;
                    const opacity = parseNumber(style.opacity, 1);
                    const filter = style.filter || '';
                    const altText = (img.alt || '').toLowerCase();
                    const ariaHidden =
                        img.getAttribute('aria-hidden') === 'true' ||
                        img.closest('[aria-hidden="true"]') !== null;
                    const zIndex = parseNumber(style.zIndex, 0);
                    const score =
                        (altText.startsWith('generated image') ? 6e12 : 0) +
                        (!ariaHidden ? 2e12 : -3e12) +
                        (visible ? 3e12 : 0) +
                        (img.complete && naturalWidth > 0 ? 2e12 : 0) +
                        Math.max(zIndex, 0) * 1e6 +
                        Math.min(renderedArea, 1e8) * 1e4 +
                        Math.min(naturalArea, 1e8) +
                        opacity * 1e6 +
                        domIndex -
                        blurAmount(filter) * 1e9;

                    return {
                        dom_index: domIndex,
                        group_key: info.key || `image:${domIndex}`,
                        container_order: info.order,
                        url: img.currentSrc || img.src || '',
                        alt: img.alt || '',
                        title: turnTitle || '',
                        width: naturalWidth,
                        height: naturalHeight,
                        rendered_width: rect.width,
                        rendered_height: rect.height,
                        rendered_area: renderedArea,
                        natural_area: naturalArea,
                        visible,
                        opacity,
                        filter,
                        aria_hidden: ariaHidden,
                        z_index: zIndex,
                        score,
                        complete: Boolean(img.complete),
                    };
                });

            const grouped = new Map();
            for (const candidate of rawCandidates) {
                if (!grouped.has(candidate.group_key)) {
                    grouped.set(candidate.group_key, []);
                }
                grouped.get(candidate.group_key).push(candidate);
            }

            const results = [];
            const groupEntries = Array.from(grouped.entries()).sort((left, right) => {
                const leftOrder = Math.min(...left[1].map((item) => item.container_order >= 0 ? item.container_order : item.dom_index));
                const rightOrder = Math.min(...right[1].map((item) => item.container_order >= 0 ? item.container_order : item.dom_index));
                return leftOrder - rightOrder;
            });

            groupEntries.forEach(([groupKey, candidates], groupIndex) => {
                candidates.sort((a, b) => (
                    b.score - a.score ||
                    b.rendered_area - a.rendered_area ||
                    b.natural_area - a.natural_area ||
                    b.dom_index - a.dom_index
                ));
                const best = candidates[0];
                const container = best.container_order >= 0 ? containerRefs[best.container_order] : null;

                let control = null;
                if (container) {
                    control = downloadControls.find((el) => container.contains(el)) || null;
                }
                if (!control && groupIndex < downloadControls.length) {
                    control = downloadControls[groupIndex];
                }
                if (!control && downloadControls.length === 1) {
                    control = downloadControls[0];
                }

                const controlIndex = control ? downloadControls.indexOf(control) : -1;
                results.push({
                    image_index: groupIndex,
                    group_key: groupKey,
                    container_id: container ? (container.id || '') : '',
                    container_order: best.container_order,
                    url: best.url,
                    alt: best.alt,
                    title: best.title,
                    download_url: control && control.tagName === 'A' ? (control.href || '') : '',
                    download_filename: control ? (control.getAttribute('download') || '') : '',
                    download_index: controlIndex,
                    width: best.width,
                    height: best.height,
                    rendered_width: best.rendered_width,
                    rendered_height: best.rendered_height,
                    visible: best.visible,
                    opacity: best.opacity,
                    filter: best.filter,
                    candidate_count: candidates.length,
                    preview_candidates: candidates.slice(0, 3).map((candidate) => ({
                        url: candidate.url,
                        score: candidate.score,
                        visible: candidate.visible,
                        width: candidate.width,
                        height: candidate.height,
                        filter: candidate.filter,
                        aria_hidden: candidate.aria_hidden,
                        z_index: candidate.z_index,
                        alt: candidate.alt,
                    })),
                });
            });

            return results;
        }
        """,
        article_index,
    )
    return images or []


async def _wait_for_stable_turn_images(
    page: Page,
    article_index: int,
    timeout_ms: int = 20000,
) -> list[dict]:
    stable_hits = 0
    last_snapshot = ""
    last_images: list[dict] = []
    elapsed_ms = 0

    while elapsed_ms < timeout_ms:
        images = await _collect_turn_images(page, article_index)
        if images:
            snapshot = repr(
                [
                    (
                        img.get("group_key", ""),
                        img.get("url", ""),
                        img.get("download_url", ""),
                        img.get("title", ""),
                        img.get("width", 0),
                        img.get("height", 0),
                        img.get("filter", ""),
                        img.get("visible", False),
                    )
                    for img in images
                ]
            )
            if snapshot == last_snapshot:
                stable_hits += 1
                if stable_hits >= 3:
                    return images
            else:
                stable_hits = 0
                last_snapshot = snapshot
                last_images = images
        await asyncio.sleep(1.0)
        elapsed_ms += 1000

    return last_images


async def _fallback_article_index(page: Page) -> int | None:
    article_index = await page.evaluate(
        """
        () => {
            const articles = Array.from(document.querySelectorAll('article'));
            for (let idx = articles.length - 1; idx >= 0; idx--) {
                const article = articles[idx];
                if (
                    article.matches('.agent-turn') ||
                    article.querySelector('[data-message-author-role="assistant"]') ||
                    article.querySelector('.agent-turn')
                ) {
                    return idx;
                }
            }
            return articles.length ? articles.length - 1 : null;
        }
        """
    )
    return int(article_index) if article_index is not None else None


async def detect_images_in_response(
    page: Page,
    target: ResponseTarget | None = None,
) -> list[dict]:
    """Collect images from the targeted response turn."""
    article_index = target.article_index if target is not None else await _fallback_article_index(page)
    if article_index is None:
        log.debug("No target article available for image detection")
        return []

    result = await _wait_for_stable_turn_images(page, article_index)
    if result:
        log.info(f"Detected {len(result)} generated image(s) in response turn")
        for index, img in enumerate(result, start=1):
            log.info(
                "  Image %s: title=%r preview=%s download=%s visible=%s filter=%r candidates=%s preview_candidates=%r",
                index,
                img.get("title", "")[:60],
                img.get("url", "")[:120],
                img.get("download_url", "")[:120],
                img.get("visible", False),
                img.get("filter", "")[:80],
                img.get("candidate_count", 0),
                img.get("preview_candidates", []),
            )
    else:
        log.debug("No generated images detected in response turn")

    return result


async def download_image(
    page: Page,
    img_data: dict,
    article_index: int | None,
    filename_hint: str = "",
) -> tuple[str, str]:
    """Download a generated image, preferring the exact asset first."""
    preview_url = str(img_data.get("url", ""))
    download_url = str(img_data.get("download_url", ""))
    download_filename = str(img_data.get("download_filename", ""))
    download_index = int(img_data.get("download_index", -1) or -1)
    group_key = str(img_data.get("group_key", ""))

    if download_url:
        local_path = await _download_via_fetch(
            page,
            download_url,
            filename_hint=filename_hint,
            source_kind="exact_download_url",
            filename_seed=download_filename,
        )
        if local_path:
            return local_path, "exact_download_url"

    if article_index is not None and download_index >= 0:
        local_path = await _download_via_turn_click(
            page,
            article_index=article_index,
            control_index=download_index,
            filename_hint=filename_hint,
        )
        if local_path:
            return local_path, "exact_download_click"

    if article_index is not None:
        local_path = await _download_via_container_action(
            page,
            article_index=article_index,
            img_data=img_data,
            filename_hint=filename_hint,
        )
        if local_path:
            return local_path, "container_download_click"

        local_path = await _capture_via_dom_canvas(
            page,
            article_index=article_index,
            group_key=group_key,
            preview_url=preview_url,
            filename_hint=filename_hint,
        )
        if local_path:
            width = img_data.get("width", 0)
            height = img_data.get("height", 0)
            log.warning(
                f"Fell back to rendered DOM asset ({width}x{height}) for image '{filename_hint or preview_url[:40]}'"
            )
            return local_path, "preview_dom_canvas"

        local_path = await _capture_container_screenshot(
            page,
            article_index=article_index,
            img_data=img_data,
            filename_hint=filename_hint,
        )
        if local_path:
            width = img_data.get("width", 0)
            height = img_data.get("height", 0)
            log.warning(
                f"Fell back to rendered container screenshot ({width}x{height}) for image '{filename_hint or preview_url[:40]}'"
            )
            return local_path, "rendered_container_screenshot"

        resolved_preview_url = await _resolve_current_preview_url(
            page,
            article_index=article_index,
            group_key=group_key,
            preview_url=preview_url,
        )
        if resolved_preview_url:
            local_path = await _download_via_fetch(
                page,
                resolved_preview_url,
                filename_hint=filename_hint,
                source_kind="resolved_preview_fetch",
                filename_seed="",
            )
            if local_path:
                width = img_data.get("width", 0)
                height = img_data.get("height", 0)
                log.warning(
                    f"Fell back to resolved preview fetch asset ({width}x{height}) for image '{filename_hint or preview_url[:40]}'"
                )
                return local_path, "resolved_preview_fetch"

    local_path = await _download_via_fetch(
        page,
        preview_url,
        filename_hint=filename_hint,
        source_kind="preview_fetch",
        filename_seed="",
    )
    if local_path:
        width = img_data.get("width", 0)
        height = img_data.get("height", 0)
        log.warning(
            f"Fell back to preview fetch asset ({width}x{height}) for image '{filename_hint or preview_url[:40]}'"
        )
        return local_path, "preview_fetch"

    return "", ""


async def extract_images_from_response(
    page: Page,
    target: ResponseTarget | None = None,
) -> list[ImageInfo]:
    """Extract and download generated images for the targeted response turn."""
    raw_images = await detect_images_in_response(page, target)
    if not raw_images:
        return []

    article_index = target.article_index if target is not None else await _fallback_article_index(page)
    image_infos: list[ImageInfo] = []

    for img_data in raw_images:
        url = str(img_data.get("url", ""))
        alt = str(img_data.get("alt", ""))
        title = _clean_title(str(img_data.get("title", "")), alt)
        download_url = str(img_data.get("download_url", ""))

        hint = title or alt or "chatgpt_image"
        local_path, source_kind = await download_image(
            page,
            img_data,
            article_index=article_index,
            filename_hint=hint,
        )

        image_infos.append(
            ImageInfo(
                url=url,
                alt=alt,
                local_path=local_path,
                prompt_title=title,
                download_url=download_url,
                source_kind=source_kind,
            )
        )

    log.info(f"Processed {len(image_infos)} image(s)")
    return image_infos
