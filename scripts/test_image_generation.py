#!/usr/bin/env python3
"""
Test script for the OpenAI-compatible image generation endpoint.

Tests the POST /v1/images/generations endpoint by generating images
via the CatGPT API and verifying the response format matches OpenAI's spec.
"""

from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: pip install requests")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("WARNING: openai SDK not installed - SDK test will be skipped")
    OpenAI = None


BASE_URL = "http://localhost:8000"
API_KEY = "dummy123"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "downloads" / "images" / "test_generated"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}


def separator(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def save_b64_image(b64_data: str, filename: str) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filepath = OUTPUT_DIR / filename
    img_bytes = base64.b64decode(b64_data)
    filepath.write_bytes(img_bytes)
    print(f"  Saved: {filepath} ({len(img_bytes) / 1024:.1f} KB)")
    return str(filepath)


def post_image_request(payload: dict, timeout: int = 240) -> requests.Response:
    return requests.post(
        f"{BASE_URL}/v1/images/generations",
        headers=HEADERS,
        json=payload,
        timeout=timeout,
    )


def validate_image_response(data: dict, expected_min: int = 1) -> list[dict]:
    assert "created" in data, "Missing 'created' field"
    assert "data" in data, "Missing 'data' field"
    assert isinstance(data["data"], list), "'data' should be a list"
    assert len(data["data"]) >= expected_min, f"Expected at least {expected_min} image(s)"
    return data["data"]


def test_1_basic_image_generation() -> bool:
    separator("Test 1: Basic Image Generation (b64_json)")
    payload = {
        "prompt": "A cute orange tabby cat sitting on a keyboard, digital art style",
        "model": "dall-e-3",
        "n": 1,
        "size": "1024x1024",
        "response_format": "b64_json",
    }

    print(f"  Prompt: {payload['prompt']}")
    start = time.time()
    resp = post_image_request(payload)
    elapsed = time.time() - start
    print(f"  Status: {resp.status_code} ({elapsed:.1f}s)")

    if resp.status_code != 200:
        print(f"  FAILED: {resp.text[:500]}")
        return False

    images = validate_image_response(resp.json())
    img = images[0]
    assert img.get("b64_json"), "Missing 'b64_json' in image data"

    img_bytes = base64.b64decode(img["b64_json"])
    print(f"  Image size: {len(img_bytes) / 1024:.1f} KB")
    if img.get("revised_prompt"):
        print(f"  Revised prompt: {img['revised_prompt'][:100]}")

    save_b64_image(img["b64_json"], "test1_cat_keyboard.png")
    print(f"\n  PASSED ({elapsed:.1f}s)")
    return True


def test_2_hd_image_generation() -> bool:
    separator("Test 2: HD Image Generation (b64_json)")
    payload = {
        "prompt": "A futuristic cyberpunk cityscape at night with neon lights, 4k quality",
        "model": "dall-e-3",
        "n": 1,
        "size": "1024x1024",
        "quality": "hd",
        "response_format": "b64_json",
    }

    print(f"  Prompt: {payload['prompt']}")
    start = time.time()
    resp = post_image_request(payload)
    elapsed = time.time() - start
    print(f"  Status: {resp.status_code} ({elapsed:.1f}s)")

    if resp.status_code != 200:
        print(f"  FAILED: {resp.text[:500]}")
        return False

    images = validate_image_response(resp.json())
    img = images[0]
    if not img.get("b64_json"):
        print("  FAILED: No b64_json in response")
        return False

    filepath = save_b64_image(img["b64_json"], "test2_cyberpunk_city.png")
    saved = Path(filepath)
    assert saved.exists(), f"Saved file does not exist: {filepath}"
    assert saved.stat().st_size > 1000, f"Saved file too small: {saved.stat().st_size} bytes"

    print(f"  File verified: {saved.stat().st_size} bytes")
    print(f"\n  PASSED ({elapsed:.1f}s)")
    return True


def test_3_url_format() -> bool:
    separator("Test 3: URL Format Response")
    payload = {
        "prompt": "A simple watercolor painting of a mountain landscape with a lake",
        "model": "dall-e-3",
        "n": 1,
        "size": "1024x1024",
        "response_format": "url",
    }

    print(f"  Prompt: {payload['prompt']}")
    start = time.time()
    resp = post_image_request(payload)
    elapsed = time.time() - start
    print(f"  Status: {resp.status_code} ({elapsed:.1f}s)")

    if resp.status_code != 200:
        print(f"  FAILED: {resp.text[:500]}")
        return False

    images = validate_image_response(resp.json())
    img = images[0]
    assert img.get("url"), "Missing 'url' in image data"
    print(f"  Image URL/path: {img['url']}")
    if img.get("revised_prompt"):
        print(f"  Revised prompt: {img['revised_prompt'][:100]}")

    if not img["url"].startswith("http"):
        path = Path(img["url"])
        if path.exists():
            print(f"  File exists: {path.stat().st_size} bytes")
        else:
            print(f"  WARNING: Local path does not exist: {img['url']}")

    print(f"\n  PASSED ({elapsed:.1f}s)")
    return True


def test_4_back_to_back_stateless_generation() -> bool:
    separator("Test 4: Back-to-Back Stateless Generation")

    prompt_a = "A neon octopus playing violin underwater, cinematic poster art"
    prompt_b = "A sleepy corgi inside a cozy bakery at sunrise, painterly style"
    payload_template = {
        "model": "dall-e-3",
        "n": 1,
        "size": "1024x1024",
        "response_format": "url",
    }

    print(f"  Prompt A: {prompt_a}")
    resp_a = post_image_request({**payload_template, "prompt": prompt_a})
    print(f"  Status A: {resp_a.status_code}")
    if resp_a.status_code != 200:
        print(f"  FAILED A: {resp_a.text[:500]}")
        return False

    data_a = validate_image_response(resp_a.json())[0]
    revised_a = (data_a.get("revised_prompt") or "").lower()
    path_a = data_a.get("url") or ""
    print(f"  Revised A: {data_a.get('revised_prompt', '')[:100]}")

    time.sleep(2)

    print(f"  Prompt B: {prompt_b}")
    resp_b = post_image_request({**payload_template, "prompt": prompt_b})
    print(f"  Status B: {resp_b.status_code}")
    if resp_b.status_code != 200:
        print(f"  FAILED B: {resp_b.text[:500]}")
        return False

    data_b = validate_image_response(resp_b.json())[0]
    revised_b = (data_b.get("revised_prompt") or "").lower()
    path_b = data_b.get("url") or ""
    print(f"  Revised B: {data_b.get('revised_prompt', '')[:100]}")

    stale_terms = ["octopus", "violin", Path(path_a).stem.lower()]
    fresh_terms = ["corgi", "bakery"]

    if any(term and term in revised_b for term in stale_terms[:2]):
        print("  FAILED: Second revised_prompt still references Prompt A")
        return False

    if not any(term in revised_b for term in fresh_terms):
        print("  FAILED: Second revised_prompt does not reflect Prompt B")
        return False

    path_b_name = Path(path_b).stem.lower() if path_b and not path_b.startswith("http") else path_b.lower()
    if any(term and term in path_b_name for term in stale_terms):
        print("  FAILED: Second saved path/filename still references Prompt A")
        return False

    print("  Stateless regression passed: Prompt B did not reuse Prompt A output")
    print("\n  PASSED")
    return True


def test_5_multi_image_url_response() -> bool:
    separator("Test 5: Multi-Image URL Response")
    payload = {
        "prompt": "Two distinct concept art variations of a red fox astronaut exploring an ice cave",
        "model": "dall-e-3",
        "n": 2,
        "size": "1024x1024",
        "response_format": "url",
    }

    print(f"  Prompt: {payload['prompt']}")
    start = time.time()
    resp = post_image_request(payload, timeout=360)
    elapsed = time.time() - start
    print(f"  Status: {resp.status_code} ({elapsed:.1f}s)")

    if resp.status_code != 200:
        print(f"  FAILED: {resp.text[:500]}")
        return False

    images = validate_image_response(resp.json(), expected_min=2)
    urls = [img.get("url") or "" for img in images]
    revised_prompts = [img.get("revised_prompt") or "" for img in images]

    if len(set(urls)) != len(urls):
        print("  FAILED: Multi-image response returned duplicate paths")
        return False

    for idx, (url, prompt) in enumerate(zip(urls, revised_prompts), start=1):
        print(f"  Image {idx}: {url}")
        if prompt:
            print(f"    Revised prompt: {prompt[:100]}")
        if url and not url.startswith("http"):
            path = Path(url)
            if not path.exists() or path.stat().st_size <= 1000:
                print(f"  FAILED: Image {idx} path missing or too small: {url}")
                return False

    print(f"\n  PASSED ({elapsed:.1f}s)")
    return True


def test_6_openai_sdk() -> bool:
    separator("Test 6: OpenAI SDK Integration")
    if OpenAI is None:
        print("  SKIPPED - openai SDK not installed")
        return True

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY)
    prompt = "A photorealistic golden retriever puppy wearing sunglasses on a beach"

    print(f"  Prompt: {prompt}")
    start = time.time()
    try:
        response = client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            n=1,
            size="1024x1024",
            response_format="b64_json",
        )
    except Exception as exc:
        print(f"  FAILED: {exc}")
        return False

    elapsed = time.time() - start
    print(f"  Response received ({elapsed:.1f}s)")

    assert response.data, "response.data is empty"
    assert len(response.data) >= 1, "Expected at least 1 image"
    img = response.data[0]
    assert img.b64_json, "Missing b64_json in response"

    img_bytes = base64.b64decode(img.b64_json)
    print(f"  Image size: {len(img_bytes) / 1024:.1f} KB")
    if img.revised_prompt:
        print(f"  Revised prompt: {img.revised_prompt[:100]}")

    save_b64_image(img.b64_json, "test6_puppy_sunglasses.png")
    print(f"\n  PASSED ({elapsed:.1f}s)")
    return True


def main() -> int:
    print("\n" + "=" * 70)
    print("  CatGPT - Image Generation API Test Suite")
    print("  Endpoint: POST /v1/images/generations")
    print(f"  Server:   {BASE_URL}")
    print("=" * 70)

    try:
        health = requests.get(f"{BASE_URL}/healthz", timeout=5)
        if health.status_code != 200:
            print(f"\n  ERROR: Server health check failed ({health.status_code})")
            return 1
        print("\n  Health check: OK")
    except requests.ConnectionError:
        print(f"\n  ERROR: Cannot connect to {BASE_URL}")
        print("  Start the server: python -m src.api.server")
        print("  Or Docker: docker compose up --build -d catgpt")
        return 1

    try:
        models = requests.get(f"{BASE_URL}/v1/models", headers=HEADERS, timeout=5)
        if models.status_code == 401:
            print(f"  ERROR: Auth failed - check API_KEY (current: {API_KEY})")
            return 1
        print("  Auth check: OK\n")
    except Exception:
        pass

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, str] = {}
    tests = [
        ("Test 1: Basic b64_json generation", test_1_basic_image_generation),
        ("Test 2: HD b64_json generation", test_2_hd_image_generation),
        ("Test 3: URL format response", test_3_url_format),
        ("Test 4: Back-to-back stateless generation", test_4_back_to_back_stateless_generation),
        ("Test 5: Multi-image URL response", test_5_multi_image_url_response),
        ("Test 6: OpenAI SDK integration", test_6_openai_sdk),
    ]

    for name, test_fn in tests:
        try:
            passed = test_fn()
            results[name] = "PASSED" if passed else "FAILED"
        except Exception as exc:
            print(f"\n  EXCEPTION: {exc}")
            results[name] = "ERROR"
        time.sleep(3)

    separator("Test Results Summary")
    all_passed = True
    for name, result in results.items():
        icon = "OK" if result == "PASSED" else "X"
        print(f"  {icon} {name}: {result}")
        if result != "PASSED":
            all_passed = False

    if OUTPUT_DIR.exists():
        files = sorted(OUTPUT_DIR.glob("*.*"))
        if files:
            print(f"\n  Generated images saved to: {OUTPUT_DIR}")
            for file_path in files:
                print(f"    - {file_path.name} ({file_path.stat().st_size / 1024:.1f} KB)")

    print()
    if all_passed:
        print("  All tests passed!")
    else:
        print("  Some tests failed. Check output above for details.")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
