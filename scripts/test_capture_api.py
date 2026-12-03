import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


BASE_URL = "http://127.0.0.1:8001"
ENDPOINT = f"{BASE_URL}/api/capture"


def send_request(payload):
    data = json.dumps(payload).encode("utf-8")

    request = Request(
        ENDPOINT,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())

    except HTTPError as error:
        body = error.read().decode("utf-8")
        try:
            return error.code, json.loads(body)
        except json.JSONDecodeError:
            return error.code, {"detail": body}

    except URLError as error:
        raise RuntimeError(
            f"Cannot connect to backend at {BASE_URL}. "
            "Check whether Uvicorn is running on port 8001."
        ) from error


def run_test(name, test_function):
    try:
        passed, details = test_function()

        if passed:
            print(f"PASS: {name}")
        else:
            print(f"FAIL: {name} - {details}")

        return passed

    except Exception as error:
        print(f"ERROR: {name} - {error}")
        return False


def test_pii_redaction():
    original_email = "alex.morgan@example.com"
    original_phone = "+1 415 555 0136"

    payload = {
        "content": (
            f"Contact Alex at {original_email}. "
            f"Phone: {original_phone}."
        )
    }

    status, result = send_request(payload)

    if status != 200:
        return False, f"Expected HTTP 200, received {status}"

    sanitized = result.get("sanitized_content", "")

    checks = [
        result.get("status") == "success",
        result.get("verified") is True,
        original_email not in sanitized,
        original_phone not in sanitized,
        result.get("total_detected", 0) >= 2,
    ]

    return all(checks), {
        "status": status,
        "response": result,
    }


def test_ordinary_text():
    ordinary_text = (
        "The weather is pleasant today and I enjoy reading books."
    )

    status, result = send_request({"content": ordinary_text})

    if status != 200:
        return False, f"Expected HTTP 200, received {status}"

    checks = [
        result.get("verified") is True,
        result.get("sanitized_content") == ordinary_text,
        result.get("total_detected") == 0,
    ]

    return all(checks), result


def test_empty_text():
    status, result = send_request({"content": ""})

    if status != 200:
        return False, f"Expected HTTP 200, received {status}"

    checks = [
        result.get("verified") is True,
        result.get("sanitized_content") == "",
        result.get("total_detected") == 0,
    ]

    return all(checks), result


def test_oversized_input_blocked():
    oversized_content = "A" * 1_000_001

    status, result = send_request({
        "content": oversized_content
    })

    return (
        status == 422,
        f"Expected HTTP 422, received HTTP {status}: {result}"
    )


def main():
    print("\n========== FASTAPI CAPTURE ENDPOINT TEST ==========")

    tests = [
        ("PII detection and redaction", test_pii_redaction),
        ("Ordinary text handling", test_ordinary_text),
        ("Empty text handling", test_empty_text),
        ("Oversized input rejected", test_oversized_input_blocked),
    ]

    results = []

    for name, function in tests:
        results.append(run_test(name, function))

    passed = sum(results)
    total = len(results)

    print("\n========== TEST SUMMARY ==========")
    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}/{total}")

    if passed == total:
        print("ALL API TESTS PASSED.")
    else:
        print("SOME API TESTS NEED INVESTIGATION.")


if __name__ == "__main__":
    main()