"""Pruebas de scripts/subscribe_waba.py con un transporte falso (no se llama a Meta)."""

import httpx

from scripts.subscribe_waba import REDACTED, run

FAKE_CONFIG = {
    "GRAPH_API_VERSION": "v27.0",
    "WHATSAPP_BUSINESS_ACCOUNT_ID": "111222333",
    "WHATSAPP_TOKEN": "token-ficticio-123",
}


def make_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_posts_then_gets_with_bearer_token() -> None:
    calls: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.headers["Authorization"]))
        if request.method == "POST":
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"data": [{"whatsapp_business_api_data": {"id": "999"}}]})

    output = run(FAKE_CONFIG, make_client(handler))

    url = "https://graph.facebook.com/v27.0/111222333/subscribed_apps"
    assert [c[0] for c in calls] == ["POST", "GET"]
    assert all(c[1] == url and c[2] == "Bearer token-ficticio-123" for c in calls)
    assert output[0] == 'POST suscribir: HTTP 200\n{"success":true}'
    assert output[1].startswith("GET apps suscritas: HTTP 200")


def test_output_never_contains_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Caso extremo: la respuesta repite el token. Debe quedar tapado.
        return httpx.Response(400, text="token invalido: token-ficticio-123")

    output = "\n".join(run(FAKE_CONFIG, make_client(handler)))
    assert "token-ficticio-123" not in output
    assert REDACTED in output
    assert "HTTP 400" in output


def test_network_error_is_reported_without_details() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Bearer token-ficticio-123")

    output = run(FAKE_CONFIG, make_client(handler))
    assert output == ["POST suscribir: fallo de red (ConnectError)",
                      "GET apps suscritas: fallo de red (ConnectError)"]
