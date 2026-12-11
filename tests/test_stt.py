"""Pruebas de app/stt.py con Meta y Groq simulados (no se llama a ningún servicio real)."""

import asyncio
import io
import shutil
import wave

import httpx
import pytest

import app.stt as stt
from app.stt import SttError, TranscriptionResult, convert_to_wav_16k, transcribe_media

FAKE_AUDIO = b"OggS-audio-ficticio"
MEDIA_URL = "https://lookaside.example/descarga?firma=abc"


def make_handler(groq_responses: list[httpx.Response], seen: list[httpx.Request] | None = None,
                 meta_status: int = 200, file_size: int = 1234):
    """Simula Meta (URL + binario) y Groq (respuestas en orden)."""
    groq_iter = iter(groq_responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if request.url.host == "graph.facebook.com":
            if meta_status != 200:
                return httpx.Response(meta_status, json={"error": {"code": 190, "message": "Auth"}})
            return httpx.Response(200, json={"url": MEDIA_URL, "mime_type": "audio/ogg; codecs=opus",
                                             "file_size": file_size, "id": "MEDIA1"})
        if request.url.host == "lookaside.example":
            return httpx.Response(200, content=FAKE_AUDIO)
        if request.url.host == "api.groq.com":
            return next(groq_iter)
        return httpx.Response(404)

    return handler


def run(fake_settings, handler) -> TranscriptionResult:
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await transcribe_media("MEDIA1", fake_settings, client)
    return asyncio.run(go())


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_: float) -> None:
        return None
    monkeypatch.setattr(stt.asyncio, "sleep", instant)


def test_full_flow_returns_text_and_times(fake_settings) -> None:
    seen: list[httpx.Request] = []
    handler = make_handler([httpx.Response(200, json={"text": " Un tinto por dos lucas. "})], seen)
    result = run(fake_settings, handler)

    assert result.text == "Un tinto por dos lucas."
    assert all(t >= 0 for t in (result.t_media_url, result.t_download, result.t_stt))
    assert result.t_convert == 0
    assert result.t_total == pytest.approx(result.t_descarga + result.t_stt)

    meta_url, download, groq = seen
    assert str(meta_url.url).startswith("https://graph.facebook.com/v27.0/MEDIA1")
    assert meta_url.url.params["phone_number_id"] == "123456789"
    assert meta_url.headers["Authorization"] == "Bearer token-ficticio"
    assert download.headers["Authorization"] == "Bearer token-ficticio"
    assert groq.headers["Authorization"] == "Bearer groq-ficticio"


def test_groq_request_has_model_language_and_prompt(fake_settings) -> None:
    seen: list[httpx.Request] = []
    run(fake_settings, make_handler([httpx.Response(200, json={"text": "hola"})], seen))
    body = seen[-1].content
    assert b'name="model"\r\n\r\nwhisper-large-v3\r\n' in body
    assert b'name="language"\r\n\r\nes\r\n' in body
    assert b"lucas" in body  # el prompt de vocabulario va incluido
    assert b'filename="audio.ogg"' in body
    assert FAKE_AUDIO in body


def test_prompt_is_short_enough() -> None:
    # Groq admite máximo 224 tokens; 1 palabra ≈ 1-2 tokens, así que 100 palabras es un margen seguro.
    assert len(stt.VOCABULARY_PROMPT.split()) < 100


def test_converts_to_wav_when_groq_rejects_ogg(fake_settings, monkeypatch) -> None:
    seen: list[httpx.Request] = []
    monkeypatch.setattr(stt, "convert_to_wav_16k", lambda audio: b"RIFF-wav-ficticio")
    handler = make_handler([httpx.Response(400, json={"error": {"message": "invalid file format"}}),
                            httpx.Response(200, json={"text": "hola"})], seen)
    result = run(fake_settings, handler)
    assert result.text == "hola"
    assert b'filename="audio.wav"' in seen[-1].content
    assert b"RIFF-wav-ficticio" in seen[-1].content


def test_retries_once_on_rate_limit(fake_settings) -> None:
    handler = make_handler([httpx.Response(429, headers={"retry-after": "2"}),
                            httpx.Response(200, json={"text": "hola"})])
    assert run(fake_settings, handler).text == "hola"


def test_groq_auth_error_raises_stt_error(fake_settings) -> None:
    handler = make_handler([httpx.Response(401, json={"error": {"message": "Invalid API Key", "type": "auth"}})])
    with pytest.raises(SttError, match="HTTP 401"):
        run(fake_settings, handler)


def test_meta_error_raises_stt_error_without_url(fake_settings) -> None:
    with pytest.raises(SttError) as error:
        run(fake_settings, make_handler([], meta_status=401))
    assert "HTTP 401" in str(error.value)
    assert "token-ficticio" not in str(error.value)


def test_too_large_audio_is_rejected(fake_settings) -> None:
    with pytest.raises(SttError, match="demasiado"):
        run(fake_settings, make_handler([], file_size=17 * 1024 * 1024))


def test_text_not_in_repr() -> None:
    result = TranscriptionResult("me gasté veinte lucas", 0.1, 0.2, 0.0, 1.0)
    assert "veinte lucas" not in repr(result)


def test_missing_ffmpeg_gives_clear_error(monkeypatch) -> None:
    monkeypatch.setattr(stt.shutil, "which", lambda _: None)
    with pytest.raises(SttError, match="ffmpeg no está instalado"):
        convert_to_wav_16k(b"audio")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no está instalado")
def test_real_ffmpeg_produces_16k_mono_wav() -> None:
    source = io.BytesIO()
    with wave.open(source, "wb") as w:  # 0,5 s de silencio a 44,1 kHz estéreo
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00" * 44100 * 2 * 2 // 2)
    converted = convert_to_wav_16k(source.getvalue())
    with wave.open(io.BytesIO(converted), "rb") as w:
        assert (w.getframerate(), w.getnchannels()) == (16000, 1)
