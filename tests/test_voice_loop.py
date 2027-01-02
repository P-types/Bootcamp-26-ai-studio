from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import carevoice.voice_loop as voice_loop


def test_parse_clip_selects_tamil_codemix_mode() -> None:
    clip = voice_loop.parse_clip(Path("ta-codemix-03.wav"))

    assert clip.language == "ta"
    assert clip.mode == "codemix"


def test_english_transcriber_does_not_require_sarvam_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    deepgram, sarvam = voice_loop._create_transcriber("en", voice_loop._build_parser())

    assert deepgram is not None
    assert sarvam is None
    deepgram.close()


def test_collect_clips_requires_five_and_both_languages(tmp_path: Path) -> None:
    for filename in (
        "en-01.wav",
        "en-02.wav",
        "en-03.wav",
        "ta-01.wav",
        "ta-codemix-02.wav",
    ):
        (tmp_path / filename).write_bytes(b"audio")

    clips = voice_loop.collect_clips(tmp_path)

    assert len(clips) == 5
    assert {clip.language for clip in clips} == {"en", "ta"}
    assert sum(clip.mode == "codemix" for clip in clips) == 1

    (tmp_path / "en-03.wav").unlink()
    with pytest.raises(ValueError, match="Expected exactly 5"):
        voice_loop.collect_clips(tmp_path)


def test_deepgram_transcriber_posts_audio_and_extracts_transcript(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "en-01.wav"
    audio_path.write_bytes(b"wav-data")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": {
                    "channels": [
                        {"alternatives": [{"transcript": "  hello there  "}]}
                    ]
                }
            },
        )

    with httpx.Client(
        base_url="https://api.deepgram.com/v1/",
        transport=httpx.MockTransport(respond),
    ) as client:
        transcriber = voice_loop.DeepgramTranscriber("test-key", client=client)
        assert transcriber.transcribe(audio_path) == "hello there"

    assert len(requests) == 1
    assert requests[0].url.path == "/v1/listen"
    assert requests[0].headers["Authorization"] == "Token test-key"
    assert requests[0].headers["Content-Type"] == "audio/wav"
    assert requests[0].content == b"wav-data"


def test_sarvam_uses_tamil_mode_and_decodes_speech(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "ta-codemix.wav"
    audio_path.write_bytes(b"wav-data")
    calls: dict[str, object] = {}
    encoded_audio = base64.b64encode(b"RIFF-generated").decode("ascii")

    def transcribe(**kwargs: object) -> SimpleNamespace:
        calls["stt"] = kwargs
        return SimpleNamespace(transcript="வணக்கம் hello")

    def synthesize(**kwargs: object) -> SimpleNamespace:
        calls["tts"] = kwargs
        return SimpleNamespace(audios=[encoded_audio])

    fake_client = SimpleNamespace(
        speech_to_text=SimpleNamespace(transcribe=transcribe),
        text_to_speech=SimpleNamespace(convert=synthesize),
    )
    monkeypatch.setattr(voice_loop, "SarvamAI", lambda **_: fake_client)
    service = voice_loop.SarvamVoiceService("test-key")

    assert service.transcribe(audio_path, mode="codemix") == "வணக்கம் hello"
    assert service.synthesize("வணக்கம்", language="ta") == b"RIFF-generated"
    stt_call = calls["stt"]
    tts_call = calls["tts"]
    assert isinstance(stt_call, dict)
    assert stt_call["model"] == "saaras:v4"
    assert stt_call["mode"] == "codemix"
    assert stt_call["language_code"] == "ta-IN"
    assert isinstance(tts_call, dict)
    assert tts_call["language_code"] == "ta-IN"
    assert tts_call["output_audio_codec"] == "wav"


def test_openrouter_answerer_sends_language_and_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, str] = {}

    def chat_completion(
        *, model: str, system_prompt: str, user_prompt: str
    ) -> str:
        calls.update(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return "நன்றி"

    fake_client = SimpleNamespace(chat_completion=chat_completion)
    monkeypatch.setattr(voice_loop, "OpenRouterClient", lambda: fake_client)
    answerer = voice_loop.OpenRouterAnswerer()

    assert answerer.answer("வணக்கம்", language="ta") == "நன்றி"
    assert calls["model"] == "openai/gpt-4o-mini"
    assert "Tamil" in calls["user_prompt"]
    assert "வணக்கம்" in calls["user_prompt"]


def test_voice_loop_measures_each_stage_and_saves_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FakeDeepgram:
        def transcribe(self, audio_path: Path) -> str:
            return f"Question from {audio_path.name}?"

    class FakeSarvam:
        def transcribe(
            self, audio_path: Path, *, mode: voice_loop.TranscriptionMode
        ) -> str:
            return f"{audio_path.stem}:{mode}"

        def synthesize(self, text: str, *, language: voice_loop.Language) -> bytes:
            assert language == "en"
            assert text
            return b"generated-audio"

    class FakeAnswerer:
        def answer(
            self, transcript: str, *, language: voice_loop.Language
        ) -> str:
            return f"{transcript} {language}"

    ticks = iter(range(8))
    monkeypatch.setattr(voice_loop.time, "perf_counter", lambda: next(ticks))
    clip = voice_loop.VoiceClip(Path("en-01.wav"), "en", "transcribe")
    loop = voice_loop.VoiceLoop(
        deepgram=FakeDeepgram(),
        sarvam=FakeSarvam(),
        answerer=FakeAnswerer(),
    )

    result = loop.run_clip(clip, tmp_path / "outputs")

    assert (result.stt_ms, result.llm_ms, result.tts_ms, result.total_ms) == (
        1000,
        1000,
        1000,
        7000,
    )
    assert result.transcript == "Question from en-01.wav?"
    assert result.output_audio.read_bytes() == b"generated-audio"


def test_latency_report_requires_five_results_and_writes_stage_table(
    tmp_path: Path,
) -> None:
    results = [
        voice_loop.ClipResult(
            clip=voice_loop.VoiceClip(
                Path(f"{'en' if index == 0 else 'ta'}-{index:02}.wav"),
                "en" if index == 0 else "ta",
                "codemix" if index == 1 else "transcribe",
            ),
            transcript="transcript",
            stt_ms=1.0,
            llm_ms=2.0,
            tts_ms=3.0,
            total_ms=6.0,
            output_audio=tmp_path / f"reply-{index}.wav",
        )
        for index in range(5)
    ]
    report_path = tmp_path / "nested" / "latency.md"

    with pytest.raises(ValueError, match="exactly five"):
        voice_loop.write_latency_report(results[:4], report_path)
    voice_loop.write_latency_report(results, report_path)

    report = report_path.read_text(encoding="utf-8")
    assert "| Clip | Language / STT | STT ms | LLM ms | TTS ms | Total ms |" in report
    assert "Tamil / Sarvam (codemix)" in report
    assert "| 1.0 | 2.0 | 3.0 | 6.0 |" in report
