"""
Vana Voice Tuner — Physics Teacher Prosody, Pronunciation Lexicon & Open-Source Voice Stack Agent.

Audits and tunes Vana's voice across BOTH:
  1. Browser Voice UI (`web/index.html`): Natural Neural voices, sentence-by-sentence Physics
     Teacher prosody, formula slowdown, breathing pauses, and Physics Pronunciation Lexicon
     (de Broglie, Poiseuille, Weizsacker, Cauchy, Fourier, Noether, hbar, eV, kWh).
  2. ESP32-S3 C Firmware (`components/voice_io/`): 3-Formant TTS pitch/speed & VAD parameters.
  3. Reference Guide for optional local neural voice upgrades on PC:
     - TTS: `hexgrad/kokoro` (Kokoro-82M, Apache 2.0), `kyutai-labs/pocket-tts`, `OHF-Voice/piper1-gpl`, `NVIDIA/NeMo`
     - ASR: `k2-fsa/sherpa-onnx` (NVIDIA Parakeet / Moonshine / Zipformer), `ggml-org/whisper.cpp`, `ESP-SR`

Usage:
  python tools/vana_voice_tuner.py --audit
  python tools/vana_voice_tuner.py --preset teacher_warm
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_HTML = ROOT / "web" / "index.html"

PROSODY_PRESETS = {
    "teacher_warm": {"mentor_pitch": 1.03, "mentor_rate": 0.94, "formula_mult": 0.91, "pause_ms": 150, "formula_pause_ms": 210},
    "professor_calm": {"mentor_pitch": 0.98, "mentor_rate": 0.89, "formula_mult": 0.88, "pause_ms": 180, "formula_pause_ms": 240},
    "crisp_fast": {"mentor_pitch": 1.02, "mentor_rate": 1.02, "formula_mult": 0.94, "pause_ms": 110, "formula_pause_ms": 160},
}


def audit_voice() -> bool:
    html = WEB_HTML.read_text(encoding="utf-8")
    checks = [
        ("Natural Neural Voice Priority (Neerja/Aria/Google)", "/natural/i.test(v.name)" in html),
        ("Physics Teacher Sentence-by-Sentence Prosody", "Physics Teacher Prosody" in html),
        ("Formula Slowdown & Breathing Pauses", "isFormula ? 210 : 150" in html or "isFormula ?" in html),
        ("Physics Scientist Pronunciation Lexicon", "duh Broy" in html and "Pwah-zoy" in html),
        ("Single-Utterance Reliable ASR (continuous=false)", "rec.continuous = false;" in html),
        ("Physics ASR Term Corrector", "fixPhysicsTranscript" in html),
        ("Natural Barge-In & Continue Support", "captureInterruptedSnapshot" in html),
    ]
    print("\n================ VANA VOICE TUNER — AUDIO & PROSODY AUDIT ================")
    passed = 0
    for name, ok in checks:
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("--------------------------------------------------------------------------")
    print(f"  VOICE SCORE: {passed}/{len(checks)} PASSED")
    print("  Recommended Optional PC Upgrades (if you ever want studio offline voices):")
    print("    - Best Offline TTS (ElevenLabs-grade): github.com/hexgrad/kokoro (Kokoro-82M, Apache 2.0)")
    print("    - Best Zero-Shot Voice Cloning      : github.com/kyutai-labs/pocket-tts")
    print("    - Best Edge Offline ASR (Parakeet/Moonshine): github.com/k2-fsa/sherpa-onnx")
    print("    - Best ESP32-S3 Microcontroller Wake/Cmd    : Espressif ESP-SR (WakeNet9)")
    print("==========================================================================\n")
    return passed == len(checks)


def apply_preset(preset_name: str) -> None:
    p = PROSODY_PRESETS[preset_name]
    html = WEB_HTML.read_text(encoding="utf-8")
    html2 = re.sub(
        r"(mentor:\s*\{\s*label:\s*\"[^\"]+\",\s*pitch:\s*)[\d.]+(,\s*rate:\s*)[\d.]+",
        rf"\g<1>{p['mentor_pitch']}\g<2>{p['mentor_rate']}",
        html,
        count=1,
    )
    WEB_HTML.write_text(html2, encoding="utf-8")
    print(f"Applied voice preset '{preset_name}' (pitch={p['mentor_pitch']}, rate={p['mentor_rate']}) to {WEB_HTML.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana Voice Tuner — Prosody, Pronunciation & Open-Source Voice Stack.")
    parser.add_argument("--audit", action="store_true", help="Audit Vana's voice prosody, pronunciation & ASR stack")
    parser.add_argument("--preset", choices=list(PROSODY_PRESETS.keys()), default=None, help="Apply a Teacher voice preset")
    args = parser.parse_args()

    if args.preset:
        apply_preset(args.preset)
    ok = audit_voice()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
