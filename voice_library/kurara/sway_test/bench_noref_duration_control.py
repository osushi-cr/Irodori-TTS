"""v2-duration-control を --no-ref（素 TTS）で叩くベンチ。

リファレンス wav を渡さずキャプションも無しで叩く「素の状態」での品質・速度を測る。
比較対象として現用本番（base v2 + ref + sway_8）と HF 基準条件（duration-control + no-ref + linear_30）。

Usage:
    cd ~/src/personal/Irodori-TTS
    uv run python voice_library/kurara/sway_test/bench_noref_duration_control.py
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import soundfile as sf  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest  # noqa: E402

REF_WAV = str(REPO / "voice_library/kurara/reference.wav")
OUT_DIR = REPO / "voice_library/kurara/sway_test/noref_duration_control"
NEWS_PATH = Path.home() / "src/github.com/osushi-cr/ai-tuber/data/news/news_script.md"

BASE_REPO = "Aratako/Irodori-TTS-500M-v2"
DC_REPO = "kizuna-intelligence/Irodori-TTS-500M-v2-duration-control"

CONDITIONS = [
    # name, repo_id, no_ref, num_steps, t_schedule_mode, sway_coeff
    ("A_base_ref_sway8", BASE_REPO, False, 8, "sway", -1.0),
    ("B_dc_noref_sway8", DC_REPO, True, 8, "sway", -1.0),
    ("C_dc_noref_linear30", DC_REPO, True, 30, "linear", 0.0),
]


def split_sentences(text: str, max_chars: int = 80, min_chars: int = 20) -> list[str]:
    parts = re.split(r"([。！？\n])", text)
    sentences: list[str] = []
    buf = ""
    for p in parts:
        buf += p
        if p in "。！？\n":
            s = buf.strip()
            if s:
                sentences.append(s)
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    merged: list[str] = []
    for s in sentences:
        if merged and len(merged[-1]) < min_chars and len(merged[-1]) + len(s) <= max_chars:
            merged[-1] += s
        else:
            merged.append(s)

    result: list[str] = []
    for s in merged:
        if len(s) <= max_chars:
            result.append(s)
            continue
        sub_parts = re.split(r"([、])", s)
        sub_buf = ""
        for sp in sub_parts:
            if len(sub_buf) + len(sp) > max_chars and sub_buf:
                result.append(sub_buf.strip())
                sub_buf = sp
            else:
                sub_buf += sp
        if sub_buf.strip():
            result.append(sub_buf.strip())
    return result


def estimate_seconds(text: str) -> float:
    est = len(text) / 4.5 + 1.0
    return max(4.0, min(30.0, est))


def load_sentences() -> list[str]:
    blocks: list[str] = []
    for line in NEWS_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("* "):
            line = line[2:]
        blocks.append(line)
    return split_sentences("\n".join(blocks))


def run_condition(
    name: str,
    repo_id: str,
    no_ref: bool,
    num_steps: int,
    t_schedule_mode: str,
    sway_coeff: float,
    sentences: list[str],
) -> list[dict]:
    print(f"\n=== {name} : {repo_id} / no_ref={no_ref} / num_steps={num_steps} / {t_schedule_mode} ===")
    ckpt = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
    runtime = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=ckpt,
        model_device="mps", model_precision="fp32",
        codec_device="mps", codec_precision="fp32",
    ))

    print("Warmup...")
    warm_req = SamplingRequest(
        text="ウォームアップ。",
        ref_wav=None if no_ref else REF_WAV,
        no_ref=no_ref,
        seconds=4.0, seed=42,
        num_steps=num_steps, t_schedule_mode=t_schedule_mode, sway_coeff=sway_coeff,
    )
    runtime.synthesize(warm_req)

    cond_dir = OUT_DIR / name
    cond_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total_elapsed = 0.0
    total_audio = 0.0
    for idx, sent in enumerate(sentences):
        seconds = estimate_seconds(sent)
        t0 = time.perf_counter()
        out = runtime.synthesize(SamplingRequest(
            text=sent,
            ref_wav=None if no_ref else REF_WAV,
            no_ref=no_ref,
            seconds=seconds, seed=42,
            num_steps=num_steps, t_schedule_mode=t_schedule_mode, sway_coeff=sway_coeff,
        ))
        elapsed = time.perf_counter() - t0
        audio = out.audio[0].squeeze().float().cpu().numpy()
        audio_sec = len(audio) / runtime.codec.sample_rate
        total_elapsed += elapsed
        total_audio += audio_sec
        wav_path = cond_dir / f"sent_{idx:02d}_len{len(sent):03d}.wav"
        sf.write(wav_path, audio, runtime.codec.sample_rate)
        rtf = elapsed / audio_sec if audio_sec > 0 else float("inf")
        rows.append({
            "condition": name, "idx": idx, "len": len(sent),
            "elapsed": f"{elapsed:.2f}", "audio_sec": f"{audio_sec:.2f}",
            "rtf": f"{rtf:.2f}", "wav": wav_path.name,
        })
        print(f"  [{idx:02d}] len={len(sent):3d} elapsed={elapsed:5.2f}s audio={audio_sec:5.2f}s RTF={rtf:.2f}")
    avg_rtf = total_elapsed / total_audio if total_audio > 0 else 0
    print(f"  TOTAL elapsed={total_elapsed:.2f}s audio={total_audio:.2f}s avg_RTF={avg_rtf:.2f}")
    rows.append({
        "condition": name, "idx": "TOTAL", "len": sum(len(s) for s in sentences),
        "elapsed": f"{total_elapsed:.2f}", "audio_sec": f"{total_audio:.2f}",
        "rtf": f"{avg_rtf:.2f}", "wav": "-",
    })
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sentences = load_sentences()
    print(f"sentences = {len(sentences)} 文")
    for i, s in enumerate(sentences):
        head = s[:50] + ("..." if len(s) > 50 else "")
        print(f"  [{i:02d}] len={len(s):3d} : {head}")

    all_rows: list[dict] = []
    for cond in CONDITIONS:
        all_rows.extend(run_condition(*cond, sentences=sentences))

    csv_path = OUT_DIR / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "idx", "len", "elapsed", "audio_sec", "rtf", "wav"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nResults CSV: {csv_path}")
    print(f"WAVs: {OUT_DIR}/<condition>/sent_NN_lenNNN.wav")


if __name__ == "__main__":
    main()
