"""Compare acoustically detected Russian stress with the supplied voiceover text."""

import argparse
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import warnings
import wave

from script_text import parse_script, read_script


RATE = 16000
ACUTE = "\u0301"
VOWELS = "аеёиоуыэюя"
TOKEN = re.compile(r"[\w+\u0301\u0341]+(?:-[\w+\u0301\u0341]+)*")
RUSSIAN = re.compile(r"[а-яё]+", re.IGNORECASE)
METER_REPO = "siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
METER_REVISION = "c16b3af3db3095120efc1ebb73f6522442bcb3b1"
METER_FILES = {
    "meter2.py": "f02ec38a3798a3253a31dc7c1820d9fb27e41572f7b41c3a4aff30dc36797fd9",
    "head.pt": "323ffe740d6dd27f5aff63f1d767c596650399a7e7d544a2937cdb51cec21253",
}
CTC_REPO = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
CTC_REVISION = "2329100508896c6d9b157019803ab5601e6f3406"
CTC_FILES = ("config.json", "preprocessor_config.json", "vocab.json", "pytorch_model.bin")
ASR_REPO = "Systran/faster-whisper-small"
ASR_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
ASR_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
ACCENT_MODEL = "tiny2.1"


@dataclass(frozen=True)
class SpokenWord:
    key: str
    start: float
    end: float


@dataclass(frozen=True)
class Norm:
    word: str
    index: int
    context: str | None = None


@dataclass(frozen=True)
class Finding:
    time: float
    spoken: str
    expected: str
    context: str | None
    scene: str | None = None
    word_index: int | None = None


@dataclass
class Result:
    total: int
    matched: int = 0
    checked: int = 0
    findings: list[Finding] = field(default_factory=list)
    silent_scenes: tuple[str, ...] = ()


def progress(message):
    print(message, file=sys.stderr, flush=True)


def plain(word):
    return word.replace(ACUTE, "").replace("+", "")


def key(word):
    return plain(word).lower().replace("ё", "е")


def marked_index(word):
    positions = [pos for pos, letter in enumerate(word.lower()) if letter in VOWELS]
    marks = [
        index for index, pos in enumerate(positions)
        if word[pos].lower() == "ё"
        or (pos > 0 and word[pos - 1] == "+")
        or word[pos + 1:pos + 2] == ACUTE
    ]
    return marks[0] if len(marks) == 1 else None


def mark_stress(word, index):
    letters = list(plain(word))
    vowels = [pos for pos, letter in enumerate(letters) if letter.lower() in VOWELS]
    stressed = vowels[index]
    for pos in vowels:
        if pos != stressed:
            letters[pos] = letters[pos].translate(str.maketrans("ёЁ", "еЕ"))
    if letters[stressed].lower() != "ё":
        letters[stressed] += ACUTE
    return "".join(letters)


def eligible(word):
    return bool(RUSSIAN.fullmatch(plain(word))) and sum(
        letter in VOWELS for letter in word.lower()
    ) > 1


def tokenize(text):
    return [match for match in TOKEN.finditer(text) if plain(match.group()).strip("_")]


def matching_pairs(left, right):
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            yield block.a + offset, block.b + offset


def get_norms(text, tokens, accent):
    norms = {}
    offset = 0
    while offset < len(tokens):
        limit = min(offset + 45, len(tokens))
        end = offset + 1
        while end < limit:
            separator = text[tokens[end - 1].end():tokens[end].start()]
            if re.search(r"[.!?…]|\n\s*\n", separator):
                break
            end += 1
        words = [match.group() for match in tokens[offset:end]]
        phrase_end = tokens[end].start() if end < len(tokens) else len(text)
        phrase = text[tokens[offset].start():phrase_end].strip()
        accentuated = [item.group() for item in tokenize(accent.process_all(plain(phrase)))]
        automatic = dict(matching_pairs(list(map(key, words)), list(map(key, accentuated))))
        for index, word in enumerate(words):
            if not eligible(word):
                continue
            explicit = marked_index(word)
            if explicit is not None:
                norms[offset + index] = Norm(word, explicit)
            elif index in automatic:
                marked = accentuated[automatic[index]]
                expected = marked_index(marked)
                if expected is not None:
                    contextual = key(word) in accent.omographs or word.lower() not in accent.accents
                    norms[offset + index] = Norm(marked, expected, plain(phrase) if contextual else None)
        offset = end
    return norms


def anchor_runs(reference, spoken, scenes):
    anchors = matching_pairs([key(word) for word in reference], [word.key for word in spoken])
    run = []
    for ref, heard in anchors:
        if not RUSSIAN.fullmatch(plain(reference[ref]).replace("-", "")):
            continue
        if run:
            last_ref, last_heard = run[-1]
            if (scenes[ref] != scenes[last_ref]
                    or ref - last_ref > 3 or heard - last_heard > 3
                    or spoken[heard].start - spoken[last_heard].end > 1.15
                    or spoken[heard].end - spoken[run[0][1]].start > 12):
                yield run
                run = []
        run.append((ref, heard))
    if run:
        yield run


def extract_audio(media, wav_file, track):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg отсутствует в PATH.")
    process = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-copyts", "-start_at_zero", "-i", str(media), "-map", f"0:a:{track-1}",
         "-af", "aresample=16000:async=1:first_pts=0", "-ac", "1",
         "-c:a", "pcm_s16le", str(wav_file)],
        capture_output=True,
    )
    if process.returncode:
        details = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Не удалось извлечь аудиодорожку {track}. {details}")


def transcribe(asr_dir, wav_file):
    from faster_whisper import WhisperModel
    import numpy as np

    model = WhisperModel(str(asr_dir), device="cpu", compute_type="int8",
                         cpu_threads=min(os.cpu_count() or 1, 4), local_files_only=True)
    with wave.open(str(wav_file), "rb") as recording:
        audio = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2")
    audio = audio.astype(np.float32)
    audio /= 32768
    segments, _ = model.transcribe(
        audio, language="ru", word_timestamps=True, vad_filter=True, beam_size=3,
    )
    words = []
    for segment in segments:
        for item in segment.words or ():
            if not (math.isfinite(item.start) and math.isfinite(item.end)):
                continue
            for token in tokenize(item.word):
                words.append(SpokenWord(key(token.group()), item.start, item.end))
    return words


def require_files(directory, names):
    if any(not (directory / name).is_file() or (directory / name).stat().st_size == 0
           for name in names):
        raise RuntimeError(f"Нет файлов модели в {directory}. Выполни настройку с --prepare.")


def verify_meter(directory):
    require_files(directory, METER_FILES)
    for name, expected in METER_FILES.items():
        with (directory / name).open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Контрольная сумма {directory / name} отличается от опубликованной.")


def load_meter(runtime):
    import torch
    from torchaudio.functional import forced_align
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = runtime / "wav2vec2-ru"
    meter_dir = runtime / "meter"
    require_files(ctc_dir, CTC_FILES)
    verify_meter(meter_dir)
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        forced_align(torch.tensor([[[-2.0, -0.1], [-0.1, -2.0]]]),
                     torch.tensor([[1]], dtype=torch.int32))

    os.environ["METER2_DEVICE"] = "cpu"
    os.environ["METER2_CONF_MIN"] = "0.5"
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    spec = importlib.util.spec_from_file_location("meter2", meter_dir / "meter2.py")
    meter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meter)
    meter._Models.ctc = Wav2Vec2ForCTC.from_pretrained(ctc_dir, local_files_only=True).eval()
    meter._Models.proc = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir, local_files_only=True)
    meter._Models.vocab = json.loads((ctc_dir / "vocab.json").read_text(encoding="utf-8"))
    head = str(meter_dir / "head.pt")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Environment variable TORCH_FORCE_WEIGHTS_ONLY_LOAD.*")
        meter.load_head(head)
    return meter, head


def load_accent(runtime):
    from ruaccent import RUAccent

    path = runtime / "ruaccent"
    path.mkdir(parents=True, exist_ok=True)
    accent = RUAccent()
    accent.load(omograph_model_size=ACCENT_MODEL, use_dictionary=True, workdir=str(path))
    return accent


def prepare(runtime):
    from huggingface_hub import hf_hub_download

    for repo, revision, path, names in (
        (METER_REPO, METER_REVISION, runtime, ("meter/meter2.py", "meter/head.pt")),
        (CTC_REPO, CTC_REVISION, runtime / "wav2vec2-ru", CTC_FILES),
        (ASR_REPO, ASR_REVISION, runtime / "whisper-small", ASR_FILES),
    ):
        for name in names:
            target = path / name
            if not target.is_file() or not target.stat().st_size:
                progress(f"Загружаю {repo}/{name}")
                hf_hub_download(repo, name, revision=revision, local_dir=path, token=False)
    verify_meter(runtime / "meter")
    progress("Проверяю модели RUAccent.")
    load_accent(runtime)
    (runtime / "ready").touch()


def assess(wav_file, reference, spoken, norms, meter, head, min_margin, min_alignment, scenes=None):
    import numpy as np

    result = Result(sum(eligible(word) for word in reference))
    scenes = scenes if scenes is not None else (None,) * len(reference)
    with wave.open(str(wav_file), "rb") as recording:
        length = recording.getnframes()
        for run in anchor_runs(reference, spoken, scenes):
            indices = range(run[0][0], run[-1][0] + 1)
            candidates = [i for i in indices if eligible(reference[i])]
            result.matched += len(candidates)
            if not any(i in norms for i in candidates):
                continue
            anchors = dict(run)
            begin = max(0, round((spoken[run[0][1]].start - 0.18) * RATE))
            end = min(length, round((spoken[run[-1][1]].end + 0.18) * RATE))
            if end - begin < RATE // 5:
                continue
            recording.setpos(begin)
            audio = np.frombuffer(recording.readframes(end - begin), dtype="<i2")
            chunks = [plain(reference[i]) for i in indices]
            chunks = [word if re.fullmatch(r"[а-яё]+(?:-[а-яё]+)*", word, re.I) else "0"
                      for word in chunks]
            acoustic_text = " ".join(chunks)
            cyrillic = [i for i, word in zip(indices, chunks) if word != "0"]
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r"meter2\.judge failed:.*")
                warnings.filterwarnings("ignore", message=r"torchaudio\.functional\..*forced_align has been deprecated.*")
                detected = meter.judge(audio, RATE, acoustic_text, head=head)
            if len(detected) != len(cyrillic):
                raise RuntimeError("meter2 вернул количество слов, отличное от переданного текста.")
            for i, observation in zip(cyrillic, detected):
                stress = observation["best"]
                norm = norms.get(i)
                if norm is None or stress is None or observation["start"] is None:
                    continue
                time = begin / RATE + observation["start"]
                alignment = min_alignment if i in anchors else max(min_alignment, 0.82)
                if observation["align"] < alignment or observation["margin"] < min_margin:
                    continue
                if i in anchors:
                    anchor = spoken[anchors[i]]
                    if not anchor.start - 0.45 <= time <= anchor.end + 0.25:
                        continue
                result.checked += 1
                if stress != norm.index:
                    result.findings.append(Finding(
                        time, mark_stress(reference[i], stress),
                        mark_stress(norm.word, norm.index), norm.context, scenes[i], i,
                    ))
    return result


def timestamp(seconds):
    minutes, millis = divmod(max(0, round(seconds * 1000)), 60000)
    hours, minutes = divmod(minutes, 60)
    seconds, millis = divmod(millis, 1000)
    short = f"{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{hours:02d}:{short}" if hours else short


def scenes_for_revoice(script, tokens, findings):
    edits = {}
    for item in findings:
        if item.scene is None or item.word_index is None or item.context is not None:
            continue
        token = tokens[item.word_index]
        original = token.group()
        if key(original) != key(item.expected):
            continue
        if original.isupper():
            corrected = item.expected.upper()
        elif original[0].isupper():
            corrected = item.expected[0].upper() + item.expected[1:]
        else:
            corrected = item.expected[0].lower() + item.expected[1:]
        edits.setdefault(item.scene, {})[token.start()] = (token.end(), corrected)

    scenes = {}
    for index, (start, name) in enumerate(script.scene_starts):
        if name not in edits:
            continue
        end = script.scene_starts[index + 1][0] if index + 1 < len(script.scene_starts) else len(script.text)
        speech = script.text[start:end]
        for offset, (last, corrected) in sorted(edits[name].items(), reverse=True):
            if start <= offset < end:
                speech = speech[:offset - start] + corrected + speech[last - start:]
        scenes.setdefault(name, []).append(speech.strip())
    return {name: "\n\n".join(parts) for name, parts in scenes.items()}


def report(result, revoice=None):
    lines = ["# Проверка ударений", ""]
    findings = sorted(result.findings, key=lambda item: item.time)
    confirmed = [item for item in findings if item.context is None]
    contextual = [item for item in findings if item.context is not None]
    if not confirmed:
        lines.append("Среди проверенных слов уверенных расхождений нет." if result.checked
                     else "Уверенно проверить ударение не удалось ни в одном слове.")
    if any(item.scene is not None for item in findings):
        by_scene = {}
        for item in findings:
            by_scene.setdefault(item.scene, []).append(item)
        for scene, items in by_scene.items():
            if lines[-1]:
                lines.append("")
            lines += [f"## Сцена {scene}" if scene is not None else "## Сцена без номера", ""]
            lines.extend(finding_line(item) for item in items)
    else:
        lines.extend(finding_line(item) for item in confirmed)
        if contextual:
            lines += ["", "## Сверить по контексту", ""]
            lines.extend(finding_line(item) for item in contextual)
    lines += [
        "",
        f"Проверено **{result.checked}** из **{result.total}** многосложных русских слов.",
        f"Без сопоставления с записью — {result.total - result.matched}. "
        f"Сопоставлены, но пропущены при проверке — {result.matched - result.checked}.",
    ]
    if result.silent_scenes:
        lines.append("Сцены без выделенных реплик — " + ", ".join(result.silent_scenes) + ".")
    if revoice:
        lines += ["", "## Сцены для переозвучки"]
        for scene, speech in revoice.items():
            lines += ["", f"### Сцена {scene}", "", speech]
    return "\n".join(lines) + "\n"


def finding_line(item):
    address = (
        f"- `{timestamp(item.time)}` · как сказано — **{item.spoken}**"
        f" · как правильно — **{item.expected}**"
    )
    if item.context is None:
        return address
    context = " ".join(item.context.split())
    return f"{address} (предварительно) · сверить по контексту «{context}»"


def unit_interval(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Ожидается число от 0 до 1.")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("text", type=Path, nargs="?")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Download models and dictionaries.")
    parser.add_argument("--audio-track", type=int, default=1)
    parser.add_argument("--min-margin", type=unit_interval, default=0.70)
    parser.add_argument("--min-alignment", type=unit_interval, default=0.60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    runtime = args.runtime.resolve()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(runtime / "hf")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    try:
        if args.prepare:
            prepare(runtime)
            return 0
        if args.video is None or args.text is None or args.audio_track < 1:
            parser.error("Нужны видео, файл текста и номер аудиодорожки от 1.")
        if not args.video.is_file() or not args.text.is_file():
            raise ValueError("Укажи существующие локальные файлы видео и текста.")
        if args.output and any(
            args.output.resolve() == source.resolve()
            or (args.output.exists() and args.output.samefile(source))
            for source in (args.video, args.text)
        ):
            raise ValueError("Выбери отдельный файл для отчёта.")
        if not (runtime / "ready").is_file():
            raise RuntimeError(f"Модели в {runtime} ещё не подготовлены. Выполни --prepare.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        script = parse_script(read_script(args.text), captions=args.text.suffix.lower() in {".srt", ".vtt"})
        text = script.text
        tokens = tokenize(text)
        reference = [token.group() for token in tokens]
        if not any(eligible(word) for word in reference):
            raise ValueError("В тексте не найдено многосложных русских слов для проверки.")
        asr_dir = runtime / "whisper-small"
        require_files(asr_dir, ASR_FILES[:3])
        with tempfile.TemporaryDirectory(prefix=".russian-stress-", dir=Path.cwd()) as workdir:
            wav_file = Path(workdir) / "audio.wav"
            progress("Извлекаю аудиодорожку и сопоставляю её с текстом.")
            extract_audio(args.video.resolve(), wav_file, args.audio_track)
            spoken = transcribe(asr_dir, wav_file)
            progress("Определяю нормативные и произнесённые ударения.")
            if spoken:
                meter, head = load_meter(runtime)
                norms = get_norms(text, tokens, load_accent(runtime))
                result = assess(wav_file, reference, spoken, norms, meter, head,
                                args.min_margin, args.min_alignment, script.scene_numbers(tokens))
            else:
                result = Result(sum(eligible(word) for word in reference))
        result.silent_scenes = script.silent_scenes
        rendered = report(result, scenes_for_revoice(script, tokens, result.findings))
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
            print(str(args.output.resolve()))
        else:
            print(rendered, end="")
        return 0
    except Exception as error:
        progress(f"Проверка прервана. {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
