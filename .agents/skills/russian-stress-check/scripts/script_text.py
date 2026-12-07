"""Read a voiceover transcript or extract the designated speech from a screenplay."""

from bisect import bisect_right
from dataclasses import dataclass
import re
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile


NUMBER = r"\d+(?:\.\d+)*(?:[a-zа-яё])?"
SCENE = re.compile(rf"^\[?\s*(?:сцена|scene)\s*(?:№|#)?\s*({NUMBER})\b", re.I)
HEADING = re.compile(r"^(#{1,6})\s+")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
CAPTION_TIME = re.compile(r"\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s+-->")
PROMPT = re.compile(r"(?<!\w)(?:промп?т\w*|prompts?)(?!\w)", re.I)
VOICE_FIELDS = {
    "озвучка", "озвучивание", "текст озвучки", "текст для озвучки",
    "закадровый текст", "закадровый голос", "голос за кадром",
    "диктор", "текст диктора", "нарратор", "реплика", "реплики",
    "реплики персонажей", "диалог", "диалоги", "voiceover", "voice over",
    "voice-over", "vo", "v.o.",
}
DIRECTION = re.compile(
    r"^(?:видео(?:ряд)?|визуал\w*|кадр\w*|камера|изображение|экран\w*|титры|"
    r"субтитры|текст на экране|действие|описание|звук\w*|музыка|"
    r"монтаж|переход|план|локация|свет|эффект\w*|примечани\w*|"
    r"таймкод|длительность|генераци\w*|b[ -]?roll|sfx|visual\w*|"
    r"sound|music|duration|notes|action)(?!\w)",
    re.I,
)
SCENE_FIELDS = {"сцена", "номер сцены", "№ сцены", "номер", "№", "scene", "scene number"}
DIALOGUE_FIELDS = {"реплика", "реплики", "реплики персонажей", "диалог", "диалоги"}
NO_SPEECH = re.compile(
    r"^(?:без (?:озвучки|речи|реплик)|нет озвучки|не озвучивать|"
    r"отсутствует|нет|только музыка|тишина|[-–—]+)$", re.I,
)
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class ScriptText:
    text: str
    scene_starts: tuple[tuple[int, str], ...] = ()
    silent_scenes: tuple[str, ...] = ()

    def scene_numbers(self, tokens):
        if not self.scene_starts:
            return (None,) * len(tokens)
        starts = [offset for offset, _ in self.scene_starts]
        return tuple(self.scene_starts[bisect_right(starts, token.start()) - 1][1]
                     for token in tokens)


def unformat(line):
    line = HEADING.sub("", line.strip())
    line = re.sub(r"^[-*•]\s+", "", line)
    return line.replace("**", "").replace("__", "").strip()


def voice_field(label):
    label = unformat(label).casefold().strip().rstrip(":")
    if PROMPT.search(label):
        return False
    label = re.sub(r"\s*\([^()]*\)$", "", label)
    return label in VOICE_FIELDS


def split_field(line):
    pair = re.split(r"\s*(?::|\s+[—–-]\s+)\s*", line, maxsplit=1)
    return (pair[0], True, pair[1]) if len(pair) == 2 else (line, False, "")


def scene_table(rows):
    if not rows:
        return ""
    fields = [unformat(cell).casefold() for cell in rows[0]]
    scene_column = next((i for i, label in enumerate(fields) if label in SCENE_FIELDS), None)
    voice_columns = [i for i, label in enumerate(fields) if voice_field(label)]
    if scene_column is None or not voice_columns:
        return ""
    lines = []
    established_scene = False
    for row in rows[1:]:
        if len(row) != len(fields):
            continue
        number_cell = unformat(row[scene_column])
        scene = SCENE.match(number_cell)
        number = scene.group(1) if scene else number_cell.lstrip("№# ").strip()
        if number:
            if not re.fullmatch(NUMBER, number, re.I):
                established_scene = False
                continue
            lines.append(f"Сцена {number}")
            established_scene = True
        if established_scene:
            for index in voice_columns:
                lines.extend(f"Озвучка: {speech.strip()}" for speech in row[index].splitlines()
                             if speech.strip())
    return "\n".join(lines)


def word_paragraph(paragraph):
    pieces = []
    for part in paragraph.iter():
        if part.tag == W + "t":
            pieces.append(part.text or "")
        elif part.tag == W + "tab":
            pieces.append(" ")
        elif part.tag in {W + "br", W + "cr"}:
            pieces.append("\n")
    style = paragraph.find(f"{W}pPr/{W}pStyle")
    if style is not None:
        heading = re.fullmatch(r"Heading([1-6])", style.get(W + "val", ""), re.I)
        if heading:
            return "#" * int(heading.group(1)) + " " + "".join(pieces)
    return "".join(pieces)


def word_text(path):
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    body = root.find(W + "body")
    if body is None:
        return ""
    blocks = []
    for item in body:
        if item.tag == W + "p":
            blocks.append(word_paragraph(item))
        elif item.tag == W + "tbl":
            rows = [
                ["\n".join(map(word_paragraph, cell.findall(W + "p"))) for cell in row.findall(W + "tc")]
                for row in item.findall(W + "tr")
            ]
            # Unrecognised tables may hold prompts and on-screen text in adjacent cells.
            blocks.append(scene_table(rows))
    return "\n".join(blocks)


def read_script(path):
    suffix = path.suffix.lower()
    if suffix == ".docx":
        text = word_text(path)
    elif suffix in {".txt", ".md", ".srt", ".vtt"}:
        data = path.read_bytes()
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1251")
    else:
        raise ValueError("Поддерживаются TXT, MD, DOCX, SRT и VTT.")
    if suffix in {".srt", ".vtt"}:
        captions = []
        in_cue = False
        for line in text.splitlines():
            if CAPTION_TIME.search(line):
                in_cue = True
            elif not line.strip():
                in_cue = False
            elif in_cue:
                captions.append(re.sub(r"<[^>]*>", "", line))
        text = "\n".join(captions)
    return unicodedata.normalize("NFC", text)


def markdown_rows(line):
    return [cell.strip().replace(r"\|", "|") for cell in
            re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def script_lines(text):
    lines = iter(text.splitlines())
    line = next(lines, None)
    fence = None
    while line is not None:
        fence_marker = FENCE.match(line)
        if fence_marker:
            marker = fence_marker.group(1)
            if fence is None:
                fence = marker
                yield ""  # End a preceding field before a fenced prompt.
            elif marker.startswith(fence) and not line[fence_marker.end():].strip():
                fence = None
            line = next(lines, None)
        elif fence is not None:
            line = next(lines, None)
        elif line.lstrip().startswith("|"):
            table = []
            while line is not None and line.lstrip().startswith("|"):
                table.append(markdown_rows(line))
                line = next(lines, None)
            if len(table) >= 2 and all(re.fullmatch(r":?-{3,}:?", cell) for cell in table[1]):
                yield from scene_table(table[:1] + table[2:]).splitlines()
        else:
            yield line
            line = next(lines, None)


def spoken_text(line, dialogue):
    # Character names and acting directions inside a designated dialogue block.
    if not dialogue:
        return line.strip()
    line = re.sub(r"^\s*\([^()]+\)\s*", "", line)
    match = re.match(r"^\s*[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z-]+(?:\s*\([^()]+\))?\s*:\s*(.+)", line)
    return (match.group(1) if match else line).strip()


def is_silent(line):
    return bool(NO_SPEECH.fullmatch(line.strip(" .![]()«»")))


def parse_script(text, *, captions=False):
    if captions:
        return ScriptText(text)

    blocks = [(None, [])]
    structured = False
    active = False
    dialogue = False
    pending = False
    blocked = None
    prompt_indent = None
    prompt_body = False
    silent = False
    source_lines = list(script_lines(text))
    for raw in source_lines:
        stripped = raw.strip()
        heading = HEADING.match(stripped)
        level = len(heading.group(1)) if heading else None
        line = unformat(raw)
        if not line:
            active = active and pending
            prompt_body = False
            continue

        # A subsection inside a marked prompt belongs to that prompt until its
        # heading level closes. An indented/quoted cue cannot open a new block.
        if blocked is not None:
            if level is None or level > blocked:
                continue
            blocked = None
        expanded = raw.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip())
        if prompt_indent is not None and (indent > prompt_indent or stripped.startswith(">")):
            continue
        if prompt_body and level is None:
            continue
        if stripped.startswith(">"):
            quoted = unformat(line.lstrip("> "))
            label, separator, _ = split_field(quoted)
            if separator and (PROMPT.search(label) or DIRECTION.match(label)):
                structured, active, pending = True, False, False
                prompt_indent = indent
            elif active:
                blocks[-1][1].append(spoken_text(quoted, dialogue))
                pending = False
            continue

        scene = SCENE.match(line)
        if scene:
            blocks.append((scene.group(1), []))
            prompt_indent = None
            prompt_body = False
            silent = is_silent(line[scene.end():].lstrip(" ]–—-:"))
            structured, active, pending = True, False, False
            continue
        label, separator, content = split_field(line)
        if voice_field(label):
            prompt_indent = None
            prompt_body = False
            structured, active, pending = True, not silent and not is_silent(content), not content.strip()
            dialogue = label.casefold().strip() in DIALOGUE_FIELDS
            if active and content.strip():
                blocks[-1][1].append(spoken_text(content, dialogue))
            continue
        prompt = bool(PROMPT.search(label)) if separator or level else bool(PROMPT.match(label))
        if prompt or (DIRECTION.match(label) and (separator or level or label.isupper())):
            structured, active, pending = True, False, False
            if prompt:
                if level is not None:
                    blocked = level
                else:
                    prompt_indent = indent
                    prompt_body = not content.strip()
            continue
        if heading:
            active = False
        elif active:
            speech = spoken_text(line, dialogue)
            if is_silent(speech):
                active, pending = False, False
            elif speech:
                blocks[-1][1].append(speech)
                pending = False

    if not structured:
        return ScriptText("\n".join(source_lines))
    numbered = [(number, lines) for number, lines in blocks if number is not None]
    if not numbered:
        voice = "\n".join(blocks[0][1])
        if not voice.strip():
            raise ValueError("В сценарии не выделены реплики для озвучки.")
        return ScriptText(voice)

    starts = []
    chunks = []
    skipped = []
    offset = 0
    for number, lines in numbered:
        speech = "\n".join(lines).strip()
        if not speech:
            skipped.append(number)
            continue
        starts.append((offset, number))
        chunks.append(speech)
        offset += len(speech) + 2
    if not chunks:
        raise ValueError("В пронумерованных сценах не выделены реплики для озвучки.")
    spoken_scenes = {number for _, number in starts}
    silent_scenes = tuple(number for number in dict.fromkeys(skipped) if number not in spoken_scenes)
    return ScriptText("\n\n".join(chunks), tuple(starts), silent_scenes)
