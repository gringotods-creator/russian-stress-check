# Локальная настройка

Нужны Python 3.11–3.13, FFmpeg в PATH и около 8 ГБ свободного места для установки и весов. Сеть нужна для первоначальной установки. После неё файл видео и текст обрабатываются на компьютере. Анализ использует временную папку в текущей рабочей директории.

## Windows

Открой папку клонированного репозитория в Codex. Скилл находится в `.agents/skills/russian-stress-check`. Для установки из архива распакуй папку `russian-stress-check` в `%USERPROFILE%\.agents\skills`. [Документация Codex](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills)

Запусти один раз из PowerShell. Для клонированного репозитория запускай команды из его корня. При необходимости подставь собственные пути к скиллу и среде.

```powershell
$repoSkill = Join-Path (Get-Location) '.agents\skills\russian-stress-check'
$skill = if (Test-Path -LiteralPath (Join-Path $repoSkill 'SKILL.md')) {
    $repoSkill
} else {
    Join-Path $env:USERPROFILE '.agents\skills\russian-stress-check'
}
$runtime = Join-Path (Get-Location) 'work\russian-stress-runtime'
python -m venv (Join-Path $runtime 'venv')
$skillPython = Join-Path $runtime 'venv\Scripts\python.exe'
& $skillPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
& $skillPython -m pip install -r (Join-Path $skill 'scripts\requirements.txt')
python (Join-Path $skill 'scripts\run.py') --runtime $runtime --prepare
@{runtime = $runtime} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $skill 'runtime.json')
```

Для разового запуска с другой средой передай `--runtime`. Если загрузка прервалась, повтори `--prepare`. При ошибке неполного набора файлов RUAccent укажи для настройки новую директорию среды или восстанови недостающие файлы из репозитория `ruaccent/accentuator`.

## Компоненты

Скрипт загружает код и веса `meter2` из фиксированной ревизии и сверяет SHA-256. Автор позиционирует детектор как исследовательский инструмент. Пакет скилла содержит интеграцию и инструкции. [meter2](https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf/blob/main/README.md#evaluation)

`faster-whisper` с моделью small сопоставляет слова в предоставленном тексте с записью. RUAccent работает с текстом без знаков ударения и даёт ожидаемый вариант. Если в тексте есть явная разметка отдельного слова, она имеет приоритет. При низкой уверенности или отсутствии совпадения скрипт учитывает слово в охвате отчёта. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [RUAccent](https://github.com/Den4ikAI/ruaccent)
