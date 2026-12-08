import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


MODEL = "gemini-3.5-flash-lite"
PAUSE = 2
TARGET_FILE = "results.md"
PLACEHOLDER = "_(напишіть свій висновок)_"

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / "apikey.env")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

ANALYZER_SYSTEM = (
    "Ти допомагаєш оформити звіт із лабораторної роботи з промпт-інжинірингу. "
    "Напиши стислий, змістовний висновок (2–4 речення) українською мовою до наведеного експерименту. "
    "Оціни: чи дотрималася модель усіх обмежень (кількість речень/слів, формат, мова, задана роль) "
    "та наскільки якісною є відповідь. Якщо в контексті є попередні приклади з цього ж завдання "
    "(наприклад, Zero-shot перед Few-shot, базовий промпт перед вдосконаленим або інші ролі), "
    "обов'язково зроби коротке порівняння. Пиши одразу текст висновку без заголовків і вступних фраз."
)


def ask(prompt, system=ANALYZER_SYSTEM, retries=4):
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=prompt, config=config
            )
            time.sleep(PAUSE)
            return (response.text or "").strip()
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                wait = PAUSE * (attempt + 1)
                print(f"  Помилка {e.code}, чекаю {wait} с і повторюю...")
                time.sleep(wait)
            else:
                raise


def analyze_file():
    file_path = BASE_DIR / TARGET_FILE
    if not file_path.exists():
        print(f"Файл {TARGET_FILE} не знайдено! Спочатку запустіть перший скрипт.")
        return

    content = file_path.read_text(encoding="utf-8")
    parts = content.split("\n---\n")

    current_section = ""
    section_history = []
    updated_parts = []

    for idx, part in enumerate(parts):
        section_match = re.search(r"^## .+$", part, flags=re.MULTILINE)
        if section_match:
            current_section = section_match.group(0)
            section_history = []

        if PLACEHOLDER not in part:
            updated_parts.append(part)
            continue

        title_match = re.search(r"^### (.+)$", part, flags=re.MULTILINE)
        title = title_match.group(1) if title_match else f"Блок {idx + 1}"
        print(f"Аналізую: {title}...")

        context_text = "\n\n".join(section_history)
        prompt_for_ai = (
            f"Розділ лабораторної: {current_section}\n\n"
            + (f"Попередні результати в цьому розділі (для порівняння):\n{context_text}\n\n" if context_text else "")
            + f"Поточний блок для аналізу:\n{part.replace(PLACEHOLDER, '').strip()}"
        )

        analysis = ask(prompt_for_ai)
        analysis = re.sub(r"^\*{0,2}Аналіз:?\*{0,2}\s*", "", analysis).strip()

        updated_part = part.replace(PLACEHOLDER, analysis)
        updated_parts.append(updated_part)
        section_history.append(updated_part)

        file_path.write_text("\n---\n".join(updated_parts + parts[idx + 1:]), encoding="utf-8")
        print(f"  Висновок додано: {analysis}\n")

    print(f"Готово! Усі висновки вписано у файл {TARGET_FILE}.")


if __name__ == "__main__":
    analyze_file()
