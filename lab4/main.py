import json
import time
import os
from google import genai
from google.genai import types

os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


def task_1():
    print("\n--- ЗАВДАННЯ 1: Простий vs Просунутий prompt ---")
    sample_text = (
        "Фішинг — це вид шахрайства, за якого зловмисники видають себе за довірені "
        "організації, щоб виманити в користувача паролі або платіжні дані. Найчастіше атака "
        "починається з листа чи повідомлення з підробним посиланням. Захиститися допомагають "
        "двофакторна автентифікація та перевірка адреси відправника, проте жоден метод не "
        "дає стовідсоткової гарантії."
    )

    prompt_basic = f"Про що цей текст? Коротко перекажи головне:\n{sample_text}"
    prompt_advanced = f"""
    Ти — досвідчений наставник з курсу «Основи кібербезпеки».
    Поясни наведений текст студентам першого курсу, які ще не знайомі з темою.
    Дій строго за кроками:
    1. Сформулюй тему тексту одним реченням.
    2. Наведи рівно 3 ключові тези маркованим списком.
    3. Виділи 3 терміни та до кожного дай пояснення не довше 8 слів.
    4. Напиши підсумок, що не перевищує 20 слів.
    Вимоги: спирайся лише на інформацію з тексту, нічого не додавай від себе.
    Текст: {sample_text}
    """

    for name, p in [("ЗВИЧАЙНИЙ", prompt_basic), ("ПРОСУНУТИЙ", prompt_advanced)]:
        res = client.models.generate_content(model=MODEL, contents=p)
        print(f"\n[{name} PROMPT]:\n{res.text}")


def task_2():
    print("\n--- ЗАВДАННЯ 2: Декомпозиція задачі ---")
    text = (
        "Протокол TCP забезпечує надійну доставку даних між вузлами мережі. Перед передачею "
        "встановлюється з'єднання за допомогою триетапного рукостискання. Втрачені пакети "
        "надсилаються повторно, а швидкість передачі регулюється механізмом керування "
        "перевантаженням. На відміну від UDP, TCP гарантує порядок доставки пакетів."
    )

    single = client.models.generate_content(
        model=MODEL,
        contents=f"Склади 3 тестові запитання з чотирма варіантами відповіді (А–Г). Для кожного познач правильну відповідь, спираючись лише на текст:\n{text}"
    ).text
    print("\n[ОДИН ЗАГАЛЬНИЙ PROMPT]:\n", single)

    facts = client.models.generate_content(
        model=MODEL, contents=f"Виділи з тексту 4 найважливіші твердження, кожне окремим пунктом:\n{text}"
    ).text
    questions = client.models.generate_content(
        model=MODEL, contents=f"На основі цих тверджень сформулюй 3 запитання, що перевіряють розуміння, а не просте запам'ятовування:\n{facts}"
    ).text
    final_test = client.models.generate_content(
        model=MODEL, contents=f"До кожного запитання додай 4 варіанти відповіді (А–Г): один правильний і три правдоподібні хибні. Наприкінці вкажи літери правильних відповідей:\n{questions}"
    ).text
    print("\n[РЕЗУЛЬТАТ ДЕКОМПОЗИЦІЇ]:\n", final_test)


def task_3():
    print("\n--- ЗАВДАННЯ 3: Імітація ReAct ---")
    article = (
        "Торік у світі було продано понад 17 мільйонів електромобілів. "
        "Китай залишається найбільшим ринком із часткою понад половину продажів. "
        "Очевидно, що через десять років бензинові двигуни повністю зникнуть, адже "
        "електромобілі завжди будуть вигіднішими за будь-який інший транспорт."
    )
    prompt = f"""
    Розмежуй перевірювані факти та оціночні судження автора тексту.
    Працюй у стилі «Думка → Дія → Спостереження» і строго дотримуйся структури:
    1. Думка: коротко опиши, як саме ти відрізнятимеш факт від судження.
    2. Дія: розбери кожне речення окремо й познач його тип.
    3. Спостереження: перевір свої позначки — чи можна кожен «факт» підтвердити даними, а кожне «судження» — ні.
    4. Відповідь: підсумкові списки «Факти» та «Судження автора».
    Текст: {article}
    """
    res = client.models.generate_content(model=MODEL, contents=prompt)
    print(res.text)


def task_4():
    print("\n--- ЗАВДАННЯ 4: Структурований результат (JSON) ---")
    text = "Бінарний пошук знаходить елемент у відсортованому масиві, щоразу ділячи діапазон пошуку навпіл. Його складність становить O(log n), проте він потребує попереднього сортування даних."
    prompt = f"""
    Проаналізуй текст і поверни ЛИШЕ валідний JSON без пояснень та без markdown-розмітки.
    Структура:
    {{"topic": "...", "key_ideas": ["..."], "keywords": ["..."], "conclusion": "..."}}
    Вимоги: topic — до 6 слів; key_ideas — 2–3 пункти; keywords — 3–5 слів; conclusion — одне речення.
    Текст: {text}
    """
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    print("Сирий JSON:\n", res.text)
    data = json.loads(res.text)
    print("\nРозпарсено у Python -> Тема:", data["topic"])


def task_5():
    print("\n--- ЗАВДАННЯ 5: Робота з великим контекстом (Chunking) ---")
    doc = (
        "Розділ 1. Реляційні бази даних зберігають інформацію в таблицях зі строгою схемою. " * 12 +
        "\nРозділ 2. NoSQL-бази даних орієнтовані на гнучку схему та горизонтальне масштабування. " * 12 +
        "\nРозділ 3. Сучасні системи часто поєднують обидва підходи в межах однієї архітектури. " * 12
    )

    no_chunk = client.models.generate_content(
        model=MODEL, contents=f"Підготуй докладний конспект документа з розбивкою за розділами:\n{doc}"
    ).text

    chunk_size = 700
    chunks = [doc[i:i + chunk_size] for i in range(0, len(doc), chunk_size)]
    summaries = []
    for idx, ch in enumerate(chunks, 1):
        s = client.models.generate_content(
            model=MODEL, contents=f"Стисни фрагмент {idx} до 2 речень, зберігши ключові терміни:\n{ch}"
        ).text
        summaries.append(f"Фрагмент {idx}: {s}")

    final_chunked = client.models.generate_content(
        model=MODEL, contents="З'єднай ці часткові конспекти в цілісний підсумок обсягом в один абзац, без повторів:\n" + "\n".join(summaries)
    ).text

    print(f"\n[БЕЗ CHUNKING]:\n{no_chunk}")
    print(f"\n[ПІСЛЯ CHUNKING ({len(chunks)} фрагментів)]:\n{final_chunked}")


def task_6():
    print("\n--- ЗАВДАННЯ 6: Параметри temperature та top-p ---")
    prompt = "Придумай назву та короткий опис (2 речення) для мобільного застосунку, який допомагає студентам планувати підготовку до сесії."

    for temp in [0.0, 0.5, 1.0]:
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temp, top_p=0.95)
        )
        print(f"\n[Temperature = {temp}]:\n{res.text.strip()}")
        time.sleep(1)

    for p_val in [0.5, 0.8, 1.0]:
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.8, top_p=p_val)
        )
        print(f"\n[Top-P = {p_val}]:\n{res.text.strip()}")
        time.sleep(1)


if __name__ == "__main__":
    tasks = {
        "1": task_1,
        "2": task_2,
        "3": task_3,
        "4": task_4,
        "5": task_5,
        "6": task_6,
    }
    while True:
        choice = input("\nEnter task num 1-6, 0 for exit: ").strip()
        if choice == "0":
            break
        elif choice in tasks:
            tasks[choice]()
        else:
            print("ERROR::WRONG_NUM")
