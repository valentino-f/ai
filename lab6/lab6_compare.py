import sys
import time
from pathlib import Path

import rag_lab5 as r

r.DB_DIR = "chroma_db_lab6"
r.COLLECTION_NAME = "lab6_kb"

KB_DIR = Path("kb")
RESULTS_FILE = "results_lab6.md"
RAG_TOP_K = 3

CATEGORIES = ["програмування", "штучний інтелект", "бази даних", "комп'ютерні мережі"]
UNKNOWN = "невизначено"

KB_CATEGORY = {
    "programming.txt": "програмування",
    "artificial_intelligence.txt": "штучний інтелект",
    "databases.txt": "бази даних",
    "networks.txt": "комп'ютерні мережі",
}

TESTS = [
    ("Цикл for у Python дозволяє перебирати елементи послідовності.", "програмування"),
    ("Згорткова нейронна мережа виділяє ознаки із зображень за допомогою фільтрів.", "штучний інтелект"),
    ("Первинний ключ однозначно ідентифікує кожен рядок таблиці.", "бази даних"),
    ("Маршрутизатор пересилає пакети між мережами на основі IP-адрес.", "комп'ютерні мережі"),
    ("Функція викликає саму себе, доки не буде досягнуто базового випадку.", "програмування"),
    ("Індекс у СУБД прискорює пошук записів, але уповільнює вставку нових.", "бази даних"),
    ("Протокол TCP встановлює з'єднання за допомогою триетапного рукостискання.", "комп'ютерні мережі"),
    ("Модель мінімізує функцію втрат методом градієнтного спуску під час навчання.", "штучний інтелект"),

    ("SELECT * FROM orders JOIN customers ON orders.customer_id = customers.id;", "бази даних"),
    ("Бібліотека scikit-learn дозволяє навчити класифікатор на Python за кілька рядків коду.", "штучний інтелект"),
]

CATEGORIES_LINE = ", ".join(CATEGORIES)

PROMPT_ZERO = f"""Визнач категорію наведеного тексту.
Можливі категорії: {CATEGORIES_LINE}.
Поверни лише назву категорії.

Текст: {{text}}"""

PROMPT_RAG = f"""Використовуючи наведений контекст (описи категорій), визнач категорію наведеного тексту.
Можливі категорії: {CATEGORIES_LINE}.
Поверни лише назву категорії.

Контекст:
{{context}}

Текст: {{text}}

Категорія:"""

FEW_SHOT_EXAMPLES = [
    ("Python є мовою програмування високого рівня.", "програмування"),
    ("Клас описує поля та методи об'єктів певного типу.", "програмування"),
    ("Налагодження коду допомагає знайти й виправити помилки в програмі.", "програмування"),
    ("Нейронна мережа складається з набору взаємопов'язаних нейронів.", "штучний інтелект"),
    ("Перенавчання виникає, коли модель надто точно запам'ятовує навчальну вибірку.", "штучний інтелект"),
    ("Бібліотека TensorFlow використовується для побудови моделей глибокого навчання.", "штучний інтелект"),
    ("Реляційна база даних зберігає інформацію у вигляді таблиць.", "бази даних"),
    ("Оператор UPDATE змінює значення полів у записах таблиці.", "бази даних"),
    ("Транзакція в СУБД має властивості ACID.", "бази даних"),
    ("Протокол DNS перетворює доменні імена на IP-адреси.", "комп'ютерні мережі"),
    ("Комутатор з'єднує пристрої в межах локальної мережі Ethernet.", "комп'ютерні мережі"),
    ("Брандмауер фільтрує мережевий трафік за заданими правилами.", "комп'ютерні мережі"),
]


def build_few_shot_prompt(text: str) -> str:
    header = (
        "Визнач категорію навчального тексту.\n"
        f"Можливі категорії: {CATEGORIES_LINE}.\n"
        "Поверни лише назву категорії.\n\n"
    )
    shots = "".join(f"Текст:\n{t}\nКатегорія:\n{c}\n\n" for t, c in FEW_SHOT_EXAMPLES)
    return header + shots + f"Текст:\n{text}\nКатегорія:"


def normalize(s: str) -> str:
    return s.lower().replace("’", "'").replace("ʼ", "'").replace("`", "'").strip()


def parse_category(answer: str) -> str:
    a = normalize(answer)
    found = [c for c in CATEGORIES if c in a]
    return found[0] if len(found) == 1 else UNKNOWN


def classify_prompt(text: str):
    raw = r.ask_llm(PROMPT_ZERO.format(text=text), temperature=0.0)
    return parse_category(raw), raw, None


def classify_rag(text: str):
    hits = r.retrieve(text, k=RAG_TOP_K)
    context = "\n\n".join(
        f"[Опис категорії «{KB_CATEGORY.get(h['source'], h['source'])}»]\n{h['text']}" for h in hits
    )
    raw = r.ask_llm(PROMPT_RAG.format(context=context, text=text), temperature=0.0)
    top = hits[0]
    info = f"{KB_CATEGORY.get(top['source'], top['source'])} ({top['similarity']:.2f})"
    return parse_category(raw), raw, info


def classify_few_shot(text: str):
    raw = r.ask_llm(build_few_shot_prompt(text), temperature=0.0)
    return parse_category(raw), raw, None


APPROACHES = {
    "Prompt": classify_prompt,
    "RAG": classify_rag,
    "Few-shot": classify_few_shot,
}


def build_kb() -> None:
    chunks = r.load_and_chunk(KB_DIR)
    r.print_structure(chunks)
    print(f"\nСтворення embeddings для {len(chunks)} фрагментів...")
    vectors = r.embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    col = r.get_collection(reset=True)
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "chunk_no": c["chunk_no"]} for c in chunks],
    )
    print(f"База знань готова: {col.count()} записів.")


def run_approach(name: str):
    func = APPROACHES[name]
    results, start = [], time.time()
    for i, (text, correct) in enumerate(TESTS, 1):
        pred, raw, info = func(text)
        ok = pred == correct
        extra = f"  | top-1: {info}" if info else ""
        print(f"  [{i:>2}] {'OK ' if ok else 'ERR'}  очікувано: {correct:<20} отримано: {pred:<20}{extra}")
        results.append({"pred": pred, "raw": raw, "info": info, "ok": ok})
    return results, time.time() - start


def accuracy(results) -> tuple[int, float]:
    n = sum(x["ok"] for x in results)
    return n, n / len(results) * 100


def mark(item) -> str:
    return f"{item['pred']} {'✓' if item['ok'] else '✗'}"


def run_single(name: str) -> None:
    print(f"\n=== {name} ===")
    results, sec = run_approach(name)
    n, acc = accuracy(results)
    print(f"\nПравильних: {n}/{len(TESTS)}   Accuracy = {acc:.0f}%   Час: {sec:.1f} с")


def full_experiment() -> None:
    all_results, timing = {}, {}
    for name in APPROACHES:
        print(f"\n=== {name} ===")
        all_results[name], timing[name] = run_approach(name)

    lines = ["# Результати лабораторної №6\n", "## Порівняльна таблиця (завдання 5)\n"]
    lines += [
        "| № | Вхідні дані | Правильна відповідь | Prompt | RAG | Імітація Fine-tuning |",
        "|---|-------------|---------------------|--------|-----|----------------------|",
    ]
    for i, (text, correct) in enumerate(TESTS):
        short = text if len(text) <= 70 else text[:70] + "…"
        lines.append(
            f"| {i + 1} | {r.md_cell(short)} | {correct} | "
            f"{mark(all_results['Prompt'][i])} | {mark(all_results['RAG'][i])} | {mark(all_results['Few-shot'][i])} |"
        )

    lines += ["", "## Точність і витрати\n", "| Підхід | Правильних | Accuracy | Час, с | Запитів до LLM |", "|--------|-----------|----------|--------|----------------|"]
    print("\n=== ПІДСУМОК ===")
    for name in APPROACHES:
        n, acc = accuracy(all_results[name])
        calls = len(TESTS)
        lines.append(f"| {name} | {n}/{len(TESTS)} | {acc:.0f}% | {timing[name]:.1f} | {calls} |")
        print(f"  {name:<9} {n}/{len(TESTS)}  Accuracy = {acc:.0f}%  час = {timing[name]:.1f} с")

    lines += ["", "## Retrieval у підході RAG (top-1 фрагмент)\n", "| № | Правильна категорія | Top-1 з бази (similarity) |", "|---|---------------------|---------------------------|"]
    for i, (_, correct) in enumerate(TESTS):
        lines.append(f"| {i + 1} | {correct} | {all_results['RAG'][i]['info']} |")

    wrong = [(name, i + 1) for name in APPROACHES for i, x in enumerate(all_results[name]) if not x["ok"]]
    lines += ["", "## Помилки\n"]
    lines += [f"- {name}, приклад №{n}" for name, n in wrong] or ["- помилок немає"]

    Path(RESULTS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nТаблиці збережено у {RESULTS_FILE}")


def custom_text() -> None:
    text = input("\nВведіть текст для класифікації: ").strip()
    if not text:
        return
    for name, func in APPROACHES.items():
        pred, raw, info = func(text)
        extra = f"   (top-1 з бази: {info})" if info else ""
        print(f"  {name:<9} → {pred}{extra}")


MENU = """
===== Лабораторна №6. Prompt vs RAG vs Fine-tuning (імітація) =====
1. Побудувати базу знань для RAG
2. Підхід 1: Prompt Engineering
3. Підхід 2: RAG
4. Підхід 3: імітація Fine-tuning (few-shot)
5. Повний експеримент + таблиці (завдання 5)
6. Класифікувати власний текст усіма підходами
0. Вихід
Ваш вибір: """


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    while True:
        choice = input(MENU).strip()
        if choice == "0":
            return
        if choice == "1":
            build_kb()
        elif choice == "2":
            run_single("Prompt")
        elif choice == "3":
            run_single("RAG")
        elif choice == "4":
            run_single("Few-shot")
        elif choice == "5":
            full_experiment()
        elif choice == "6":
            custom_text()
        else:
            print("Невідомий пункт меню.")


if __name__ == "__main__":
    main()
