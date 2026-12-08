from core import Comparison, MultiAgentSystem, RunResult

DEMO_TASKS = [
    "Підготуй навчальний матеріал на тему «Нормалізація баз даних» для студентів першого курсу: "
    "ключові поняття, коротке пояснення та 3 тестові запитання.",
    "Підготуй тест із 4 запитань (по 4 варіанти відповіді, одна правильна) на тему «Протоколи TCP і UDP» "
    "та вкажи правильні відповіді.",
    "Проаналізуй текст: визнач тему, виділи 3 ключові ідеї та сформуй короткий висновок. Текст: "
    "«Хмарні обчислення дозволяють компаніям орендувати обчислювальні ресурси замість купівлі власного "
    "обладнання. Це знижує початкові витрати та спрощує масштабування, проте створює залежність від "
    "провайдера і вимагає уваги до безпеки даних.»",
]


def cell(text: str, limit: int = 200) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit] + "…"


def save_demo_report(results: list[RunResult], path: str = "results.md") -> None:
    rows, details = [], []
    for n, r in enumerate(results, 1):
        plan = "; ".join(f"{i}) {s.title}" for i, s in enumerate(r.plan.subtasks, 1))
        review = r.reviews[-1].short() + (f"; виправлень: {r.revisions}" if r.revisions else "")
        rows.append(f"| {n} | {cell(r.task, 120)} | {cell(plan, 300)} | {cell(r.draft)} | {cell(review, 250)} | {cell(r.final)} |")
        subtasks = "\n\n".join(f"**Підзадача {i}. {x['title']}**\n\n{x['output']}" for i, x in enumerate(r.results, 1))
        reviews = "\n".join(f"{i}. {rv.short()}" for i, rv in enumerate(r.reviews, 1))
        details.append(
            f"### Задача {n}\n\n**Запит:** {r.task}\n\n**План:** {r.plan.task_summary}\n\n"
            f"**Виконані підзадачі:**\n\n{subtasks}\n\n**Перевірки:**\n\n{reviews}\n\n"
            f"**Фінальна відповідь:**\n\n{r.final}\n\n*Викликів LLM: {r.calls}, час: {r.seconds:.1f} с*\n"
        )
    text = (
        "# Результати тестування мультиагентної системи\n\n"
        "| № | Завдання | План | Результат виконавця | Перевірка | Фінальний результат |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n## Детально\n\n" + "\n".join(details)
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nТаблицю результатів збережено у {path}")


def save_comparison_report(c: Comparison, path: str = "comparison.md") -> None:
    multi_review = c.multi.reviews[-1]
    text = (
        f"# Порівняння: один агент та мультиагентна система\n\n**Завдання:** {c.multi.task}\n\n"
        "| Критерій | Один агент | Мультиагентна система |\n|---|---|---|\n"
        f"| Кількість викликів LLM (кроків) | {c.single.calls} | {c.multi.calls} |\n"
        f"| Час виконання | {c.single.seconds:.1f} с | {c.multi.seconds:.1f} с |\n"
        f"| Оцінка незалежного перевіряльника (1–5) | {c.single_review.score} | {multi_review.score} |\n"
        f"| Кількість зауважень перевіряльника | {len(c.single_review.issues)} | {len(multi_review.issues)} |\n"
        f"| Виправлень за результатами перевірки | 0 (перевірки немає) | {c.multi.revisions} |\n"
        "| Складність реалізації | низька: один промпт | вища: чотири ролі та оркестратор |\n"
        "| Можливість перевірки результату | лише вручну | вбудована (агент-перевіряльник) |\n\n"
        f"**Зауваження до одного агента:** {'; '.join(c.single_review.issues) or '—'}\n\n"
        f"**Зауваження до мультиагентної системи:** {'; '.join(multi_review.issues) or '—'}\n\n"
        "> Оцінки виставляє та сама модель, тому вони можуть бути упередженими, а один запуск є лише ілюстрацією. "
        "Виклик перевіряльника для одного агента у його кількість викликів не входить.\n\n"
        f"## Відповідь одного агента\n\n{c.single.output}\n\n## Відповідь мультиагентної системи\n\n{c.multi.final}\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nПорівняння збережено у {path}")


def main():
    print("=== Мультиагентна система: підготовка навчального матеріалу ===")
    print("Введіть завдання або команду: 'demo' — 3 тестові завдання, 'compare' — один агент vs мультиагентна система, 'exit' — вихід.\n")

    try:
        system = MultiAgentSystem()
    except ValueError as e:
        print(f"Помилка ініціалізації: {e}")
        return

    while True:
        try:
            user_input = input("Завдання: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nРоботу завершено.")
            break
        if not user_input:
            continue
        command = user_input.lower()
        if command == "exit":
            print("Роботу завершено.")
            break

        try:
            if command == "demo":
                results = []
                for n, task in enumerate(DEMO_TASKS, 1):
                    print(f"\n{'=' * 60}\nЗАДАЧА {n}\n{'=' * 60}\n{task}")
                    results.append(system.run(task))
                    print(f"\nФінальна відповідь:\n{results[-1].final}")
                save_demo_report(results)
            elif command == "compare":
                task = input("Завдання для порівняння (Enter — тест із TCP і UDP): ").strip() or DEMO_TASKS[1]
                save_comparison_report(system.compare(task))
            else:
                result = system.run(user_input)
                print(f"\nВідповідь:\n{result.final}")
                print(f"\n(викликів LLM: {result.calls}, час: {result.seconds:.1f} с, виправлень: {result.revisions})")
        except Exception as e:
            print(f"Помилка під час виконання запиту: {e}")
        print("-" * 50 + "\n")


if __name__ == "__main__":
    main()
