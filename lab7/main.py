#!/usr/bin/env python3
from core import StudentAssistantAgent


def main():
    print("=== AI-агент: Помічник студента ===")
    print("Команди:\n'exit' — вихід\n'memory' — переглянути пам'ять агента\n'clear' — очистити пам'ять.\n")

    try:
        agent = StudentAssistantAgent()
    except ValueError as e:
        print(f"Помилка ініціалізації: {e}")
        return

    while True:
        try:
            user_input = input("Студент: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nРоботу завершено.")
            break
        if not user_input:
            continue
        command = user_input.lower()
        if command == "exit":
            print("Роботу завершено.")
            break
        if command == "memory":
            print(f"\n--- Внутрішня пам'ять (self.memory) ---\n{agent.show_memory()}\n" + "-" * 40 + "\n")
            continue
        if command == "clear":
            agent.clear_memory()
            print("Пам'ять очищено.\n")
            continue

        print("\nАгент думає...")
        try:
            reply = agent.ask(user_input)
        except Exception as e:
            print(f"Помилка під час виконання запиту: {e}\n")
            continue
        print(f"\nАгент:\n{reply}")
        if agent.last_tool_calls:
            print(f"\nВиклики інструментів:\n{agent.show_tool_calls()}")
        print("-" * 50 + "\n")


if __name__ == "__main__":
    main()
