import asyncio
import os
import sys
from pathlib import Path

from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).resolve().with_name("mcp_server.py"))],
)

SYSTEM_INSTRUCTION = (
    "Ти — AI-помічник студента, підключений до MCP-сервера з інструментами: "
    "calculator (обчислення), date_helper (дати), search_notes (пошук у нотатках).\n"
    "ПРАВИЛА:\n"
    "- Для обчислень, дат і пошуку в нотатках завжди використовуй інструмент.\n"
    "- Факти з нотаток та числа бери лише з результату інструмента.\n"
    "- Якщо інструмент повернув помилку, поясни її і не вигадуй результат."
)

DEMO_QUESTIONS = [
    "Скільки буде (12 + 18 + 25 + 30) / 4 ?",
    "Скільки днів до 2027-01-15?",
    "Що записано в моїх нотатках про рекурсію?",
    "Скільки буде 100 / (50 - 50)?",
]


def get_client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError(
            "Не знайдено ключ API. Задайте змінну середовища GEMINI_API_KEY, "
            "наприклад: export GEMINI_API_KEY=\"ваш_ключ\""
        )
    return genai.Client(api_key=key)


def text_of(blocks) -> str:
    return "\n".join(b.text for b in (blocks or []) if getattr(b, "text", None) is not None)


async def inspect_server(session: ClientSession) -> None:
    print("\n== tools/list ==")
    for tool in (await session.list_tools()).tools:
        print(f"- {tool.name}: {(tool.description or '').strip().splitlines()[0]}")
        print(f"    inputSchema: {tool.inputSchema}")

    print("\n== resources/list ==")
    for resource in (await session.list_resources()).resources:
        print(f"- {resource.uri}")

    print("\n== resources/templates/list ==")
    for template in (await session.list_resource_templates()).resourceTemplates:
        print(f"- {template.uriTemplate}")

    print("\n== tools/call ==")
    for name, args in [
        ("calculator", {"expression": "(12 + 18 + 25 + 30) / 4"}),
        ("calculator", {"expression": "100 / (50 - 50)"}),
        ("search_notes", {"query": "базовий випадок"}),
    ]:
        result = await session.call_tool(name, args)
        print(f"{name}({args}) -> {text_of(result.content)}")

    print("\n== resources/read ==")
    for uri in ("notes://index", "note://recursion"):
        result = await session.read_resource(AnyUrl(uri))
        print(f"{uri} ->\n{text_of(result.contents)[:300]}\n")


def format_tool_calls(response) -> str:
    lines = []
    for content in getattr(response, "automatic_function_calling_history", None) or []:
        for part in content.parts or []:
            call = getattr(part, "function_call", None)
            result = getattr(part, "function_response", None)
            if call is not None:
                lines.append(f"- модель викликає {call.name}({dict(call.args or {})})")
            if result is not None:
                lines.append(f"    результат: {str(result.response)[:200]}")
    return "\n".join(lines)


async def ask_model(client, session: ClientSession, question: str):
    return await client.aio.models.generate_content(
        model=MODEL_NAME,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[session],
            temperature=0.2,
        ),
    )


async def main():
    print("=== MCP-клієнт: Помічник студента ===")
    print("Команди: 'inspect' — що надає MCP-сервер (без моделі), 'demo' — 4 тестові запитання, 'exit' — вихід.\n")

    try:
        client = get_client()
    except ValueError as e:
        print(f"Помилка ініціалізації: {e}")
        return

    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("Підключено до MCP-сервера student-helper.\n")

            while True:
                try:
                    user_input = (await asyncio.to_thread(input, "Студент: ")).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nРоботу завершено.")
                    break
                if not user_input:
                    continue
                command = user_input.lower()
                if command == "exit":
                    print("Роботу завершено.")
                    break
                if command == "inspect":
                    await inspect_server(session)
                    continue

                questions = DEMO_QUESTIONS if command == "demo" else [user_input]
                for question in questions:
                    if command == "demo":
                        print(f"\nСтудент: {question}")
                    print("\nАгент думає...")
                    try:
                        response = await ask_model(client, session, question)
                    except Exception as e:
                        print(f"Помилка під час виконання запиту: {e}\n")
                        continue
                    calls = format_tool_calls(response)
                    if calls:
                        print(f"\n🔧 Виклики через MCP:\n{calls}")
                    print(f"\nАгент:\n{response.text}\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
