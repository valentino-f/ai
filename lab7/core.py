import ast
import datetime
import functools
import inspect
import math
import operator
import os

import requests
from google import genai
from google.genai import types

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_MEMORY_MESSAGES = 20
WIKI_API_URL = "https://uk.wikipedia.org/w/api.php"

TOOL_LOG: list[dict] = []


def logged(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        try:
            arguments = dict(inspect.signature(func).bind(*args, **kwargs).arguments)
        except TypeError:
            arguments = {"args": args, **kwargs}
        TOOL_LOG.append({"tool": func.__name__, "args": arguments, "result": result})
        return result

    return wrapper


BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil, "fabs": math.fabs,
    "radians": math.radians, "degrees": math.degrees,
    "abs": abs, "round": round, "min": min, "max": max,
}
CONSTANTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
        return UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("надто великий степінь (максимум 1000)")
        return BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in FUNCTIONS and not node.keywords:
        return FUNCTIONS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError("непідтримуваний елемент виразу")


def _format_number(value) -> str:
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.10g}"
    return str(value)


@logged
def calculator(expression: str) -> str:
    try:
        prepared = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
        if not prepared or len(prepared) > 200:
            raise ValueError("вираз порожній або надто довгий")
        tree = ast.parse(prepared, mode="eval")
        return f"Результат обчислення: {_format_number(_eval_node(tree.body))}"
    except ZeroDivisionError:
        return f"Помилка обчислення '{expression}': ділення на нуль"
    except SyntaxError:
        return f"Помилка обчислення '{expression}': синтаксична помилка у виразі"
    except (ValueError, TypeError, OverflowError) as e:
        return f"Помилка обчислення '{expression}': {e}"


@logged
def search_wikipedia(query: str) -> str:
    try:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 1,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": 1,
            "redirects": 1,
        }
        headers = {"User-Agent": "StudentAssistantAgent/1.0"}
        response = requests.get(WIKI_API_URL, params=params, headers=headers, timeout=5)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        if not pages:
            return f"За запитом '{query}' у Вікіпедії нічого не знайдено."
        page = min(pages.values(), key=lambda p: p.get("index", 0))
        extract = (page.get("extract") or "").strip()
        if not extract:
            return f"Статтю '{page.get('title')}' знайдено, але вступ до неї порожній."
        return f"Довідка ({page.get('title')}): {extract[:500]}..."
    except Exception as e:
        return f"Помилка пошуку: {e}"


@logged
def date_helper(target_date: str = "") -> str:
    today = datetime.date.today()
    if not target_date:
        return f"Сьогоднішня дата: {today.strftime('%Y-%m-%d')}."
    try:
        target = datetime.datetime.strptime(target_date.strip(), "%Y-%m-%d").date()
    except ValueError:
        return "Невірний формат дати. Використовуй 'YYYY-MM-DD'."
    delta = (target - today).days
    if delta > 0:
        return f"Сьогодні {today}. До дати {target} залишилося {delta} дн."
    if delta == 0:
        return f"Сьогодні {today}. Ця подія відбувається сьогодні!"
    return f"Сьогодні {today}. Дата {target} вже минула ({abs(delta)} дн. тому)."


SYSTEM_INSTRUCTION = (
    "Ти — інтелектуальний AI-агент 'Помічник студента'.\n"
    "Доступні інструменти:\n"
    "1. `calculator` — для точних математичних обчислень;\n"
    "2. `search_wikipedia` — для пошуку визначень та довідок у Вікіпедії;\n"
    "3. `date_helper` — для перевірки поточної дати та підрахунку днів до дедлайну.\n\n"
    "ПРАВИЛА:\n"
    "- Твоя ФІНАЛЬНА відповідь завжди починається з блоку:\n"
    " План дій:\n1. ...\n2. ...\n"
    "  Навіть якщо інструменти вже були викликані, виклади в цьому блоці виконані кроки.\n"
    "- Для розрахунків, пошуку визначень чи дат завжди використовуй відповідний інструмент, "
    "не рахуй у голові.\n"
    "- Якщо інструмент повернув помилку, поясни її користувачу і не вигадуй результат.\n"
    "- Обов'язково враховуй попередні повідомлення з історії діалогу."
)


class StudentAssistantAgent:
    def __init__(self, api_key: str | None = None):
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "Не знайдено ключ API. Задайте змінну середовища GEMINI_API_KEY, "
                "наприклад: export GEMINI_API_KEY=\"ваш_ключ\""
            )
        self.client = genai.Client(api_key=key)
        self.last_tool_calls: list[dict] = []
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[calculator, search_wikipedia, date_helper],
            temperature=0.2,
        )
        self.chat = self._create_chat()

    def _create_chat(self, history: list[types.Content] | None = None):
        return self.client.chats.create(
            model=MODEL_NAME,
            config=self.config,
            history=history or [],
        )

    def _trim_history_if_needed(self) -> None:
        history = self.chat.get_history()
        if len(history) <= MAX_MEMORY_MESSAGES:
            return

        trimmed = history[-MAX_MEMORY_MESSAGES:]
        while trimmed and (
            trimmed[0].role != "user"
            or any(part.function_response is not None for part in (trimmed[0].parts or []))
        ):
            trimmed.pop(0)

        self.chat = self._create_chat(history=trimmed)

    def ask(self, user_message: str) -> str:
        TOOL_LOG.clear()
        response = self.chat.send_message(user_message)
        reply_text = response.text or "Не вдалося отримати текстову відповідь від моделі."
        self.last_tool_calls = list(TOOL_LOG)
        self._trim_history_if_needed()
        return reply_text

    def show_memory(self) -> str:
        history = self.chat.get_history()
        if not history:
            return "Пам'ять порожня."
        lines = []
        for i, content in enumerate(history, 1):
            role_label = "Студент" if content.role == "user" else "Агент"
            text_parts = [p.text for p in (content.parts or []) if p.text]
            preview = " ".join(text_parts) if text_parts else "[виклик/відповідь інструмента]"
            lines.append(f"{i}. [{role_label}]: {preview[:80]}...")
        return "\n".join(lines)

    def clear_memory(self) -> None:
        self.chat = self._create_chat()

    def show_tool_calls(self) -> str:
        lines = []
        for call in self.last_tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
            lines.append(f"- {call['tool']}({args}) -> {str(call['result'])[:120]}")
        return "\n".join(lines)
