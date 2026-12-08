import ast
import datetime
import math
import operator
import re
from pathlib import Path

NOTES_DIR = Path(__file__).resolve().parent / "notes"
NOTE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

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
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil, "fabs": math.fabs,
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


def calculator(expression: str) -> str:
    """Виконує точні математичні обчислення.

    Підтримує + - * / // % ** (а також ^ як піднесення до степеня), дужки,
    функції sqrt, sin, cos, tan, log, log10, exp, floor, ceil, fabs, abs, round, min, max
    та константи pi, e. Приклад виразу: (12 + 18 + 25 + 30) / 4.
    """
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


def date_helper(target_date: str = "") -> str:
    """Повертає сьогоднішню дату або рахує, скільки днів залишилося до дати (чи минуло з неї).

    target_date — дата у форматі YYYY-MM-DD; якщо не вказана, повертається лише сьогоднішня дата.
    """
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


def list_notes() -> str:
    names = sorted(p.stem for p in NOTES_DIR.glob("*.md"))
    return "\n".join(names) if names else "(нотаток немає)"


def read_note(name: str) -> str:
    if not NOTE_NAME_RE.match(name):
        return "Некоректне ім'я нотатки (дозволені латинські літери, цифри, _ і -)."
    path = NOTES_DIR / f"{name}.md"
    if not path.is_file():
        return f"Нотатку '{name}' не знайдено. Доступні:\n{list_notes()}"
    return path.read_text(encoding="utf-8")


def search_notes(query: str) -> str:
    """Шукає слово або фразу в навчальних нотатках (папка notes) і повертає знайдені рядки з назвою нотатки."""
    needle = query.strip().lower()
    if not needle:
        return "Порожній пошуковий запит."
    hits = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if needle in line.lower():
                hits.append(f"[{path.stem}] {line.strip()}")
    return "\n".join(hits[:10]) if hits else "Нічого не знайдено."
