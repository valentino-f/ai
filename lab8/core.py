import os
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from pydantic import BaseModel

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_SUBTASKS = 5
MAX_CONTEXT_CHARS = 2500


class Subtask(BaseModel):
    title: str
    instruction: str


class Plan(BaseModel):
    task_summary: str
    subtasks: list[Subtask]


class Review(BaseModel):
    approved: bool
    score: int
    issues: list[str]
    suggestions: str

    def short(self) -> str:
        verdict = "схвалено" if self.approved else "потрібні виправлення"
        text = f"{verdict}, оцінка {self.score}/5"
        if self.issues:
            text += "; зауваження: " + " | ".join(self.issues)
        return text


PLANNER_INSTRUCTION = (
    "Ти — Агент-планувальник мультиагентної системи з підготовки навчальних матеріалів.\n"
    "Тобі дають загальне завдання. Розбий його на 3–5 послідовних підзадач для Агента-виконавця.\n"
    "ПРАВИЛА:\n"
    "- Не виконуй завдання сам, лише склади план.\n"
    "- Кожна підзадача має короткий title та самодостатню instruction: що зробити й у якому форматі.\n"
    "- Підзадачі виконуються по черзі, кожна бачить результати попередніх.\n"
    "- Остання підзадача завжди збирає все в остаточний результат у форматі, який просив користувач.\n"
    "- task_summary — одне речення про те, що потрібно отримати. Пиши українською."
)

EXECUTOR_INSTRUCTION = (
    "Ти — Агент-виконавець мультиагентної системи. Тобі дають загальне завдання, ОДНУ підзадачу "
    "та результати попередніх підзадач. Виконай саме цю підзадачу.\n"
    "Використовуй результати попередніх підзадач, пиши українською, не вигадуй фактів, "
    "повертай лише результат без вступів."
)

REVISER_INSTRUCTION = (
    "Ти — Агент-виконавець. Тобі дають завдання, чернетку та зауваження Агента-перевіряльника. "
    "Виправ чернетку з урахуванням ВСІХ зауважень і поверни повний виправлений результат. "
    "Пиши українською, без вступів."
)

REVIEWER_INSTRUCTION = (
    "Ти — Агент-перевіряльник. Оціни результат за критеріями: відповідність завданню, "
    "фактична правильність, повнота, чіткість.\n"
    "Для тестових запитань додатково: у кожного питання рівно одна правильна відповідь і вона вказана вірно.\n"
    "Поверни: approved (true лише якщо оцінка не нижче 4 і немає суттєвих помилок), score (1–5), "
    "issues (конкретні проблеми, порожній список якщо їх немає), suggestions (як виправити). "
    "Будь суворим, але справедливим. Пиши українською."
)

FINALIZER_INSTRUCTION = (
    "Ти — фінальний модуль мультиагентної системи. Сформуй остаточну відповідь користувачу "
    "на основі його завдання та перевіреного результату: збережи зміст, зроби охайне форматування. "
    "Якщо лишилися невиправлені зауваження перевіряльника, коротко зазнач це наприкінці. Пиши українською."
)

SINGLE_INSTRUCTION = (
    "Ти — універсальний AI-агент. Виконай завдання повністю самостійно, за один крок: "
    "без окремого планування та без самоперевірки. Пиши українською."
)


class LLMAgent:
    def __init__(self, client, name: str, system_instruction: str, temperature: float = 0.3):
        self.client = client
        self.name = name
        self.system_instruction = system_instruction
        self.temperature = temperature
        self.calls = 0
        self.seconds = 0.0

    def ask(self, prompt: str, schema=None):
        config_args = {"system_instruction": self.system_instruction, "temperature": self.temperature}
        if schema is not None:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = schema
        start = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(**config_args),
            )
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - start
        if schema is not None:
            return response.parsed
        return response.text or ""


@dataclass
class RunResult:
    task: str
    plan: Plan
    results: list[dict]
    draft: str
    reviews: list[Review]
    revisions: int
    final: str
    calls: int
    seconds: float


@dataclass
class SingleResult:
    task: str
    output: str
    calls: int
    seconds: float


@dataclass
class Comparison:
    single: SingleResult
    multi: RunResult
    single_review: Review = field(default=None)


class MultiAgentSystem:
    def __init__(self, api_key: str | None = None, max_revisions: int = 1, verbose: bool = True):
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "Не знайдено ключ API. Задайте змінну середовища GEMINI_API_KEY, "
                "наприклад: export GEMINI_API_KEY=\"ваш_ключ\""
            )
        self.client = genai.Client(api_key=key)
        self.max_revisions = max_revisions
        self.verbose = verbose
        self.planner = LLMAgent(self.client, "Планувальник", PLANNER_INSTRUCTION, 0.0)
        self.executor = LLMAgent(self.client, "Виконавець", EXECUTOR_INSTRUCTION)
        self.reviser = LLMAgent(self.client, "Виконавець (виправлення)", REVISER_INSTRUCTION)
        self.reviewer = LLMAgent(self.client, "Перевіряльник", REVIEWER_INSTRUCTION, 0.0)
        self.finalizer = LLMAgent(self.client, "Фінальний модуль", FINALIZER_INSTRUCTION)
        self.single_agent = LLMAgent(self.client, "Єдиний агент", SINGLE_INSTRUCTION)
        self.team = [self.planner, self.executor, self.reviser, self.reviewer, self.finalizer]

    def _log(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _usage(self) -> tuple[int, float]:
        return sum(a.calls for a in self.team), sum(a.seconds for a in self.team)

    def make_plan(self, task: str) -> Plan:
        plan = self.planner.ask(f"Загальне завдання:\n{task}", schema=Plan)
        if plan is None or not plan.subtasks:
            self._log("[Планувальник] не вдалося розібрати план, використано план з одного кроку")
            plan = Plan(task_summary=task, subtasks=[Subtask(title="Виконати завдання повністю", instruction=task)])
        plan.subtasks = plan.subtasks[:MAX_SUBTASKS]
        self._log(f"\n[Планувальник] {plan.task_summary}")
        for i, sub in enumerate(plan.subtasks, 1):
            self._log(f"  {i}. {sub.title}")
        return plan

    def execute_plan(self, task: str, plan: Plan) -> list[dict]:
        results = []
        for i, sub in enumerate(plan.subtasks, 1):
            previous = "\n\n".join(
                f"[Результат підзадачі {n} «{r['title']}»]\n{r['output'][:MAX_CONTEXT_CHARS]}"
                for n, r in enumerate(results, 1)
            ) or "(немає)"
            prompt = (
                f"Загальне завдання: {task}\n\n"
                f"Підзадача {i} з {len(plan.subtasks)}: {sub.title}\n"
                f"Інструкція: {sub.instruction}\n\n"
                f"Результати попередніх підзадач:\n{previous}\n\n"
                f"Виконай підзадачу {i}."
            )
            self._log(f"[Виконавець] підзадача {i}: {sub.title}")
            results.append({"title": sub.title, "output": self.executor.ask(prompt)})
        return results

    def review_result(self, task: str, plan: Plan | None, draft: str) -> Review:
        plan_text = "\n".join(f"{i}. {s.title}" for i, s in enumerate(plan.subtasks, 1)) if plan else "(плану немає)"
        prompt = (
            f"Завдання користувача:\n{task}\n\n"
            f"План виконання:\n{plan_text}\n\n"
            f"Результат для перевірки:\n{draft}"
        )
        review = self.reviewer.ask(prompt, schema=Review)
        if review is None:
            review = Review(
                approved=True,
                score=0,
                issues=["Не вдалося розібрати відповідь перевіряльника, результат не перевірено"],
                suggestions="",
            )
        review.score = max(0, min(5, review.score))
        self._log(f"[Перевіряльник] {review.short()}")
        return review

    def revise(self, task: str, draft: str, review: Review) -> str:
        issues = "\n".join(f"- {i}" for i in review.issues) or "- (зауважень немає)"
        prompt = (
            f"Завдання: {task}\n\nЧернетка:\n{draft}\n\n"
            f"Зауваження перевіряльника:\n{issues}\n"
            f"Рекомендації: {review.suggestions or '—'}\n\n"
            "Поверни повний виправлений результат."
        )
        self._log("[Виконавець] виправлення за зауваженнями перевіряльника")
        return self.reviser.ask(prompt)

    def finalize(self, task: str, draft: str, review: Review) -> str:
        unresolved = "\n".join(f"- {i}" for i in review.issues) if (not review.approved and review.issues) else "(немає)"
        prompt = (
            f"Завдання користувача:\n{task}\n\n"
            f"Перевірений результат:\n{draft}\n\n"
            f"Невиправлені зауваження перевіряльника:\n{unresolved}"
        )
        self._log("[Фінальний модуль] формування відповіді")
        return self.finalizer.ask(prompt)

    def run(self, task: str) -> RunResult:
        calls0, seconds0 = self._usage()
        plan = self.make_plan(task)
        results = self.execute_plan(task, plan)
        draft = results[-1]["output"]
        reviews = [self.review_result(task, plan, draft)]
        revisions = 0
        while not reviews[-1].approved and revisions < self.max_revisions:
            revisions += 1
            draft = self.revise(task, draft, reviews[-1])
            reviews.append(self.review_result(task, plan, draft))
        final = self.finalize(task, draft, reviews[-1])
        calls, seconds = self._usage()
        return RunResult(task, plan, results, draft, reviews, revisions, final, calls - calls0, seconds - seconds0)

    def run_single(self, task: str) -> SingleResult:
        calls0, seconds0 = self.single_agent.calls, self.single_agent.seconds
        output = self.single_agent.ask(task)
        return SingleResult(task, output, self.single_agent.calls - calls0, self.single_agent.seconds - seconds0)

    def compare(self, task: str) -> Comparison:
        self._log("== Варіант 1: один агент ==")
        single = self.run_single(task)
        self._log("== Варіант 2: мультиагентна система ==")
        multi = self.run(task)
        self._log("== Незалежна перевірка відповіді одного агента ==")
        single_review = self.review_result(task, None, single.output)
        return Comparison(single, multi, single_review)
