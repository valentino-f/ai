import os
import re
import sys
import time
from pathlib import Path

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "lab5_rag"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
LLM_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 500
CHUNK_OVERLAP_SENTENCES = 1
TOP_K = 3
MIN_SIMILARITY = 0.55
EMBED_BATCH = 50

RESULTS_FILE = "results.md"

TEST_QUESTIONS = [
    "Що таке нейронна мережа?",
    "Чим навчання з учителем відрізняється від навчання без учителя?",
    "Чому одношаровий перцептрон не може реалізувати функцію XOR?",
    "Як мережа Хопфілда відновлює спотворений образ?",
    "Що таке self-attention у трансформерах?",
    "Для чого в RAG текст перетворюють на embeddings?",
]

OUT_OF_BASE_QUESTIONS = [
    "Хто виграв чемпіонат світу з футболу у 2018 році?",
    "Яка висота гори Говерла?",
]

COMPARE_QUESTIONS = [
    "Яка кількість образів, які мережа Хопфілда може надійно запам'ятати, відносно кількості нейронів?",
    "Скільки шарів має мережа Хеммінга і що робить кожен із них?",
]

PROMPT_TEMPLATE = """Використовуючи наведений контекст, дай відповідь
на запитання користувача.

Контекст:
{retrieved_context}

Запитання:
{question}

Якщо відповіді на запитання немає в контексті,
повідом про це."""


_client = None


def get_client():
    global _client
    if _client is None:
        from google import genai

        if not (os.getenv("GEMINI_API_KEY") or os.getenv("AQ.Ab8RN6IctafVlMyNDBGyBv8fYWM39xr8VuEUez6_jv6y31li1g")):
            sys.exit("Не знайдено ключ API. Встановіть змінну середовища GEMINI_API_KEY.")
        _client = genai.Client()
    return _client


def with_retry(func, attempts=4):
    for i in range(attempts):
        try:
            return func()
        except Exception as e:
            if i == attempts - 1:
                raise
            wait = 5 * (i + 1)
            print(f"  [!] Помилка API ({type(e).__name__}), повтор через {wait} с...")
            time.sleep(wait)


def read_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt":
        return path.read_text(encoding="utf-8")
    if ext == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if ext == ".docx":
        from docx import Document

        return "\n\n".join(p.text for p in Document(str(path)).paragraphs)
    raise ValueError(f"Непідтримуваний формат: {path.name}")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    parts = re.split(r"(?<=[.!?…])\s+|\n{2,}|\n", text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP_SENTENCES) -> list[str]:
    sentences = split_sentences(text)
    chunks, current = [], []
    length = 0
    for sent in sentences:
        if current and length + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap > 0 else []
            length = sum(len(s) + 1 for s in current)
        current.append(sent)
        length += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_and_chunk(docs_dir: Path = DOCS_DIR) -> list[dict]:
    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in {".txt", ".pdf", ".docx"})
    if not files:
        sys.exit(f"У папці {docs_dir}/ немає документів (TXT, PDF, DOCX).")

    all_chunks, counter = [], 0
    for path in files:
        pieces = chunk_text(read_document(path))
        for no, piece in enumerate(pieces, start=1):
            counter += 1
            all_chunks.append(
                {"id": f"chunk_{counter:02d}", "text": piece, "source": path.name, "chunk_no": no}
            )
    return all_chunks


def print_structure(chunks: list[dict]) -> None:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["source"], []).append(c)
    for doc, items in by_doc.items():
        print(doc)
        for i, c in enumerate(items):
            branch = "└──" if i == len(items) - 1 else "├──"
            print(f"  {branch} Chunk {c['chunk_no']}  ({c['id']}, {len(c['text'])} символів)")
    print("\nСпівставлення chunk -> джерело:")
    for c in chunks:
        print(f"  {c['id']} → {c['source']}")


def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    from google.genai import types

    client = get_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp = with_retry(
            lambda b=batch: client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=b,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=EMBEDDING_DIM
                ),
            )
        )
        vectors.extend(e.values for e in resp.embeddings)
    return vectors


def get_collection(reset: bool = False):
    import chromadb

    client = chromadb.PersistentClient(path=DB_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    # cosine -> distance = 1 - cosine_similarity
    return client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def build_index() -> None:
    chunks = load_and_chunk()
    print_structure(chunks)

    print(f"\nСтворення embeddings для {len(chunks)} фрагментів ({EMBEDDING_MODEL})...")
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    print(f"Розмірність вектора: {len(vectors[0])}")
    print(f"Приклад ({chunks[0]['id']}): [{', '.join(f'{v:.2f}' for v in vectors[0][:4])}, ...]")

    col = get_collection(reset=True)
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "chunk_no": c["chunk_no"]} for c in chunks],
    )
    print(f"\nУ векторне сховище додано {col.count()} записів (папка {DB_DIR}/).")


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        sys.exit("Векторне сховище порожнє. Спочатку виконайте пункт 1 (побудова індексу).")
    q_vec = embed_texts([question], "RETRIEVAL_QUERY")[0]
    res = col.query(
        query_embeddings=[q_vec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "text": doc,
                "source": meta["source"],
                "chunk_no": meta["chunk_no"],
                "similarity": 1.0 - dist,  # косинусна подібність
            }
        )
    return hits


def print_hits(hits: list[dict]) -> None:
    for i, h in enumerate(hits, 1):
        preview = h["text"].replace("\n", " ")
        preview = preview if len(preview) <= 160 else preview[:160] + "…"
        print(f"  {i}. [{h['source']} / chunk {h['chunk_no']}]  similarity = {h['similarity']:.3f}")
        print(f"     {preview}")


def ask_llm(prompt: str, temperature: float = 0.2) -> str:
    from google.genai import types

    client = get_client()
    resp = with_retry(
        lambda: client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
    )
    return (resp.text or "").strip()


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[Джерело: {h['source']}, chunk {h['chunk_no']}]\n{h['text']}" for h in hits)


def rag_answer(question: str, check_context: bool = False) -> dict:
    hits = retrieve(question)
    best = hits[0]["similarity"] if hits else 0.0

    if check_context and best < MIN_SIMILARITY:
        return {
            "question": question,
            "hits": hits,
            "answer": "У базі документів немає достатньо релевантної інформації для відповіді на це запитання.",
            "llm_called": False,
        }

    prompt = PROMPT_TEMPLATE.format(retrieved_context=build_context(hits), question=question)
    return {"question": question, "hits": hits, "answer": ask_llm(prompt), "llm_called": True}


def plain_answer(question: str) -> str:
    """Відповідь LLM без RAG (для додаткового завдання)."""
    return ask_llm(question)


def md_cell(text: str, limit: int = 0) -> str:
    text = text.replace("\n", " ").replace("|", "\\|").strip()
    if limit and len(text) > limit:
        text = text[:limit] + "…"
    return text


def task5_search_test() -> None:
    print("\n=== Завдання 5. Перевірка retrieval ===")
    for i, q in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i}] Запит: {q}")
        print_hits(retrieve(q))


def task7_rag_table() -> None:
    print("\n=== Завдання 7. Перевірка RAG-системи ===")
    rows = []
    for i, q in enumerate(TEST_QUESTIONS, 1):
        r = rag_answer(q)
        print(f"\n[{i}] {q}")
        print_hits(r["hits"])
        print(f"  Відповідь LLM: {r['answer']}")
        top = r["hits"][0]
        sources = ", ".join(f"{h['source']} (chunk {h['chunk_no']}, {h['similarity']:.2f})" for h in r["hits"])
        rows.append((i, q, top["text"], sources, r["answer"]))

    lines = [
        "## Завдання 7. Результати перевірки RAG-системи\n",
        "| № | Запит | Знайдений фрагмент | Джерело | Відповідь LLM |",
        "|---|-------|--------------------|---------|---------------|",
    ]
    for n, q, frag, src, ans in rows:
        lines.append(f"| {n} | {md_cell(q)} | {md_cell(frag, 250)} | {md_cell(src)} | {md_cell(ans)} |")
    append_results("\n".join(lines))


def task8_out_of_base() -> None:
    print("\n=== Завдання 8. Запитання, відповіді на яке немає в базі ===")
    lines = ["## Завдання 8. Запитання поза базою документів\n"]
    for q in OUT_OF_BASE_QUESTIONS:
        plain = rag_answer(q, check_context=False)
        guarded = rag_answer(q, check_context=True)
        best = plain["hits"][0]["similarity"]
        print(f"\nЗапитання: {q}")
        print(f"Найкраща similarity: {best:.3f} (поріг {MIN_SIMILARITY})")
        print_hits(plain["hits"])
        print(f"\n  Відповідь БЕЗ перевірки контексту: {plain['answer']}")
        print(f"  Відповідь З перевіркою контексту: {guarded['answer']}")
        lines += [
            f"**Запитання:** {q}\n",
            f"- Найкраща similarity: {best:.3f} (поріг {MIN_SIMILARITY})",
            f"- Знайдено: {md_cell(plain['hits'][0]['source'])}, chunk {plain['hits'][0]['chunk_no']}",
            f"- Відповідь без перевірки контексту: {md_cell(plain['answer'])}",
            f"- Відповідь із перевіркою контексту: {md_cell(guarded['answer'])}\n",
        ]
    append_results("\n".join(lines))


def task_extra_compare() -> None:
    print("\n=== Додаткове завдання. LLM без RAG vs LLM з RAG ===")
    lines = [
        "## Додаткове завдання. Порівняння LLM без RAG та з RAG\n",
        "| № | Запитання | LLM без RAG | LLM з RAG |",
        "|---|-----------|-------------|-----------|",
    ]
    for i, q in enumerate(COMPARE_QUESTIONS, 1):
        no_rag = plain_answer(q)
        with_rag = rag_answer(q)["answer"]
        print(f"\n[{i}] {q}\n--- Без RAG ---\n{no_rag}\n--- З RAG ---\n{with_rag}")
        lines.append(f"| {i} | {md_cell(q)} | {md_cell(no_rag)} | {md_cell(with_rag)} |")
    append_results("\n".join(lines))


def interactive() -> None:
    print("\nРежим діалогу. Порожній рядок — вихід.")
    while True:
        q = input("\nВаше запитання: ").strip()
        if not q:
            return
        r = rag_answer(q, check_context=True)
        print("\nЗнайдені фрагменти:")
        print_hits(r["hits"])
        print(f"\nВідповідь: {r['answer']}")


def append_results(block: str) -> None:
    with open(RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write(block + "\n\n")
    print(f"\n(результати дописано у {RESULTS_FILE})")


MENU = """
===== Лабораторна №5. RAG-система =====
1. Побудувати індекс (chunks -> embeddings -> Chroma)
2. Перевірка пошуку на 6 запитах (завдання 5)
3. RAG на 6 запитаннях + таблиця (завдання 7)
4. Запитання поза базою (завдання 8)
5. Порівняння: без RAG / з RAG (додаткове)
6. Діалог із власними запитаннями
7. Виконати все підряд (1-5)
0. Вихід
Ваш вибір: """


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    actions = {
        "1": build_index,
        "2": task5_search_test,
        "3": task7_rag_table,
        "4": task8_out_of_base,
        "5": task_extra_compare,
        "6": interactive,
    }
    while True:
        choice = input(MENU).strip()
        if choice == "0":
            return
        if choice == "7":
            for key in "12345":
                actions[key]()
            continue
        action = actions.get(choice)
        if action:
            action()
        else:
            print("Невідомий пункт меню.")


if __name__ == "__main__":
    main()
