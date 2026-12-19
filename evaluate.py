import csv
import time

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from main import BASE_DIR, answer_chain, app, llm_model, retriever

QUESTIONS_FILE = BASE_DIR / "questions.csv"
RESULTS_FILE = BASE_DIR / "results.csv"

class Grade(BaseModel):
    correct: bool


judge_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade answers. Return correct=true only if the answer agrees with "
            "the expected answer on the key points. Different wording and extra "
            "correct detail are fine. 'I don't know' is incorrect.",
        ),
        (
            "human",
            "Question: {question}\n\nExpected answer: {expected}\n\nAnswer: {answer}",
        ),
    ]
)

judge_chain = judge_prompt | llm_model.with_structured_output(Grade)

def plain_rag(question: str) -> str:
    """Retrieve chunks and answer directly, with no grading or web search."""
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    return answer_chain.invoke({"question": question, "context": context}).content


def is_correct(question: str, expected: str, answer: str) -> bool:
    grade = judge_chain.invoke(
        {"question": question, "expected": expected, "answer": answer}
    )
    return grade.correct


def evaluate_question(row: dict) -> dict:
    question = row["question"]
    expected = row["expected_answer"]
    expected_source = row["expected_source"].strip().lower()  # "book" or "web"

    start = time.perf_counter()
    plain_answer = plain_rag(question)
    plain_seconds = time.perf_counter() - start

    start = time.perf_counter()
    output = app.invoke({"question": question})
    crag_seconds = time.perf_counter() - start

    # AMBIGUOUS also searches the web, so it counts as "web"
    used_source = "book" if output["verdict"] == "CORRECT" else "web"

    return {
        "question": question,
        "expected_source": expected_source,
        "used_source": used_source,
        "verdict": output["verdict"],
        "source_choice_correct": used_source == expected_source,
        "plain_correct": is_correct(question, expected, plain_answer),
        "crag_correct": is_correct(question, expected, output["answer"]),
        "plain_seconds": round(plain_seconds, 2),
        "crag_seconds": round(crag_seconds, 2),
        "plain_answer": plain_answer,
        "crag_answer": output["answer"],
    }


def print_summary(title: str, rows: list) -> None:
    if not rows:
        return
    total = len(rows)

    def count(key: str) -> str:
        hits = sum(row[key] for row in rows)
        return f"{hits}/{total} ({hits / total:.0%})"

    def average(key: str) -> str:
        return f"{sum(row[key] for row in rows) / total:.2f} s"

    print(f"\n{title}")
    print(f"  Plain RAG correct : {count('plain_correct')}")
    print(f"  CRAG correct      : {count('crag_correct')}")
    print(f"  Right source      : {count('source_choice_correct')}")
    print(f"  Plain RAG time    : {average('plain_seconds')}")
    print(f"  CRAG time         : {average('crag_seconds')}")


def main() -> None:
    with open(QUESTIONS_FILE, newline="", encoding="utf-8-sig") as file:
        questions = list(csv.DictReader(file))

    results = []
    for number, row in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {row['question']}")
        results.append(evaluate_question(row))

        # Save after every question, so nothing is lost if a later one fails
        with open(RESULTS_FILE, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print_summary("All questions", results)
    for source in ("book", "web"):
        subset = [r for r in results if r["expected_source"] == source]
        print_summary(f"'{source}' questions", subset)

    print(f"\nDetails saved to {RESULTS_FILE.name}")


if __name__ == "__main__":
    main()
