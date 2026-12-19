import re
import warnings
from pathlib import Path
from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

warnings.filterwarnings("ignore")


# =============================================================================
# Configuration
# =============================================================================

BASE_DIR = Path(__file__).parent
BOOKS_DIR = BASE_DIR / "books"
INDEX_DIR = BASE_DIR / "faiss_index"
BOOK_FILES = ["book1.pdf", "book2.pdf", "book3.pdf"]

# A chunk scoring above UPPER_TH is enough to trust the books on their own.
# If every chunk scores below LOWER_TH, the books are treated as not relevant.
UPPER_TH = 0.7
LOWER_TH = 0.3

# Load OPENAI_API_KEY and TAVILY_API_KEY from the .env file
load_dotenv(BASE_DIR / ".env")

# temperature=0 keeps the model's output as consistent as possible
llm_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embedding = OpenAIEmbeddings(model="text-embedding-3-large")
tavily = TavilySearch(max_results=5)


# =============================================================================
# Vector database
# =============================================================================

def build_vector_database() -> FAISS:
    """Load the saved FAISS index, or build it from the books on the first run."""
    if INDEX_DIR.exists():
        # Only load index files that you created yourself
        return FAISS.load_local(
            str(INDEX_DIR), embedding, allow_dangerous_deserialization=True
        )

    docs: List[Document] = []
    for file_name in BOOK_FILES:
        docs.extend(PyMuPDFLoader(str(BOOKS_DIR / file_name)).load())

    # Drop characters that cannot be encoded as UTF-8
    for doc in docs:
        doc.page_content = doc.page_content.encode("utf-8", "ignore").decode("utf-8")

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    database = FAISS.from_documents(chunks, embedding)
    database.save_local(str(INDEX_DIR))
    return database


retriever = build_vector_database().as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5},
)


# =============================================================================
# Graph state
# =============================================================================

class State(TypedDict):
    question: str               # User's question
    docs: List[Document]        # Chunks retrieved from the books

    # Retrieval evaluator
    verdict: str                # CORRECT, INCORRECT or AMBIGUOUS
    good_docs: List[Document]   # Chunks scoring above LOWER_TH
    reason: str

    # Knowledge refinement
    strips: List[str]           # Context split into sentences
    keep_strips: List[str]      # Only the relevant sentences
    refined_context: str
    sources: List[str]           # Book pages that the 'kept' sentences came from

    # Web search
    web_query: str
    web_docs: List[Document]

    answer: str

# Retrieval
def retrieve_node(state: State) -> dict:
    """Retrieve the chunks most similar to the question."""
    return {"docs": retriever.invoke(state["question"])}

# =============================================================================
# Retrieval evaluator
# =============================================================================

class DocEvalScore(BaseModel):
    """Restricts the evaluator's output to a score and a reason."""

    score: float
    reason: str


doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llm_model.with_structured_output(DocEvalScore)


def eval_each_doc_node(state: State) -> dict:
    """Score every retrieved chunk in parallel and decide the verdict."""
    results = doc_eval_chain.batch(
        [
            {"question": state["question"], "chunk": doc.page_content}
            for doc in state["docs"]
        ],
        config={"max_concurrency": 5},
    )
    scores = [result.score for result in results]
    good_docs = [
        doc for doc, score in zip(state["docs"], scores) if score > LOWER_TH
    ]

    # CORRECT: at least one chunk is strongly relevant
    if any(score > UPPER_TH for score in scores):
        return {
            "good_docs": good_docs,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    # INCORRECT: every chunk is irrelevant
    if scores and all(score < LOWER_TH for score in scores):
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}.",
        }

    # AMBIGUOUS: everything in between
    return {
        "good_docs": good_docs,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}.",
    }


# =============================================================================
# Web search (used when the verdict is INCORRECT or AMBIGUOUS)
# =============================================================================

class WebQuery(BaseModel):
    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6-14 words)\n"
            "- If the question implies recency (e.g., recent/latest/last week/"
            "last month), add a constraint like (last 30 days)\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

rewrite_chain = rewrite_prompt | llm_model.with_structured_output(WebQuery)


def rewrite_query_node(state: State) -> dict:
    """Turn the question into a short web search query."""
    result = rewrite_chain.invoke({"question": state["question"]})
    return {"web_query": result.query}


def web_search_node(state: State) -> dict:
    """Search the web with Tavily and convert the results into Documents."""
    query = state.get("web_query") or state["question"]
    response = tavily.invoke({"query": query})

    web_docs: List[Document] = []
    for result in response.get("results", []):
        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "") or result.get("snippet", "")
        web_docs.append(
            Document(
                page_content=f"TITLE: {title}\nURL: {url}\nCONTENT: {content}",
                metadata={"url": url, "title": title},
            )
        )

    return {"web_docs": web_docs}


# =============================================================================
# Knowledge refinement
#   CORRECT   -> books only
#   INCORRECT -> web only
#   AMBIGUOUS -> books + web
# =============================================================================

def decompose_to_sentences(text: str) -> List[str]:
    """Split text into sentences, ignoring very short fragments."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


class KeepOrDrop(BaseModel):
    """Restricts the filter's output to True (keep) or False (drop)."""

    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm_model.with_structured_output(KeepOrDrop)


def refine_node(state: State) -> dict:
    """Keep only the sentences that help answer the question."""
    if state["verdict"] == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state["verdict"] == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:
        docs_to_use = state["good_docs"] + state["web_docs"]

    # Split each document separately, so every sentence remembers its document
    strips: List[str] = []
    strip_docs: List[Document] = []
    for doc in docs_to_use:
        for sentence in decompose_to_sentences(doc.page_content):
            strips.append(sentence)
            strip_docs.append(doc)

    # Filter the sentences in parallel
    results = filter_chain.batch(
        [{"question": state["question"], "sentence": s} for s in strips],
        config={"max_concurrency": 10},
    )
    kept = [s for s, result in zip(strips, results) if result.keep]

    # Note the book and page of every kept sentence (web results have no page)
    pages = set()
    for doc, result in zip(strip_docs, results):
        if result.keep and "page" in doc.metadata:
            book = Path(doc.metadata["source"]).name
            pages.add((book, doc.metadata["page"] + 1))  # stored pages start at 0

    # Recompose the kept sentences into the final context
    return {
        "strips": strips,
        "keep_strips": kept,
        "refined_context": "\n".join(kept),
        "sources": [f"{book}, page {page}" for book, page in sorted(pages)],
    }


# =============================================================================
# Answer generation
# =============================================================================

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

answer_chain = answer_prompt | llm_model


def generate_node(state: State) -> dict:
    """Write the final answer from the refined context."""
    response = answer_chain.invoke(
        {"question": state["question"], "context": state["refined_context"]}
    )
    return {"answer": response.content}


# =============================================================================
# Routing and graph
# =============================================================================

def route_after_eval(state: State) -> str:
    """Go straight to refinement if the books are enough, else search the web."""
    return "refine" if state["verdict"] == "CORRECT" else "rewrite_query"


graph = StateGraph(State)

graph.add_node("retrieve", retrieve_node)
graph.add_node("eval_each_doc", eval_each_doc_node)
graph.add_node("rewrite_query", rewrite_query_node)
graph.add_node("web_search", web_search_node)
graph.add_node("refine", refine_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "eval_each_doc")
graph.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {"refine": "refine", "rewrite_query": "rewrite_query"},
)
graph.add_edge("rewrite_query", "web_search")
graph.add_edge("web_search", "refine")
graph.add_edge("refine", "generate")
graph.add_edge("generate", END)

app = graph.compile()


# =============================================================================
# Run
# =============================================================================

def main() -> None:
    question = input("Ask your question: ").strip()
    if not question:
        print("Please enter a question.")
        return

    output = app.invoke({"question": question})

    print("\nAnswer:\n")
    print(output["answer"])

    if output["sources"]:
        print("\nBook pages used:")
        for source in output["sources"]:
            print(f"- {source}")
    if output["verdict"] == "CORRECT":
        return

    if output["verdict"] == "INCORRECT":
        print("\nNot found in the books. Searched the web instead.")
    else:
        print("\nOnly partly found in the books. Added web search results.")

    print("\nWebsites:")
    for number, doc in enumerate(output["web_docs"], start=1):
        print(f"{number}. {doc.metadata['title']}")
        print(f"   {doc.metadata['url']}")


if __name__ == "__main__":
    main()