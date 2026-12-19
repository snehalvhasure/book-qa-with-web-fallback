# Corrective RAG (CRAG) with LangGraph

A Corrective RAG pipeline built with LangGraph. It answers questions from your own PDF books. If the books don't contain a good answer, it falls back to web search and shows the websites it used.

## Objective (for your README):

To build a question-answering system that answers from a set of textbooks and checks whether the retrieved text is actually relevant. When the books don't contain the answer, it searches the web and shows its sources, so users get a useful answer instead of "I don't know" or a guess. The project also measures whether this approach beats plain RAG.

## How it works

1. **Retrieve**: finds the 5 most similar chunks from the books (FAISS + OpenAI embeddings).
2. **Evaluate**: an LLM scores each chunk from 0 to 1 and gives a verdict:
   - `CORRECT`: at least one chunk scores above 0.7, so the books are enough.
   - `INCORRECT`: every chunk scores below 0.3, so the books are not relevant.
   - `AMBIGUOUS`: anything in between.
3. **Web search**: for `INCORRECT` and `AMBIGUOUS`, the question is rewritten into a keyword query and searched with Tavily (up to 5 websites).
4. **Refine**: the context is split into sentences and an LLM keeps only the ones that help answer the question.
5. **Generate**: the answer is written only from the refined context. If the context is empty or insufficient, it says "I don't know."

```mermaid
flowchart TD
    A[Question] --> B[Retrieve from books]
    B --> C[Evaluate chunks]
    C -- CORRECT --> E[Refine sentences]
    C -- INCORRECT / AMBIGUOUS --> D[Rewrite query and web search]
    D --> E
    E --> F[Generate answer]
```

| Verdict | Context used |
|---|---|
| `CORRECT` | Books only |
| `INCORRECT` | Web only |
| `AMBIGUOUS` | Books and web |

## Why `.batch()` is used

Grading each chunk and filtering each sentence can take 30 or more LLM calls. These calls can be made one at a time, which gives the same answer but takes much longer. This project uses LangChain's `.batch()` to run them in parallel (`max_concurrency` limits how many run at once), so answers come back much faster.

## Features

**Answers from your own books**: Searches your PDF books and answers only from what it finds.

**Checks relevance**: Each retrieved chunk gets a 0 to 1 score, and the result is CORRECT, AMBIGUOUS or INCORRECT.

**Web search fallback**: When the books aren't enough, it rewrites the question into a search query and uses Tavily to find up to 5 websites.

**Source links**: Lists the websites used when the web was searched.

**Book page numbers**: Shows which book and page each answer came from.

**Sentence-level filtering**: Keeps only the sentences that help answer the question, which reduces irrelevant text.

**Faster responses**: Uses .batch() to run the grading and filtering calls in parallel.

**Saved index**: Builds the FAISS index once and reuses it, so the books aren't re-embedded on every run.

**Honest answers**: Says "I don't know" when the context is empty or insufficient, instead of guessing.

**Built-in evaluation**: evaluate.py compares plain RAG with CRAG on accuracy, source choice and response time.

**Safe setup**: API keys live in .env, with a .env.example template for others.

## Technologies used and purpose

| Technology | Purpose |
|---|---|
| **Python** | Main programming language for the whole project. |
| **LangGraph** | Builds the pipeline as a graph of steps (retrieve, evaluate, web search, refine, generate) and routes between them based on the verdict. |
| **LangChain** | Provides prompt templates, chains, structured output and `.batch()` for running model calls in parallel. |
| **OpenAI `gpt-4o-mini`** | The language model that grades chunks, filters sentences, rewrites web queries and writes the final answer. |
| **OpenAI `text-embedding-3-large`** | Converts book chunks and questions into vectors so similar text can be found. |
| **FAISS** | Vector database that stores the embeddings and finds the most similar chunks quickly. It is saved to disk and reused. |
| **Tavily** | Web search API used when the books are not enough, returning up to 5 websites. |
| **PyMuPDF** | Reads the PDF books and keeps the book name and page number for each page. |
| **Pydantic** | Forces the model to return structured output (a score and reason, a keep or drop decision, a search query). |
| **python-dotenv** | Loads the API keys from the `.env` file so they stay out of the code. |

## Project structure

```
C-RAG/
├── main.py            # CRAG pipeline
├── evaluate.py        # Plain RAG vs CRAG comparison
├── questions.csv      # Test questions for evaluation
├── requirements.txt
├── .env.example       # Template for API keys
├── .gitignore
└── books/             # Your PDFs
```

## Setup

1. Clone the repository and open the folder.
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file from the template and add your keys:
   ```
   OPENAI_API_KEY=your_openai_key
   TAVILY_API_KEY=your_tavily_key
   ```
4. Create a `books` folder and add your PDFs. The code expects `book1.pdf`, `book2.pdf` and `book3.pdf`. To use other names, edit `BOOK_FILES` in `main.py`.

## Usage

```
python main.py
```

Example output:

```
Ask your question: What is pruning?

Answer:
...

Book pages used:
- book1.pdf, page 42
```

If the answer isn't in the books, you'll see the web search results and a list of websites instead.

The first run builds the index in `faiss_index/`. If you change the books, delete that folder so it is rebuilt.

## Evaluation

`evaluate.py` runs every question in `questions.csv` through both plain RAG and CRAG. An LLM judge marks each answer, and the results are saved to `results.csv`.

```
python evaluate.py
```

Add your own questions in `questions.csv` with three columns: `question`, `expected_answer` and `expected_source` (`book` or `web`).

### Results

Tested on 14 questions: 7 answered by the books and 7 that need the web. An LLM judge marked each answer against an expected answer.

| Metric | Plain RAG | CRAG |
|---|---|---|
| Correct answers (all 14) | 6/14 (43%) | 13/14 (93%) |
| Correct on book questions (7) | 6/7 | 6/7 |
| Correct on web questions (7) | 0/7 | 7/7 |
| Right source chosen | n/a | 13/14 (93%) |
| Average time per question | 1.85 s | 6.35 s |

**What the results show**

- On web questions, plain RAG answered "I don't know" every time, while CRAG searched the web and got all 7 right. Plain RAG has no web access, so this comparison favours CRAG.
- On book questions, both were equal at 6/7, so CRAG did not improve on plain RAG here.
- CRAG picked the right source for 13 of 14 questions. For "What is a random forest?" it judged the book chunks not relevant and used the web instead. The answer was correct, but it did not come from the books.
- For "What is the difference between bagging and boosting", CRAG answered "I don't know" even though plain RAG answered correctly. The sentence filter probably removed too much of the useful text.
- CRAG was about 3.4 times slower on average (6.35 s against 1.85 s) because of the extra grading and filtering calls.

This is a small test set, so treat the numbers as indicative rather than conclusive.

## Limitations

- The LLM judge can make mistakes, so results should be spot-checked.
- The thresholds (0.7 and 0.3) were chosen by hand and may need tuning.
- Each sentence is filtered on its own, so sentences that depend on earlier ones (for example, "This reduces overfitting") may be dropped.
- CRAG makes more model calls than plain RAG, so it uses more API credits.
- Page numbers are PDF page positions, which may differ from the numbers printed in the book.

## Author
Snehal Vhasure | Master's Student in Information Technology

GitHub: https://github.com/snehalvhasure
