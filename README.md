# Support Triage Agent

Hey there! Welcome to my submission for the HackerRank Orchestrate hackathon.

This project is a terminal-based AI triage agent designed to automatically process support tickets across three distinct product ecosystems: HackerRank, Anthropic (Claude), and Visa. It handles everything from routing the ticket to the correct product area, to generating a grounded response, or safely escalating the ticket to a human when things get risky.

Instead of relying on an expensive LLM to do all the heavy lifting, I built this around a **Hybrid Retrieval-Augmented Generation (RAG)** architecture using open-source models, and swapped out the default API for **Groq** to run Llama-3 at lightning speed.

---

## Setup & Installation

I built this to be easy to run on any machine. You'll need Python 3.11 or higher.

1. **Install the dependencies:**
   I've included a `requirements.txt` file with everything you need.
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The first time you run the app, it will download a ~90MB local embedding model from HuggingFace to process the corpus).*

2. **Set up the Environment:**
   You'll need a free Groq API key to run the LLM.
   Copy the `.env.example` file to `.env` and paste your key in:
   ```text
   GROQ_API_KEY=gsk_your_key_here
   ```

---

## Running the Agent

You can run the agent in two ways:

**1. Full Batch Mode**
This will read the provided CSV file, process every ticket, and generate an `output.csv` with the decisions.
```bash
python main.py
```

**2. Interactive Single Ticket Test**
If you want to test a specific edge case without running the whole batch, use the `--ticket` flag. (Format: "issue|||subject|||company")
```bash
python main.py --ticket "Claude is not loading|||App broken|||Claude"
```

---

## Architecture & Approach

Here is a breakdown of how the pipeline actually works under the hood:

### 1. The Hybrid RAG Pipeline (retriever.py)
When the application starts, it reads all the markdown documents in the `data/` folder. It chunks them up using a 400-token sliding window and creates two indexes:
*   A **FAISS Vector Index** for semantic search (using `sentence-transformers`).
*   A **BM25 Index** for exact keyword matching.

When a ticket comes in, we query both indexes and merge the results using Reciprocal Rank Fusion (RRF). This ensures we catch both conceptual matches and exact product names.

### 2. Heuristic Safety Engine (safety.py)
Before we ever spend an API call on the LLM, the ticket passes through a strict keyword-based safety layer. If the user is requesting account access, reporting fraud, attempting a prompt injection, or asking for legal help, the system immediately flags it and routes it to the "escalated" status. It's safer, faster, and cheaper than asking an LLM to figure it out.

### 3. LLM Response Generation (agent.py)
If the ticket is safe, we construct a prompt containing the user's issue and the top 5 retrieved documents. We send this to Groq (`llama-3.3-70b-versatile`). 

I specifically forced the LLM to return its answer as a structured JSON object so we never have to deal with messy string parsing. The LLM grades its own confidence; if its confidence falls below 60%, we automatically append a fallback message advising the user to contact a human agent.

### Handling API Limits
Groq is incredibly fast, but their free tier has strict Tokens-Per-Minute (TPM) limits. Because our RAG context windows are quite large, I engineered the agent to process tickets sequentially (`CONCURRENCY = 1`) and implemented an exponential backoff retry mechanism to gracefully handle `429 Too Many Requests` errors without crashing the pipeline.

---

Thanks for reviewing my code! If you check the `logs/` directory after a run, you can see the exact prompts, retrieved chunks, and JSON outputs for every ticket.
