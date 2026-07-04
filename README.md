file
🚀 LangSmith Learning Journey
A hands-on repository exploring LangSmith — the observability and evaluation platform for LLM applications. This repo contains practical implementations of LangChain, LangGraph, and LangSmith integrations that I built while learning from the LangSmith Crash Course by CampusX (Nitish Singh).

📚 What's Inside
This repository demonstrates the evolution from simple LLM calls to complex, observable AI workflows:

File	Description	Key Concepts
1_simple_llm_call.py	Basic LLM call with LangChain	Prompt templates, chains, output parsing
2_sequential_chain.py	Multi-step LLM pipeline	Sequential chains, prompt chaining
3_rag_v1.py	Basic RAG application	PDF loading, chunking, embeddings, vector search
3_rag_v2.py	RAG with LangSmith tracing	@traceable decorator, run tracking, metadata
4_agent.py	ReAct agent with tools	DuckDuckGo search, weather API, agent executor
5_langgraph.py	Multi-evaluator workflow	Fan-out architecture, parallel evaluation, structured output
🎯 Learning Objectives
🔍 Observability — The Core Idea
End-to-end tracing of LLM application execution

Component-level debugging (retriever vs generator errors)

Identifying latency spikes and bottlenecks

📊 What LangSmith Tracks
✅ Inputs & outputs of every run

✅ Intermediate steps (prompts, contexts, parser outputs)

✅ Latency (app-level & component-level)

✅ Token usage & cost (input/output tokens)

✅ Errors across components

✅ Custom tags & metadata

✅ User feedback (thumbs up/down)

🛠️ Core Concepts Practiced
Projects, Traces, and Runs

Custom project names, tags, metadata, and run names

LangChain + LangSmith integration

LangGraph + LangSmith for agentic workflows

📈 Beyond Observability
Monitoring & Alerting — Tracking latency, cost, error rates

Evaluation — Benchmarking non-deterministic LLM outputs

Prompt experimentation & versioning

Dataset creation & annotation

User feedback integration

Team collaboration — Sharing trace links and dashboards

🏗️ Architecture Highlights
RAG Pipeline (v2 with Tracing)
python
@traceable(name="load_pdf")
def load_pdf(path): ...

@traceable(name="split_documents")
def split_documents(docs): ...

@traceable(name="build_vectorstore")
def build_vectorstore(splits): ...
LangGraph Multi-Evaluator
text
START → [Language Evaluator] ────┐
START → [Analysis Evaluator] ────┼→ FINAL EVALUATION → END
START → [Clarity Evaluator] ─────┘
Parallel evaluation of essays across 3 dimensions

Structured output with feedback and scores

Automatic aggregation of results

Agent with Tools
DuckDuckGo Search — Real-time web search

Weather API — Current weather data fetching

ReAct framework for tool selection and execution

🔧 Tech Stack
Frameworks: LangChain, LangGraph, LangSmith

LLM: Google Gemini (gemini-3.1-flash-lite)

Embeddings: Ollama (bge-m3:567m)

Vector DB: FAISS

Document Processing: PyPDF, RecursiveCharacterTextSplitter

Tools: DuckDuckGo Search, WeatherStack API

Observability: LangSmith tracing & monitoring

🚀 Getting Started
Prerequisites
bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
Environment Setup
Create a .env file:

env
GOOGLE_API_KEY=your_gemini_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=your_project_name
LANGCHAIN_TRACING_V2=true
Run Examples
bash
# Simple LLM call
python 1_simple_llm_call.py

# RAG with tracing
python 3_rag_v2.py

# Agent with tools
python 4_agent.py

# LangGraph evaluator
python 5_langgraph.py
📁 Project Structure
text
.
├── 1_simple_llm_call.py          # Basic chain
├── 2_sequential_chain.py         # Multi-step chain
├── 3_rag_v1.py                   # Basic RAG
├── 3_rag_v2.py                   # RAG with LangSmith tracing
├── 4_agent.py                    # ReAct agent
├── 5_langgraph.py                # LangGraph evaluation
├── requirements.txt              # Dependencies
├── new data.pdf                  # Sample PDF for RAG
└── README.md
💡 Key Takeaways
🔑 Why LangSmith Matters
LLM applications are complex, multi-step workflows. When something breaks (sudden latency spikes, bad outputs, hallucinations), you can't tell which component failed without proper observability.

🔑 LLMOps is Different
"Building an LLM app is one thing, but running it reliably in production is a whole different game!"

LangSmith bridges the gap between development and production by providing:

Debugging visibility — See exactly what each component does

Performance monitoring — Track latency, cost, errors

Quality assurance — Evaluate and benchmark outputs

Collaboration — Share insights with your team

🧪 Evaluation Example
The LangGraph evaluator (5_langgraph.py) demonstrates multi-dimensional evaluation:

text
=== Evaluation Results ===
Language feedback: [Detailed feedback on grammar, vocabulary, style] 
Score: 7/10

Analysis feedback: [Feedback on depth of arguments, examples] 
Score: 8/10

Clarity feedback: [Feedback on structure and coherence] 
Score: 7/10

Overall feedback: [Summarized comprehensive feedback]

Individual scores: [7, 8, 7]
Average score: 7.3
📚 Resources
LangSmith Documentation

LangChain Docs

LangGraph Docs

CampusX LangSmith Crash Course

🤝 Connect
If you found this helpful, feel free to:

⭐ Star the repository

🔗 Share with others learning LLMOps

💬 Reach out for discussions

📝 License
This project is for educational purposes. Feel free to use and modify the code for your learning journey.

Made with ❤️ while learning LangSmith
