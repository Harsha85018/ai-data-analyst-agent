# 📊 AI Data Analyst Agent

An agentic data analysis pipeline built with LangGraph where a reasoning agent autonomously generates and executes Python and SQL code in response to natural language queries over uploaded CSV files.

## 🚀 Features

- **Agentic reasoning** — LangGraph-powered agent decides whether to use Python or SQL based on the question
- **Auto EDA** — Automatically analyzes uploaded datasets on load (shape, nulls, stats, distribution chart)
- **Dynamic visualizations** — Generates bar, line, scatter, histogram, and heatmap charts using Plotly
- **Multi-turn chat** — Remembers conversation history for follow-up questions
- **Error recovery** — Automatically retries with a fix if generated code fails
- **Execution sandboxing** — Safe code execution environment with restricted builtins
- **Download results** — Export query results as CSV directly from the UI

## 🛠️ Tech Stack

Python, LangChain, LangGraph, OpenAI API, Pandas, Plotly, Streamlit, SQLite

## 📦 Setup

1. Clone the repo
```bash
   git clone https://github.com/Harsha85018/ai-data-analyst-agent.git
   cd ai-data-analyst-agent
```

2. Install dependencies
```bash
   pip install streamlit langgraph langchain langchain-openai pandas plotly python-dotenv
```

3. Add your API key — create a `.env` file:

4. Run the app
```bash
   streamlit run app.py
```

## 💬 Example Questions

- "Show me a line chart of trends over time"
- "Which category has the highest average value?"
- "Are there any missing values in the dataset?"
- "Give me summary statistics for all numeric columns"
- "Show a correlation heatmap"

## 🏗️ Architecture
User Question

│

▼

LangGraph Agent

│

├── Planner Node  →  Decides Python or SQL, generates code

│

├── Executor Node →  Runs code in sandboxed environment

│

├── Retry Node    →  Auto-fixes and retries on failure

│

└── Responder Node → Formats and returns answer + chart

