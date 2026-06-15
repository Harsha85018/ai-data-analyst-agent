from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, List
import pandas as pd
from tools import run_python, run_sql
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

class AgentState(TypedDict):
    question: str
    df_info: str
    code: str
    tool: str
    result: dict
    answer: str
    df: Optional[object]
    chat_history: List[dict]
    retry_count: int

def planner(state: AgentState) -> AgentState:
    """Decide whether to use Python or SQL and generate code."""
    
    # Build chat history context
    history_text = ""
    if state.get("chat_history"):
        history_text = "\n\nPrevious conversation:\n"
        for turn in state["chat_history"][-4:]:  # last 4 turns
            history_text += f"User: {turn['question']}\nAgent: {turn['answer']}\n"

    system = """You are an expert data analyst agent. Given a dataframe's info and a user question, 
generate precise code to answer it.

Rules:
- Use Python (pandas/plotly) for visualizations, transformations, and statistics
- Use SQL for filtering, grouping, aggregations on structured data
- For charts: always store the figure in variable called `fig`. Use appropriate chart types:
  * Bar chart for comparisons
  * Line chart for trends over time
  * Scatter for correlations
  * Histogram for distributions
  * Heatmap for correlations between multiple columns
- For tabular results: store in variable called `result` as a DataFrame
- For printed output: use print()
- Always add proper titles, axis labels to charts
- Handle missing values gracefully

Respond in this EXACT format:
TOOL: python
CODE:
<your code here>

For Python: dataframe is `df`, use `pd` for pandas, `px` for plotly express, `go` for plotly graph objects.
For SQL: table is called `data`.
Return ONLY the TOOL and CODE, nothing else."""

    user_msg = f"""Dataframe info:
{state['df_info']}
{history_text}
Current question: {state['question']}"""

    # If retrying, add error context
    if state.get("retry_count", 0) > 0:
        user_msg += f"\n\nPrevious code failed with error:\n{state['result'].get('output', '')}\nPlease fix the code."

    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_msg)])
    text = response.content

    # Parse tool and code
    tool = "python"
    code = ""
    if "TOOL:" in text and "CODE:" in text:
        tool_line = text.split("CODE:")[0]
        tool = "sql" if "sql" in tool_line.lower() else "python"
        code = text.split("CODE:")[-1].strip()
        # Strip markdown code fences
        code = code.replace("```python", "").replace("```sql", "").replace("```", "").strip()

    return {**state, "tool": tool, "code": code}


def executor(state: AgentState) -> AgentState:
    """Run the generated code."""
    df = state["df"]
    if state["tool"] == "sql":
        result = run_sql(state["code"], df)
    else:
        result = run_python(state["code"], df)
    return {**state, "result": result}


def should_retry(state: AgentState) -> str:
    """Retry once if execution failed."""
    if not state["result"]["success"] and state.get("retry_count", 0) < 1:
        return "retry"
    return "respond"


def retry_planner(state: AgentState) -> AgentState:
    """Increment retry count and re-plan."""
    return {**state, "retry_count": state.get("retry_count", 0) + 1}


def responder(state: AgentState) -> AgentState:
    """Generate a natural language answer and update chat history."""
    result = state["result"]

    if not result["success"]:
        answer = f"I ran into an error even after retrying: {result['output'].split('Error')[-1].strip()}"
    elif result.get("fig"):
        answer = "Here's the chart based on your question."
    elif result.get("result_df") is not None and not result["result_df"].empty:
        answer = "Here are the results:"
    elif result.get("output"):
        answer = result["output"]
    else:
        answer = "Done! The analysis completed but produced no output."

    # Update chat history
    history = state.get("chat_history", [])
    history.append({"question": state["question"], "answer": answer})

    return {**state, "answer": answer, "chat_history": history}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("retry_planner", retry_planner)
    graph.add_node("responder", responder)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", should_retry, {
        "retry": "retry_planner",
        "respond": "responder"
    })
    graph.add_edge("retry_planner", "planner")
    graph.add_edge("responder", END)

    return graph.compile()

agent = build_graph()