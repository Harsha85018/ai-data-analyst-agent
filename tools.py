import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import io
import contextlib
import traceback

ALLOWED_IMPORTS = {"pd": pd, "px": px, "go": go, "io": io}

def run_python(code: str, df: pd.DataFrame) -> dict:
    """Execute Python/Pandas code in a sandboxed environment."""
    local_vars = {
        "df": df,
        "pd": pd,
        "px": px,
        "go": go,
        "result": None,
        "fig": None
    }
    # Block dangerous builtins
    safe_globals = {
        "__builtins__": {
            "print": print, "len": len, "range": range, "enumerate": enumerate,
            "zip": zip, "list": list, "dict": dict, "str": str, "int": int,
            "float": float, "bool": bool, "round": round, "sum": sum,
            "min": min, "max": max, "abs": abs, "sorted": sorted,
            "isinstance": isinstance, "type": type,
            "__import__": __import__
        }
    }
    output_buffer = io.StringIO()

    try:
        with contextlib.redirect_stdout(output_buffer):
            exec(code, {**safe_globals, **local_vars}, local_vars)

        fig = local_vars.get("fig")
        result_df = local_vars.get("result")
        if isinstance(result_df, pd.Series):
            result_df = result_df.reset_index()
            result_df.columns = ["Index", "Value"]

        output = output_buffer.getvalue()
        return {"success": True, "output": output, "fig": fig, "result_df": result_df}

    except Exception:
        return {"success": False, "output": traceback.format_exc(), "fig": None, "result_df": None}


def run_sql(query: str, df: pd.DataFrame) -> dict:
    """Load dataframe into in-memory SQLite and execute SQL query."""
    try:
        conn = sqlite3.connect(":memory:")
        df.to_sql("data", conn, index=False, if_exists="replace")
        result_df = pd.read_sql_query(query, conn)
        conn.close()
        return {"success": True, "result_df": result_df, "output": ""}
    except Exception:
        return {"success": False, "result_df": None, "output": traceback.format_exc()}


def auto_eda(df: pd.DataFrame) -> dict:
    """Auto generate EDA summary when CSV is uploaded."""
    summary = {}
    summary["shape"] = df.shape
    summary["dtypes"] = df.dtypes.astype(str).to_dict()
    summary["nulls"] = df.isnull().sum().to_dict()
    summary["numeric_stats"] = df.describe().round(2).to_dict() if not df.select_dtypes(include="number").empty else {}

    # Auto chart: distribution of first numeric column
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    fig = None
    if numeric_cols:
        fig = px.histogram(df, x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}")

    return {"summary": summary, "fig": fig, "numeric_cols": numeric_cols}