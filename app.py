import streamlit as st
import pandas as pd
import io
from agent import agent
from tools import auto_eda

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")

st.title("📊 AI Data Analyst Agent")
st.markdown("Upload a CSV file and ask questions about your data in plain English.")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "df" not in st.session_state:
    st.session_state.df = None
if "df_info" not in st.session_state:
    st.session_state.df_info = ""
if "eda_done" not in st.session_state:
    st.session_state.eda_done = False

# File upload
uploaded_file = st.file_uploader("Upload your CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # Reset on new file
    if st.session_state.df is None or st.session_state.get("last_file") != uploaded_file.name:
        st.session_state.df = df
        st.session_state.chat_history = []
        st.session_state.eda_done = False
        st.session_state.last_file = uploaded_file.name

        # Build df_info string
        buffer = io.StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()
        info_str += f"\n\nColumns: {list(df.columns)}"
        info_str += f"\n\nSample:\n{df.head(3).to_string()}"
        st.session_state.df_info = info_str

    df = st.session_state.df

    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.markdown(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    # Auto EDA on first upload
    if not st.session_state.eda_done:
        st.divider()
        st.subheader("Auto EDA")
        with st.spinner("Running automatic analysis..."):
            eda = auto_eda(df)

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", eda["summary"]["shape"][0])
        col2.metric("Columns", eda["summary"]["shape"][1])
        col3.metric("Numeric Columns", len(eda["numeric_cols"]))

        # Null values
        nulls = {k: v for k, v in eda["summary"]["nulls"].items() if v > 0}
        if nulls:
            st.warning(f"Missing values found in: {', '.join(nulls.keys())}")
        else:
            st.success("No missing values found.")

        # Auto chart
        if eda["fig"]:
            st.plotly_chart(eda["fig"], use_container_width=True)

        # Numeric stats
        if eda["summary"]["numeric_stats"]:
            st.markdown("**Summary Statistics:**")
            st.dataframe(pd.DataFrame(eda["summary"]["numeric_stats"]).round(2))

        st.session_state.eda_done = True

    st.divider()
    st.subheader("Chat with your Data")

    # Display chat history
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn.get("fig"):
                st.plotly_chart(turn["fig"], use_container_width=True)
            if turn.get("result_df") is not None:
                st.dataframe(turn["result_df"])
                # Download button
                csv = turn["result_df"].to_csv(index=False)
                st.download_button("Download results as CSV", csv, "results.csv", "text/csv")
            if turn.get("code"):
                with st.expander("See generated code"):
                    st.code(turn["code"], language=turn.get("tool", "python"))

    # Question input
    question = st.chat_input("Ask a question about your data...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Agent is thinking..."):
                state = {
                    "question": question,
                    "df_info": st.session_state.df_info,
                    "df": df,
                    "code": "",
                    "tool": "",
                    "result": {},
                    "answer": "",
                    "chat_history": st.session_state.chat_history,
                    "retry_count": 0
                }
                output = agent.invoke(state)

            st.write(output["answer"])

            if output["result"].get("fig"):
                st.plotly_chart(output["result"]["fig"], use_container_width=True)

            if output["result"].get("result_df") is not None:
                st.dataframe(output["result"]["result_df"])
                csv = output["result"]["result_df"].to_csv(index=False)
                st.download_button("Download results as CSV", csv, "results.csv", "text/csv")

            if output.get("code"):
                with st.expander("See generated code"):
                    st.code(output["code"], language=output.get("tool", "python"))

        # Save to chat history
        st.session_state.chat_history.append({
            "question": question,
            "answer": output["answer"],
            "fig": output["result"].get("fig"),
            "result_df": output["result"].get("result_df"),
            "code": output.get("code"),
            "tool": output.get("tool")
        })

else:
    st.info("👆 Upload a CSV file to get started.")