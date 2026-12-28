"""Olist Intelligence Workspace — Day 11 dashboard and AI chat prototype.

Run locally:
    python -m streamlit run streamlit_app.py --server.address 127.0.0.1
"""
import logging
import re

import altair as alt
import streamlit as st
from streamlit_mcp_bridge import (
    IDLE_SECONDS,
    MAX_QUESTION_LENGTH,
    MAX_HISTORY_TURNS,
    MCPWorkspaceSession,
    SessionUnavailable,
)


UI_VERSION = "1.0.0-rc1"
MAX_DISPLAY_TURNS = 20
BACKEND_VERSION = "0.9.4"
RISK_CLASSES = (
    "HIGH_RISK",
    "MODERATE_RISK",
    "LOW_RISK",
    "INSUFFICIENT_DATA",
)
RISK_LABELS = {
    "HIGH_RISK": "High risk",
    "MODERATE_RISK": "Moderate risk",
    "LOW_RISK": "Low risk",
    "INSUFFICIENT_DATA": "Insufficient data",
}
RISK_COLORS = ("#B94A48", "#D59A36", "#4C8B72", "#A3B1BD")
EXAMPLE_QUESTIONS = (
    (
        "Historical order count",
        "Using SQLite, how many distinct historical orders have the status canceled? Return the count.",
    ),
    (
        "Documented payment value",
        "According to the KPI dictionary, what is the exact verified unfiltered total recorded payment value in BRL? Explain whether it represents Olist's revenue or margin and cite the source.",
    ),
    (
        "Combined business analysis",
        "Using the SQLite database, how many distinct orders have the status shipped? Also explain the denominator of the high-risk share of eligible sellers according to the KPI dictionary, including the number of sellers in that denominator. Cite both sources.",
    ),
    (
        "Seller-risk comparison",
        "For high-risk and moderate-risk sellers, show the top one seller in each group by eligible order count (report the count and risk class, not seller IDs). Also explain the documented classification thresholds for both risk groups. Cite the supporting documentation and tool results.",
    ),
)
LOGGER = logging.getLogger(__name__)


def workspace_request(operation, **kwargs):
    """Keep the live connection in the current Streamlit browser session."""
    worker = st.session_state.get("mcp_worker")
    if worker is None or not worker.accepting:
        worker = MCPWorkspaceSession()
        st.session_state["mcp_worker"] = worker
    try:
        return worker.request(operation, **kwargs)
    except SessionUnavailable:
        # Only a job rejected before dispatch can be safely resubmitted.
        worker = MCPWorkspaceSession()
        st.session_state["mcp_worker"] = worker
        return worker.request(operation, **kwargs)


def connection_label(result):
    if "mcp_request_number" not in result:
        return "MCP connection: not recorded"
    mode = "reused" if result["mcp_connection_reused"] else "new"
    return f"MCP connection: {mode} · Request {result['mcp_request_number']}"


def display_markdown(answer):
    """Escape BRL currency delimiters in prose, not code spans.

    Do not change the stored answer, evidence, citation validation or
    copyable SQL. Streamlit interprets pairs of dollar signs as math.
    """
    parts = re.split(r"(```[\s\S]*?(?:```|\Z)|`[^`\n]*`)", answer)
    return "".join(
        part if index % 2 else part.replace("R$", r"R\$")
        for index, part in enumerate(parts)
    )


def share(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}%" if denominator else "N/A"


def load_dashboard_view():
    with st.spinner("Reading the local reference data through MCP…"):
        try:
            dashboard = workspace_request("dashboard")
        except Exception:
            LOGGER.exception("Dashboard summary retrieval failed.")
            st.session_state["dashboard_error"] = True
        else:
            st.session_state["dashboard"] = dashboard
            st.session_state["dashboard_error"] = False


def main():
    st.set_page_config(
        page_title="Olist Intelligence Workspace",
        page_icon="📊",
        layout="wide",
    )
    with st.sidebar:
        st.title("Olist Intelligence")
        st.caption(f"Workspace {UI_VERSION} · Agent {BACKEND_VERSION}")
        page = st.radio(
            "Workspace",
            ["Business overview", "AI assistant"],
        )
        st.divider()
        refresh = False
        if page == "Business overview":
            refresh = st.button("Refresh dashboard", use_container_width=True)
        else:
            if st.button("Clear conversation", use_container_width=True):
                st.session_state["chat_turns"] = []
        st.markdown("**Local MCP connection**")
        connection_status = st.empty()
        update_connection_status(connection_status)
        worker = st.session_state.get("mcp_worker")
        if st.button("Disconnect MCP", use_container_width=True):
            if worker is not None:
                worker.close()
            st.session_state.pop("mcp_worker", None)
            st.rerun()
        st.caption(f"Idle timeout: {IDLE_SECONDS // 60} minutes.")
        with st.expander("Data access and privacy"):
            st.caption("Read-only SQLite and BI2 seller exports.")
            st.caption("Chat is retained in this browser session; the agent receives bounded recent context.")
            st.caption("Clearing chat does not disconnect MCP. No public deployment.")

    # The initial dashboard or a chat request may establish a session
    # after the sidebar is drawn. Update the same placeholder on completion.
    try:
        if page == "AI assistant":
            render_chat()
        else:
            render_dashboard(refresh)
    finally:
        update_connection_status(connection_status)


def update_connection_status(placeholder):
    worker = st.session_state.get("mcp_worker")
    if worker is not None and worker.accepting:
        placeholder.caption("Session available for reuse · at last render")
    else:
        placeholder.caption("Connects on next data request · at last render")


def risk_chart(risks, total_sellers, eligible_only=False):
    """Horizontal chart with explicit category order and per-population shares."""
    keys = RISK_CLASSES[:3] if eligible_only else RISK_CLASSES
    labels = [RISK_LABELS[key] for key in keys]
    denominator = sum(risks[key] for key in keys) if eligible_only else total_sellers
    rows = [
        {
            "Risk class": RISK_LABELS[key],
            "Sellers": risks[key],
            "Share": risks[key] / denominator if denominator else None,
        }
        for key in keys
    ]
    upper = max(1, max(row["Sellers"] for row in rows) * 1.2)
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("Risk class:N", sort=labels, title=None),
        x=alt.X(
            "Sellers:Q", title="Seller count",
            scale=alt.Scale(domain=[0, upper]),
            axis=alt.Axis(format=",.0f"),
        ),
    )
    bars = base.mark_bar(size=31, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Risk class:N",
            scale=alt.Scale(domain=labels, range=list(RISK_COLORS[:len(keys)])),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Risk class:N", title="Risk class"),
            alt.Tooltip("Sellers:Q", title="Sellers", format=",.0f"),
            alt.Tooltip("Share:Q", title="Share of selected population", format=".2%"),
        ],
    )
    values = base.mark_text(align="left", dx=6, fontSize=13).encode(
        text=alt.Text("Sellers:Q", format=",.0f"),
    )
    return (bars + values).properties(height=240).configure_view(stroke=None), rows


def render_dashboard(refresh):
    st.title("Marketplace overview")
    st.caption("Historical order activity and seller delivery risk")

    # Retain successful results in this browser session; do not reconnect
    # every time Streamlit reruns the script.
    if "dashboard_error" not in st.session_state:
        load_dashboard_view()
    elif refresh:
        load_dashboard_view()

    if st.session_state.get("dashboard_error"):
        if "dashboard" not in st.session_state:
            st.error("Could not retrieve the dashboard. Check the terminal and retry.")
            st.stop()
        st.warning("Refresh failed. Showing the previous successful snapshot.")

    dashboard = st.session_state.get("dashboard")
    if not dashboard:
        st.info("No dashboard data has been loaded.")
        st.stop()

    risks = dashboard["risk_counts"]
    total_sellers = dashboard["total_sellers"]
    eligible = dashboard["assessable_sellers"]
    high = risks["HIGH_RISK"]

    st.subheader("Historical activity")
    columns = st.columns(4)
    columns[0].metric("Total orders", f"{dashboard['total_orders']:,}", border=True)
    columns[1].metric("Marked delivered", f"{dashboard['delivered_orders']:,}", border=True)
    columns[2].metric("Total sellers", f"{total_sellers:,}", border=True)
    columns[3].metric("High-risk sellers", f"{high:,}", border=True)

    st.subheader("Seller assessment")
    assessment = st.columns(3)
    assessment[0].metric("Assessable sellers", f"{eligible:,}", border=True)
    assessment[1].metric("High-risk share · eligible", share(high, eligible), border=True)
    assessment[2].metric("High-risk share · all sellers", share(high, total_sellers), border=True)

    chart_column, metric_column = st.columns([3, 2])
    with chart_column:
        st.subheader("Seller delivery risk")
        population = st.radio(
            "Chart population",
            ["All sellers", "Assessable sellers only"],
            horizontal=True,
        )
        eligible_only = population == "Assessable sellers only"
        chart, rows = risk_chart(risks, total_sellers, eligible_only)
        st.altair_chart(chart, use_container_width=True)
        with st.expander("Seller risk records"):
            st.dataframe(
                [
                    {
                        "Risk class": row["Risk class"],
                        "Sellers": row["Sellers"],
                        "Share of selected population": (
                            f"{row['Share']:.2%}" if row["Share"] is not None else "N/A"
                        ),
                    }
                    for row in rows
                ],
                hide_index=True,
                use_container_width=True,
            )

    with metric_column:
        with st.container(border=True):
            st.subheader("Population and scope")
            st.markdown("**Eligible seller denominator**")
            st.write(f"{eligible:,} sellers")
            st.markdown("**All-seller denominator**")
            st.write(f"{total_sellers:,} sellers")
            st.caption(
                "The chart population selector affects only the chart and its table. "
                "The KPI cards retain their named historical denominator."
            )
            st.caption(
                "Seller risk is a historical screening classification, "
                "not proof of fault."
            )

    with st.expander("Data sources and calculation scope"):
        st.markdown(
            "- **Orders:** `get_order_summary` — restricted SQLite query.\n"
            "- **Sellers:** `get_seller_summary` — BI2 seller performance export.\n"
            "- **Shares:** calculated from the returned seller counts.\n"
            "- A delivered-status count is not necessarily the population "
            "eligible for a delivery-date KPI."
        )
        st.write(
            f"Last successful dashboard retrieval: "
            f"{dashboard['elapsed_seconds']:.2f} seconds "
            "(includes both summaries and connection setup when needed)."
        )
        st.caption(connection_label(dashboard))
        st.caption("Values are read from the reference sources, not hardcoded.")




def sql_count_chart(data):
    """Plot only untruncated, simple category/count results."""
    if data.get("truncated"):
        return None
    rows = data.get("rows", [])
    if not isinstance(rows, list) or not 2 <= len(rows) <= 20:
        return None
    columns = data.get("columns", [])
    if (not isinstance(columns, list) or len(columns) != 2
            or not all(isinstance(name, str) for name in columns)
            or len(set(columns)) != 2):
        return None
    categories = {"customer_state", "order_status", "seller_state", "payment_type"}
    category = next((name for name in columns if name in categories), None)
    if category is None:
        return None
    measure = next(name for name in columns if name != category)
    if "count" not in measure.lower():
        return None
    if not all(
        isinstance(row, dict)
        and isinstance(row.get(category), str)
        and row[category].strip()
        and type(row.get(measure)) is int
        and row[measure] >= 0
        for row in rows
    ):
        return None
    if len({row[category] for row in rows}) != len(rows):
        return None
    values = [{"Category": row[category], "Count": row[measure]} for row in rows]
    return alt.Chart(alt.Data(values=values)).mark_bar(
        color="#34786B", size=22
    ).encode(
        y=alt.Y("Category:N", title=category.replace("_", " ").title(), sort=[row["Category"] for row in values]),
        x=alt.X("Count:Q", title=measure.replace("_", " "), axis=alt.Axis(format=",.0f")),
        tooltip=["Category:N", alt.Tooltip("Count:Q", format=",.0f")],
    ).properties(height=max(100, 34 * len(values))).configure_view(stroke=None)


def render_evidence(turn):
    """Show tool records from this answer only, including the actual SQL."""
    evidence = turn.get("evidence", {})
    failures = turn.get("failures", [])
    if not evidence and not failures:
        return

    with st.expander("Evidence and executed queries"):
        st.caption(
            "These are current-turn tool outputs. Retrieved documents "
            "and successfully executed SQL do not by themselves prove "
            "that the final interpretation is correct."
        )
        for label, item in evidence.items():
            name = item["tool"]
            data = item["result"]
            st.markdown(f"**[{label}] — {name}**")
            if name == "query_database":
                st.caption(data.get("source", "Read-only Olist reference SQLite"))
                if data.get("sql"):
                    st.code(data["sql"], language="sql")
                rows = data.get("rows", [])
                if rows:
                    st.dataframe(
                        rows, hide_index=True, use_container_width=True
                    )
                    chart = sql_count_chart(data)
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                else:
                    st.caption("No rows returned.")
                st.caption(
                    f"Returned rows: {data.get('returned_rows', len(rows))} · "
                    f"Execution: {data.get('execution_seconds', 'N/A')} seconds"
                )
                if data.get("truncated"):
                    st.warning("Query output was truncated by the row limit.")
                if data.get("interpretation_limit"):
                    st.caption(data["interpretation_limit"])
            elif name == "search_knowledge":
                st.caption(
                    f"Retrieval: {data.get('retrieval_method', 'not specified')}"
                )
                for passage in data.get("passages", []):
                    st.text(
                        f"{passage.get('source', '')} — "
                        f"{passage.get('location', '')}"
                    )
                    if passage.get("title"):
                        st.markdown(f"**{passage['title']}**")
                    if passage.get("text"):
                        st.text(passage["text"])
                if data.get("interpretation_limit"):
                    st.caption(data["interpretation_limit"])
            elif name == "get_top_sellers":
                # Do not expose seller IDs automatically in the UI evidence
                # table (the agent answer may include them when requested).
                rows = [
                    {
                        "risk_class": row.get("risk_class"),
                        "eligible_order_count": row.get("eligible_order_count"),
                    }
                    for row in data.get("records", [])
                ]
                if rows:
                    st.dataframe(
                        rows, hide_index=True, use_container_width=True
                    )
                st.caption("Seller IDs omitted from this evidence preview.")
            elif name in {"get_order_summary", "get_seller_summary"}:
                st.json(data)
            st.divider()

        if failures:
            st.warning("Some tool requests did not produce usable evidence.")
            for failure in failures:
                # A failure is not a factual source. The existing agent
                # interprets trusted schema capability reports itself.
                st.text(
                    f"{failure.get('tool', 'Tool')}: "
                    f"{failure.get('status', 'failed')}"
                )


def render_turn(turn):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("error"):
            st.error(
                "The agent could not complete this request. "
                "Check the terminal and local services, then try again."
            )
            return
        st.markdown(display_markdown(turn["answer"]), unsafe_allow_html=False)
        st.caption(
            f"Total: {turn['elapsed_seconds']:.2f} s · "
            f"Evidence: {turn['collection_seconds']:.2f} s · "
            f"Answer: {turn['answer_seconds']:.2f} s"
        )
        st.caption(connection_label(turn))
        render_evidence(turn)


def render_chat():
    st.title("AI assistant")
    st.caption("Ask questions about historical orders, seller risk and documented BI2 KPIs.")
    turns = st.session_state.setdefault("chat_turns", [])

    selected_example = None
    suggestions = st.empty()
    if not turns:
        with suggestions.container():
            st.markdown("**Try a question**")
            columns = st.columns(2)
            for index, (label, example) in enumerate(EXAMPLE_QUESTIONS):
                if columns[index % 2].button(
                    label, key=f"example_{index}", help=example,
                    use_container_width=True,
                ):
                    selected_example = example

    for turn in turns:
        render_turn(turn)

    typed_question = st.chat_input(
        "Ask a business intelligence question",
        max_chars=MAX_QUESTION_LENGTH,
    )
    question = typed_question if typed_question else selected_example
    if question is None or not question.strip():
        return

    question = question.strip()
    suggestions.empty()
    if len(question) > MAX_QUESTION_LENGTH:
        st.warning(f"Please limit questions to {MAX_QUESTION_LENGTH} characters.")
        return

    # Failed calls do not become model context. Keep at most the host's
    # existing history budget even when the visible transcript is larger.
    history = [
        {"question": turn["question"], "answer": turn["answer"]}
        for turn in turns if not turn.get("error")
    ][-MAX_HISTORY_TURNS:]

    with st.spinner("Collecting and validating evidence with the local AI agent…"):
        try:
            turn = workspace_request("question", question=question, history=history)
        except Exception:
            LOGGER.exception("AI assistant request failed.")
            turn = {"question": question, "error": True}

    turns.append(turn)
    del turns[:-MAX_DISPLAY_TURNS]
    render_turn(turn)


if __name__ == "__main__":
    main()
