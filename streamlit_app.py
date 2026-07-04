from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from agent import SmallBusinessDataAnalystAgent


APP_DIR = Path(__file__).parent
SAMPLE_DATA_PATH = APP_DIR / "data" / "sample_sales_data.csv"

DATE_HINTS = ["date", "day", "month", "invoice_date", "order_date", "created_at"]
REVENUE_HINTS = ["revenue", "sales", "total", "amount", "price", "value", "net"]
QUANTITY_HINTS = ["quantity", "qty", "units", "volume"]
PRODUCT_HINTS = ["product", "item", "sku"]
CATEGORY_HINTS = ["category", "type", "department"]
CUSTOMER_HINTS = ["customer", "client", "buyer", "account"]
REGION_HINTS = ["region", "city", "location", "country", "state", "area"]


st.set_page_config(
    page_title="Smart Data Analyst Agent",
    page_icon="📊",
    layout="wide",
)


def normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def find_column(df: pd.DataFrame, hints: list[str], prefer_numeric: bool | None = None) -> str | None:
    normalized = {column: normalize_name(column) for column in df.columns}
    candidates = [
        column
        for column, clean_name in normalized.items()
        if any(hint in clean_name for hint in hints)
    ]

    if prefer_numeric is True:
        candidates = [column for column in candidates if pd.api.types.is_numeric_dtype(df[column])]
    elif prefer_numeric is False:
        candidates = [column for column in candidates if not pd.api.types.is_numeric_dtype(df[column])]

    return candidates[0] if candidates else None


def detect_date_column(df: pd.DataFrame) -> str | None:
    hinted_column = find_column(df, DATE_HINTS)
    candidate_columns = [hinted_column] if hinted_column else []
    candidate_columns += [column for column in df.columns if column not in candidate_columns]

    for column in candidate_columns:
        parsed = pd.to_datetime(df[column], errors="coerce")
        if parsed.notna().mean() >= 0.75:
            return column
    return None


def load_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.read_csv(SAMPLE_DATA_PATH)

    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Please upload a CSV or Excel file.")


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None]]:
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    df = df.drop_duplicates()

    date_col = detect_date_column(df)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    revenue_col = find_column(df, REVENUE_HINTS, prefer_numeric=True)
    quantity_col = find_column(df, QUANTITY_HINTS, prefer_numeric=True)

    if revenue_col is None:
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        revenue_col = numeric_columns[0] if numeric_columns else None

    product_col = find_column(df, PRODUCT_HINTS, prefer_numeric=False)
    category_col = find_column(df, CATEGORY_HINTS, prefer_numeric=False)
    customer_col = find_column(df, CUSTOMER_HINTS, prefer_numeric=False)
    region_col = find_column(df, REGION_HINTS, prefer_numeric=False)

    columns = {
        "date": date_col,
        "revenue": revenue_col,
        "quantity": quantity_col,
        "product": product_col,
        "category": category_col,
        "customer": customer_col,
        "region": region_col,
    }
    return df, columns


def calculate_quality_score(df: pd.DataFrame, original_rows: int) -> int:
    if df.empty:
        return 0
    missing_rate = df.isna().sum().sum() / max(df.size, 1)
    duplicate_rate = 1 - (len(df) / max(original_rows, 1))
    score = 100 - (missing_rate * 60) - (duplicate_rate * 40)
    return int(max(0, min(100, round(score))))


def calculate_kpis(df: pd.DataFrame, columns: dict[str, str | None], original_rows: int) -> dict[str, str]:
    revenue_col = columns["revenue"]
    customer_col = columns["customer"]
    product_col = columns["product"] or columns["category"]
    region_col = columns["region"]

    total_revenue = float(df[revenue_col].sum()) if revenue_col else 0.0
    total_orders = len(df)
    average_order_value = total_revenue / total_orders if total_orders else 0.0
    customer_count = int(df[customer_col].nunique()) if customer_col else 0
    best_product = df.groupby(product_col)[revenue_col].sum().idxmax() if product_col and revenue_col else "N/A"
    top_region = df.groupby(region_col)[revenue_col].sum().idxmax() if region_col and revenue_col else "N/A"
    quality_score = calculate_quality_score(df, original_rows)

    return {
        "Total Revenue": f"${total_revenue:,.0f}",
        "Total Orders": f"{total_orders:,}",
        "Average Order Value": f"${average_order_value:,.0f}",
        "Customers": f"{customer_count:,}" if customer_count else "N/A",
        "Best Product/Category": str(best_product),
        "Top Region": str(top_region),
        "Data Quality Score": f"{quality_score}/100",
    }


def build_insights(df: pd.DataFrame, columns: dict[str, str | None]) -> list[str]:
    insights: list[str] = []
    revenue_col = columns["revenue"]
    date_col = columns["date"]
    category_col = columns["category"] or columns["product"]
    customer_col = columns["customer"]
    region_col = columns["region"]

    if revenue_col and date_col:
        monthly = df.dropna(subset=[date_col]).set_index(date_col)[revenue_col].resample("ME").sum()
        if len(monthly) >= 2:
            best_month = monthly.idxmax().strftime("%B %Y")
            latest = monthly.iloc[-1]
            previous = monthly.iloc[-2]
            growth = ((latest - previous) / previous * 100) if previous else 0
            insights.append(f"Revenue peaked in {best_month} with ${monthly.max():,.0f} in sales.")
            insights.append(f"The latest month changed by {growth:,.1f}% compared with the previous month.")

    if revenue_col and category_col:
        category_sales = df.groupby(category_col)[revenue_col].sum().sort_values(ascending=False)
        top_share = category_sales.iloc[0] / category_sales.sum() * 100 if category_sales.sum() else 0
        insights.append(
            f"{category_sales.index[0]} is the strongest {category_col}, contributing {top_share:,.1f}% of total revenue."
        )

    if revenue_col and customer_col:
        customer_sales = df.groupby(customer_col)[revenue_col].sum().sort_values(ascending=False)
        top_n = max(1, round(len(customer_sales) * 0.2))
        top_share = customer_sales.head(top_n).sum() / customer_sales.sum() * 100 if customer_sales.sum() else 0
        insights.append(f"The top {top_n} customer(s) generated {top_share:,.1f}% of total revenue.")

    if revenue_col and region_col:
        region_sales = df.groupby(region_col)[revenue_col].sum().sort_values(ascending=False)
        insights.append(f"{region_sales.index[0]} is the leading region with ${region_sales.iloc[0]:,.0f} in revenue.")

    missing = df.isna().sum().sort_values(ascending=False)
    if missing.iloc[0] > 0:
        insights.append(f"Data quality attention is needed: {missing.index[0]} has {int(missing.iloc[0])} missing values.")
    else:
        insights.append("No missing values were detected in the cleaned dataset.")

    return insights


def build_recommendations(df: pd.DataFrame, columns: dict[str, str | None]) -> list[str]:
    recommendations: list[str] = []
    revenue_col = columns["revenue"]
    category_col = columns["category"] or columns["product"]
    customer_col = columns["customer"]
    region_col = columns["region"]

    if revenue_col and category_col:
        top_category = df.groupby(category_col)[revenue_col].sum().idxmax()
        recommendations.append(f"Promote {top_category} more aggressively because it is already proving demand.")

    if revenue_col and customer_col:
        top_customer = df.groupby(customer_col)[revenue_col].sum().idxmax()
        recommendations.append(f"Create a retention offer or account follow-up for {top_customer}, your highest-value customer.")

    if revenue_col and region_col:
        top_region = df.groupby(region_col)[revenue_col].sum().idxmax()
        recommendations.append(f"Use {top_region} as the benchmark region and compare weaker regions against its sales mix.")

    if df.isna().sum().sum() > 0:
        recommendations.append("Fix missing values in the source data before using it for forecasting or automated decisions.")
    else:
        recommendations.append("The dataset is clean enough to support a forecasting or customer segmentation module next.")

    return recommendations


def create_report(kpis: dict[str, str], insights: list[str], recommendations: list[str], columns: dict[str, str | None]) -> str:
    lines = [
        "# Smart Data Analyst Agent Report",
        "",
        "## Executive Summary",
        "This report summarizes the uploaded small business dataset and highlights performance, risks, and next actions.",
        "",
        "## Detected Columns",
    ]
    lines += [f"- {key.title()}: {value or 'Not detected'}" for key, value in columns.items()]
    lines += ["", "## KPIs"]
    lines += [f"- {label}: {value}" for label, value in kpis.items()]
    lines += ["", "## Insights"]
    lines += [f"- {insight}" for insight in insights]
    lines += ["", "## Recommendations"]
    lines += [f"- {recommendation}" for recommendation in recommendations]
    lines += ["", "## Next Actions", "- Validate data definitions.", "- Review top customers and products.", "- Repeat this analysis monthly."]
    return "\n".join(lines)


def render_metric_cards(kpis: dict[str, str]) -> None:
    rows = [list(kpis.items())[:4], list(kpis.items())[4:]]
    for row in rows:
        cols = st.columns(len(row))
        for col, (label, value) in zip(cols, row):
            col.metric(label, value)


def main() -> None:
    st.title("Smart Data Analyst Agent")
    st.caption("An agentic workflow that inspects business data, chooses analysis tools, and produces client-ready recommendations.")

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
        use_sample = st.toggle("Use sample dataset", value=uploaded_file is None)
        business_goal = st.text_area(
            "Agent Goal",
            value="Analyze this small business dataset and identify revenue performance, customer/product opportunities, data quality risks, and recommended next actions.",
            height=120,
        )

    try:
        raw_df = load_file(None if use_sample else uploaded_file)
    except Exception as exc:
        st.error(str(exc))
        return

    agent = SmallBusinessDataAnalystAgent(
        prepare_data=prepare_data,
        calculate_kpis=calculate_kpis,
        build_insights=build_insights,
        build_recommendations=build_recommendations,
        create_report=create_report,
    )

    with st.status("AI agent is analyzing business data", expanded=False) as status:
        df, agent_result = agent.run(raw_df, business_goal)
        for step in agent_result.steps:
            st.write(f"{step.name}: {step.detail}")
        status.update(label="Agent analysis complete", state="complete")

    columns = agent_result.memory.detected_columns
    kpis = agent_result.kpis
    insights = agent_result.insights
    recommendations = agent_result.recommendations
    report = agent_result.report

    st.subheader("Agent Workspace")
    agent_tabs = st.tabs(["Execution Trace", "Memory", "Tool Decisions"])
    with agent_tabs[0]:
        for step in agent_result.steps:
            st.write(f"**{step.name}**")
            st.caption(step.detail)
    with agent_tabs[1]:
        st.write(f"**Goal:** {agent_result.memory.goal}")
        st.write("**Detected Columns**")
        st.json(agent_result.memory.detected_columns)
        st.write("**Data Risks**")
        if agent_result.memory.data_risks:
            for risk in agent_result.memory.data_risks:
                st.write(f"- {risk}")
        else:
            st.write("- No major risks detected.")
    with agent_tabs[2]:
        for decision in agent_result.memory.decisions:
            st.write(f"- {decision}")

    st.subheader("Business KPIs")
    render_metric_cards(kpis)

    st.subheader("Data Quality")
    quality_cols = st.columns(4)
    quality_cols[0].metric("Rows", f"{len(df):,}")
    quality_cols[1].metric("Columns", f"{len(df.columns):,}")
    quality_cols[2].metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    quality_cols[3].metric("Duplicates Removed", f"{original_rows - len(df):,}")

    st.subheader("Charts")
    chart_tabs = st.tabs(["Trend", "Category/Product", "Customers", "Region", "Missing Values"])
    revenue_col = columns["revenue"]

    with chart_tabs[0]:
        if revenue_col and columns["date"]:
            trend = df.dropna(subset=[columns["date"]]).set_index(columns["date"])[revenue_col].resample("ME").sum().reset_index()
            st.plotly_chart(px.line(trend, x=columns["date"], y=revenue_col, markers=True, title="Revenue Over Time"), use_container_width=True)
        else:
            st.info("A date and revenue column are needed for trend analysis.")

    with chart_tabs[1]:
        group_col = columns["category"] or columns["product"]
        if revenue_col and group_col:
            grouped = df.groupby(group_col, as_index=False)[revenue_col].sum().sort_values(revenue_col, ascending=False).head(10)
            st.plotly_chart(px.bar(grouped, x=group_col, y=revenue_col, title="Top Categories or Products"), use_container_width=True)
        else:
            st.info("A product/category and revenue column are needed for this chart.")

    with chart_tabs[2]:
        if revenue_col and columns["customer"]:
            customers = df.groupby(columns["customer"], as_index=False)[revenue_col].sum().sort_values(revenue_col, ascending=False).head(10)
            st.plotly_chart(px.bar(customers, x=columns["customer"], y=revenue_col, title="Top Customers"), use_container_width=True)
        else:
            st.info("A customer and revenue column are needed for this chart.")

    with chart_tabs[3]:
        if revenue_col and columns["region"]:
            regions = df.groupby(columns["region"], as_index=False)[revenue_col].sum().sort_values(revenue_col, ascending=False)
            st.plotly_chart(px.pie(regions, names=columns["region"], values=revenue_col, title="Revenue by Region"), use_container_width=True)
        else:
            st.info("A region and revenue column are needed for this chart.")

    with chart_tabs[4]:
        missing = df.isna().sum().reset_index()
        missing.columns = ["Column", "Missing Values"]
        st.plotly_chart(px.bar(missing, x="Column", y="Missing Values", title="Missing Values by Column"), use_container_width=True)

    insight_col, rec_col = st.columns(2)
    with insight_col:
        st.subheader("Insights")
        for insight in insights:
            st.write(f"- {insight}")

    with rec_col:
        st.subheader("Recommendations")
        for recommendation in recommendations:
            st.write(f"- {recommendation}")

    st.subheader("Preview Data")
    st.dataframe(df.head(30), use_container_width=True)

    st.download_button(
        "Download Markdown Report",
        data=report,
        file_name="smart_data_analyst_report.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
