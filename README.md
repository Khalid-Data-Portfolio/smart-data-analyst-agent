# Smart Data Analyst Agent for Small Businesses

An AI-style business analytics agent that turns small business CSV or Excel data into KPIs, charts, insights, and actionable recommendations.

## Problem

Small businesses often collect sales and customer data but do not have time to clean it, analyze it, and turn it into a clear business report. This app gives them a simple workflow: upload a file, review performance, and download an executive summary.

## Business Value

- Faster monthly sales reviews
- Clear revenue, customer, product, and region insights
- Practical recommendations for promotions, retention, and data quality
- A portfolio-ready example of analytics automation for freelance clients

## What Makes It An Agent

This project includes a visible agent workflow, not only charts:

- Goal intake: the user gives the agent a business objective
- Tool selection: the agent chooses KPI, insight, recommendation, and report tools
- Memory: the agent stores detected columns, risks, and reasoning decisions
- Execution trace: each step is shown in the UI for client trust
- Report generation: the final output is packaged for a business owner

The current version uses deterministic analytics tools so it works without paid API keys. An OpenAI or other LLM reasoning layer can be added later for natural-language Q&A over the uploaded dataset.

## Features

- CSV and Excel upload
- Built-in sample sales dataset
- Automatic column detection for dates, revenue, quantity, product, customer, category, and region
- Agent goal input
- Agent execution trace and memory panel
- Data quality summary
- KPI dashboard
- Interactive Plotly charts
- Calculation-based insights
- Business recommendations
- Downloadable Markdown report

## Tech Stack

- Python
- Streamlit
- Pandas
- Plotly
- OpenPyXL

## How To Run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Sample Dataset

The included dataset represents sales orders for a small business. It includes order dates, customers, products, categories, regions, quantities, prices, revenue, payment methods, and customer segments.

## Freelance Service Angle

This project can be presented as a service for:

- E-commerce sales analysis
- Small business reporting
- Customer segmentation
- Monthly business review reports
- Revenue forecasting readiness

## Future Improvements

- PDF export
- Forecasting module
- Customer churn indicators
- Natural-language chatbot over the uploaded dataset
- Multi-file analysis
