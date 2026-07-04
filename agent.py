from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd


@dataclass
class AgentStep:
    name: str
    status: str
    detail: str


@dataclass
class AgentMemory:
    goal: str
    detected_columns: dict[str, str | None] = field(default_factory=dict)
    data_risks: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)


@dataclass
class AgentResult:
    memory: AgentMemory
    steps: list[AgentStep]
    kpis: dict[str, str]
    insights: list[str]
    recommendations: list[str]
    report: str


class SmallBusinessDataAnalystAgent:
    """A lightweight agentic workflow for portfolio-safe business analytics.

    The agent uses deterministic tools so the demo works without paid API keys.
    An LLM can later be added as another reasoning tool without changing the UI.
    """

    def __init__(
        self,
        prepare_data: Callable,
        calculate_kpis: Callable,
        build_insights: Callable,
        build_recommendations: Callable,
        create_report: Callable,
    ) -> None:
        self.prepare_data = prepare_data
        self.calculate_kpis = calculate_kpis
        self.build_insights = build_insights
        self.build_recommendations = build_recommendations
        self.create_report = create_report

    def run(self, raw_df: pd.DataFrame, goal: str) -> tuple[pd.DataFrame, AgentResult]:
        steps: list[AgentStep] = []
        memory = AgentMemory(goal=goal)
        original_rows = len(raw_df)

        steps.append(
            AgentStep(
                name="Understand business goal",
                status="complete",
                detail=f"Goal accepted: {goal}",
            )
        )

        df, columns = self.prepare_data(raw_df)
        memory.detected_columns = columns
        detected = ", ".join(f"{key}={value or 'missing'}" for key, value in columns.items())
        steps.append(
            AgentStep(
                name="Inspect and clean dataset",
                status="complete",
                detail=f"Removed {original_rows - len(df)} duplicate row(s). Detected columns: {detected}.",
            )
        )

        self._assess_risks(df, columns, memory)
        steps.append(
            AgentStep(
                name="Assess data quality risks",
                status="complete",
                detail="; ".join(memory.data_risks) if memory.data_risks else "No major data quality risks detected.",
            )
        )

        kpis = self.calculate_kpis(df, columns, original_rows)
        memory.decisions.append("Use KPI calculation tool because revenue/order performance can be measured directly.")
        steps.append(
            AgentStep(
                name="Run KPI tool",
                status="complete",
                detail=f"Calculated {len(kpis)} business KPI(s), including revenue, orders, and quality score.",
            )
        )

        insights = self.build_insights(df, columns)
        memory.decisions.append("Use insight mining tool to convert grouped metrics into plain business observations.")
        steps.append(
            AgentStep(
                name="Mine business insights",
                status="complete",
                detail=f"Generated {len(insights)} calculation-backed insight(s).",
            )
        )

        recommendations = self.build_recommendations(df, columns)
        memory.decisions.append("Use recommendation tool to turn findings into next actions for a small business owner.")
        steps.append(
            AgentStep(
                name="Recommend next actions",
                status="complete",
                detail=f"Generated {len(recommendations)} practical recommendation(s).",
            )
        )

        report = self.create_report(kpis, insights, recommendations, columns)
        steps.append(
            AgentStep(
                name="Generate client report",
                status="complete",
                detail="Prepared a downloadable Markdown report for the business owner.",
            )
        )

        result = AgentResult(
            memory=memory,
            steps=steps,
            kpis=kpis,
            insights=insights,
            recommendations=recommendations,
            report=report,
        )
        return df, result

    @staticmethod
    def _assess_risks(df: pd.DataFrame, columns: dict[str, str | None], memory: AgentMemory) -> None:
        missing_columns = [key for key, value in columns.items() if value is None and key in {"date", "revenue"}]
        if missing_columns:
            memory.data_risks.append(
                "Missing critical column(s): " + ", ".join(missing_columns)
            )

        missing_values = int(df.isna().sum().sum())
        if missing_values:
            memory.data_risks.append(f"Dataset contains {missing_values} missing value(s).")

        if columns.get("date") is None:
            memory.decisions.append("Skip time-series trend reasoning because no reliable date column was detected.")
        if columns.get("revenue") is None:
            memory.decisions.append("Limit financial reasoning because no reliable revenue column was detected.")
