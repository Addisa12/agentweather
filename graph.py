"""The LangGraph graph: all agents are nodes that share one state."""
from datetime import datetime, timezone
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from feature_store import database
from forecast_agent import forecast_node


class State(TypedDict, total=False):
    made_from: str  # newest observed hour used for the forecast
    forecast: list  # next 24 hours, one dict per hour
    models: dict  # which model produced each metric


def save_state(state):
    """Keep the shared state in the Forecast Ledger between runs."""
    document = {**state, "saved_at": datetime.now(timezone.utc)}
    database()["forecast_ledger"].replace_one(
        {"_id": "latest_state"}, document, upsert=True
    )
    return {}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("save_state", save_state)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "save_state")
    graph.add_edge("save_state", END)
    return graph.compile()


def main():
    state = build_graph().invoke({})
    table = pd.DataFrame(state["forecast"])
    times = pd.to_datetime(table.pop("time"), utc=True)
    table.index = times.dt.tz_convert("Asia/Karachi").dt.strftime("%d %b %H:%M")
    table.index.name = "Lahore time"
    table.columns = ["aqi", "temp", "rain_mm", "rain_prob", "humidity",
                     "uv", "wind", "wind_dir"]
    print(table.round(1).to_string())
    print("\nModels used:", state["models"])


if __name__ == "__main__":
    main()
