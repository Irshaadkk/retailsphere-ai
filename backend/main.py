"""Central coordinator for RetailSphere edge analytics.

The coordinator stores the latest reports from edge agents in memory. Retail
records and all ML inference remain on the agents; no sample data is created
here. The dashboard reads only reports received from connected agents.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="RetailSphere Edge Analytics", version="2.0.0")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "*").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

EDGE_SHARED_TOKEN = os.getenv("EDGE_SHARED_TOKEN", "")
REPORTS: dict[str, dict[str, Any]] = {}
RECENT_LIVE_EVENTS: list[dict[str, Any]] = []
REPLAY_SUMMARY = {"batches_received": 0, "replayed_revenue": 0.0, "replayed_items": 0.0}
WS_CLIENTS: set[WebSocket] = set()
SIMULATION = {"status": "running", "traffic_multiplier": 1.0}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class EdgeReport(BaseModel):
    node_id: str = Field(min_length=1, max_length=100)
    partition_index: int = Field(ge=0)
    partition_count: int = Field(ge=1)
    status: str
    dataset: dict[str, Any] = Field(default_factory=dict)
    analytics: dict[str, Any] = Field(default_factory=dict)
    models: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[dict[str, Any]] = Field(default_factory=list)
    live_event: dict[str, Any] | None = None
    sent_at: str | None = None


async def broadcast(payload: dict[str, Any]) -> None:
    dead: list[WebSocket] = []
    for ws in list(WS_CLIENTS):
        try:
            await ws.send_text(json.dumps(payload, default=str))
        except Exception:
            dead.append(ws)
    for ws in dead:
        WS_CLIENTS.discard(ws)


def latest_reports() -> list[dict[str, Any]]:
    return list(REPORTS.values())


def report_analytics() -> dict[str, Any]:
    reports = [r for r in latest_reports() if r.get("status") == "ready"]
    trend: dict[str, float] = {}
    locations: dict[str, float] = {}
    categories: dict[str, float] = {}
    products: dict[str, float] = {}
    forecast_by_date: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []
    customer_segments: dict[str, int] = {}
    total_revenue = 0.0
    total_orders = 0
    total_customers = 0
    customer_value_sum = 0.0
    training_rows = 0
    test_rows = 0
    replay_event_count = 0
    for report in reports:
        a = report.get("analytics", {})
        total_revenue += float(a.get("total_revenue", 0) or 0)
        total_orders += int(a.get("order_count", 0) or 0)
        total_customers += int(a.get("customer_count", 0) or 0)
        customer_value_sum += float(a.get("customer_value_sum", 0) or 0)
        dataset = report.get("dataset", {})
        training_rows += int(dataset.get("training_item_rows", 0) or 0)
        test_rows += int(dataset.get("test_item_rows", 0) or 0)
        replay_event_count += int(dataset.get("test_replay_events", 0) or 0)
        for row in a.get("trend", []):
            trend[row["date"]] = trend.get(row["date"], 0) + float(row.get("revenue", 0))
        for row in a.get("by_location", []):
            name = row.get("name", "Unknown location")
            locations[name] = locations.get(name, 0) + float(row.get("revenue", 0))
        for row in a.get("by_category", []):
            name = row.get("name", "Unknown")
            categories[name] = categories.get(name, 0) + float(row.get("value", 0))
        for row in a.get("top_products", []):
            name = row.get("name", "Unknown")
            products[name] = products.get(name, 0) + float(row.get("qty", 0))
        node_forecast_dates: set[str] = set()
        for row in a.get("forecast", []):
            day = str(row.get("date", ""))
            if not day:
                continue
            point = forecast_by_date.setdefault(day, {"date": day, "predicted": 0.0,
                "lower": 0.0, "upper": 0.0, "nodes_reporting": 0})
            point["predicted"] += float(row.get("predicted", 0) or 0)
            point["lower"] += float(row.get("lower", 0) or 0)
            point["upper"] += float(row.get("upper", 0) or 0)
            node_forecast_dates.add(day)
        for day in node_forecast_dates:
            forecast_by_date[day]["nodes_reporting"] += 1
        anomalies.extend(report.get("anomalies", []))
        for row in a.get("customer_segments", []):
            # Cluster labels are local to each independently trained model;
            # preserve the node identity instead of adding unrelated labels.
            name = f"{report.get('node_id', 'node')} / {row.get('name', 'Segment')}"
            customer_segments[name] = customer_segments.get(name, 0) + int(row.get("value", 0))
    return {
        "total_revenue": round(total_revenue, 2), "transaction_count": total_orders,
        "avg_order_value": round(total_revenue / total_orders, 2) if total_orders else 0,
        "trend": [{"date": k, "revenue": round(v, 2)} for k, v in sorted(trend.items())[-30:]],
        "by_store": [{"name": k, "revenue": round(v, 2)} for k, v in sorted(locations.items(), key=lambda x: -x[1])],
        "by_category": [{"name": k, "value": round(v, 2)} for k, v in sorted(categories.items(), key=lambda x: -x[1])],
        "top_products": [{"name": k, "qty": round(v, 2)} for k, v in sorted(products.items(), key=lambda x: -x[1])[:10]],
        "forecast": [{**point, "predicted": round(point["predicted"], 2),
            "lower": round(point["lower"], 2), "upper": round(point["upper"], 2)}
            for _, point in sorted(forecast_by_date.items())], "anomalies": anomalies[:100],
        "customer_segments": [{"name": k, "value": v} for k, v in sorted(customer_segments.items())],
        "total_customers": total_customers,
        "avg_customer_value": round(customer_value_sum / total_customers, 2) if total_customers else 0,
        "training_rows": training_rows, "test_rows": test_rows,
        "replay_event_count": replay_event_count,
    }


@app.get("/health")
@app.get("/api/system/health")
def health() -> dict[str, Any]:
    reports = latest_reports()
    ready = [r for r in reports if r.get("status") == "ready"]
    return {"status": "ok", "health_score": 100 if ready else 0,
            "connected_nodes": len(reports), "ready_nodes": len(ready),
            "simulation": SIMULATION, "timestamp": now_utc()}


@app.post("/api/edge/reports")
async def ingest_edge_report(report: EdgeReport, x_edge_token: str | None = Header(default=None)) -> dict[str, Any]:
    if EDGE_SHARED_TOKEN and not secrets.compare_digest(x_edge_token or "", EDGE_SHARED_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid edge node token")
    body = report.model_dump()
    body["received_at"] = now_utc()
    body["last_seen_epoch"] = time.time()
    REPORTS[report.node_id] = body
    if report.live_event:
        event = report.live_event
        event_key = f"{report.node_id}:{event.get('played_at', '')}:{event.get('event_id', '')}"
        if not any(item.get("_event_key") == event_key for item in RECENT_LIVE_EVENTS):
            RECENT_LIVE_EVENTS.append({**event, "_event_key": event_key})
            del RECENT_LIVE_EVENTS[:-200]
            REPLAY_SUMMARY["batches_received"] += 1
            REPLAY_SUMMARY["replayed_revenue"] += float(event.get("amount", 0) or 0)
            REPLAY_SUMMARY["replayed_items"] += float(event.get("item_count", 0) or 0)
    await broadcast({"type": "edge_report", "node_id": report.node_id,
                     "status": report.status, "received_at": body["received_at"]})
    return {"accepted": True, "node_id": report.node_id, "received_at": body["received_at"]}


@app.get("/api/edge/nodes")
def edge_nodes() -> list[dict[str, Any]]:
    result = []
    now = time.time()
    for r in latest_reports():
        result.append({"node_id": r["node_id"], "status": "online" if now-r.get("last_seen_epoch", 0) < 45 else "offline",
                       "reported_status": r.get("status"), "partition_index": r.get("partition_index"),
                       "partition_count": r.get("partition_count"), "dataset": r.get("dataset", {}),
                       "models": r.get("models", {}), "last_seen": r.get("received_at"),
                       "analytics": r.get("analytics", {})})
    return sorted(result, key=lambda n: n["node_id"])


@app.get("/api/edge/summary")
def edge_summary() -> dict[str, Any]:
    nodes = edge_nodes()
    data = report_analytics()
    return {"nodes": nodes, "node_count": len(nodes), "online_count": sum(n["status"] == "online" for n in nodes),
            "ready_count": sum(n["reported_status"] == "ready" for n in nodes),
            "dataset_rows": sum(int(n["dataset"].get("item_rows", 0) or 0) for n in nodes),
            "models": sorted({model for n in nodes for model in n.get("models", {}).keys()}),
            "analytics": data}


@app.get("/api/analytics/sales")
def sales_analytics(days: int = 30) -> dict[str, Any]:
    data = report_analytics()
    if days > 0:
        data["trend"] = data["trend"][-min(days, 365):]
    return data


@app.get("/api/analytics/revenue-forecast")
def revenue_forecast() -> dict[str, Any]:
    data = report_analytics()
    forecasts = data["forecast"]
    nodes = [r for r in latest_reports() if r.get("status") == "ready"]
    scores = [(float(m["test_period_mae"]), float(m["baseline_test_mae"]),
               int(r.get("dataset", {}).get("test_item_rows", 0) or 0), m.get("test_selected_model"))
              for r in latest_reports() if r.get("status") == "ready"
              for m in [r.get("models", {}).get("revenue_forecast", {})]
              if m.get("test_period_mae") is not None and m.get("baseline_test_mae") is not None]
    total_weight = sum(weight for _, _, weight, _ in scores)
    test_mae = sum(score * weight for score, _, weight, _ in scores) / total_weight if total_weight else None
    baseline_mae = sum(score * weight for _, score, weight, _ in scores) / total_weight if total_weight else None
    skill = (1 - test_mae / baseline_mae) * 100 if test_mae is not None and baseline_mae else None
    node_scores = []
    for report in nodes:
        model = report.get("models", {}).get("revenue_forecast", {})
        if model.get("test_period_mae") is None:
            continue
        node_scores.append({"node_id": report["node_id"],
            "mae": model.get("test_period_mae"), "baseline_mae": model.get("baseline_test_mae"),
            "skill_pct": model.get("skill_vs_baseline_pct"), "selected_model": model.get("test_selected_model")})
    return {"historical": data["trend"], "forecast": forecasts,
            "test_period_mae": round(test_mae, 2) if test_mae is not None else None,
            "baseline_test_mae": round(baseline_mae, 2) if baseline_mae is not None else None,
            "skill_vs_baseline_pct": round(skill, 2) if skill is not None else None,
            "selected_models": sorted({str(model) for _, _, _, model in scores if model}),
            "forecast_nodes": len({r.get("node_id") for r in nodes if r.get("analytics", {}).get("forecast")}),
            "node_scores": node_scores,
            "training_rows": data["training_rows"], "test_rows": data["test_rows"],
            "replay_events": data["replay_event_count"], "model": "Sales forecast trained on each edge node"}


@app.get("/api/locations")
@app.get("/api/stores")  # backward-compatible alias for older dashboard clients
def stores() -> list[dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for r in latest_reports():
        if r.get("status") != "ready":
            continue
        for location in r.get("analytics", {}).get("locations", []):
            key = str(location.get("id", location.get("name", "Unknown")))
            if key not in result:
                result[key] = {**location, "id": key, "status": "Reporting", "edge_nodes": []}
            current = result[key]
            for metric in ("revenue", "item_count", "order_count"):
                current[metric] = current.get(metric, 0) + location.get(metric, 0)
            if r["node_id"] not in current["edge_nodes"]:
                current["edge_nodes"].append(r["node_id"])
    return list(result.values())


@app.get("/api/stores/{store_id}")
def store_detail(store_id: str) -> dict[str, Any]:
    for store in stores():
        if store.get("id") == store_id:
            return store
    raise HTTPException(404, "Location not found in connected edge reports")


@app.get("/api/inventory")
def inventory(store_id: str | None = None) -> list[dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for report in latest_reports():
        for row in report.get("analytics", {}).get("inventory", []):
            product_id = str(row.get("product_id", ""))
            if product_id and (store_id is None or store_id == report.get("node_id")):
                result[product_id] = {**row, "edge_node": report.get("node_id")}
    return list(result.values())


@app.get("/api/customers/analytics")
def customer_analytics() -> dict[str, Any]:
    data = report_analytics()
    return {"segments": data["customer_segments"], "total_customers": data["total_customers"],
            "avg_ltv": data["avg_customer_value"], "churn_risk_customers": [],
            "retention_rate": None, "source": "Indian e-commerce dataset; churn label depends on supplied columns"}


@app.get("/api/predictions/demand")
def demand_predictions() -> list[dict[str, Any]]:
    # Observed item sales are available; stock/reorder recommendations are not.
    rows = report_analytics()["top_products"]
    return [{"product": r["name"], "observed_order_items": r["qty"], "recommended_order": None,
             "current_stock": None, "source": "Indian e-commerce historical item sales"} for r in rows]


@app.get("/api/predictions/anomalies")
def anomalies() -> list[dict[str, Any]]:
    return report_analytics()["anomalies"]


@app.get("/api/predictions/segmentation")
def segmentation() -> dict[str, Any]:
    return {"clusters": [], "customer_clusters": report_analytics()["customer_segments"],
            "model_location": "edge nodes"}


@app.get("/api/ai/insights")
def insights() -> list[dict[str, Any]]:
    data = report_analytics()
    result = []
    online = [n for n in edge_nodes() if n["status"] == "online"]
    if online:
        result.append({"type": "success", "icon": "●", "text": f"{len(online)} edge node(s) are reporting."})
    else:
        result.append({"type": "warning", "icon": "○", "text": "No edge nodes have reported yet. Start nodes with the Indian e-commerce CSV dataset mounted."})
    if data["by_category"]:
        top = data["by_category"][0]
        result.append({"type": "info", "icon": "↗", "text": f"Top category by item revenue: {top['name']} ({top['value']:,.2f})."})
    if data["anomalies"]:
        result.append({"type": "warning", "icon": "!", "text": f"Edge models flagged {len(data['anomalies'])} unusual daily sales point(s)."})
    return result


@app.post("/api/ai/copilot")
def copilot(payload: dict[str, Any]) -> dict[str, str]:
    question = str(payload.get("question", "")).lower()
    data = report_analytics()
    if not latest_reports():
        return {"answer": "No edge reports are available yet. Start an edge node with the Indian e-commerce dataset mounted.", "visualization": "summary"}
    if "top" in question or "best" in question:
        rows = data["by_store"][:3]
        text = ", ".join(f"{r['name']}: {r['revenue']:,.2f}" for r in rows) or "No sales data available"
        return {"answer": f"Top customer locations by reported item revenue: {text}.", "visualization": "bar"}
    if "anomal" in question:
        return {"answer": f"Edge nodes reported {len(data['anomalies'])} anomaly point(s).", "visualization": "table"}
    if "customer" in question or "segment" in question:
        return {"answer": f"The edge nodes processed {data['total_customers']:,} distinct customer records. Customer segments: {len(data['customer_segments'])}.", "visualization": "pie"}
    if "forecast" in question or "predict" in question:
        count = sum(len(r.get("analytics", {}).get("forecast", [])) for r in latest_reports())
        return {"answer": f"Edge nodes generated {count} daily forecast point(s) using local Random Forest models.", "visualization": "line"}
    return {"answer": f"Connected nodes: {len(latest_reports())}. Reported orders: {data['transaction_count']:,}. Reported revenue: {data['total_revenue']:,.2f}.", "visualization": "summary"}


@app.get("/api/services/status")
def services() -> list[dict[str, Any]]:
    return [{"name": n["node_id"], "status": "Healthy" if n["status"] == "online" and n["reported_status"] == "ready" else "Offline",
             "instances": 1 if n["status"] == "online" else 0, "cpu": None, "memory": None,
             "uptime": None, "last_seen": n["last_seen"]} for n in edge_nodes()]


@app.get("/api/system/metrics/history")
def metrics_history() -> list[dict[str, Any]]:
    return []


@app.post("/api/chaos/trigger")
def trigger_chaos(payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action", ""))
    if action.lower() in {"pause", "disconnect"}:
        SIMULATION["status"] = "paused"
    elif action.lower() in {"resume", "reconnect"}:
        SIMULATION["status"] = "running"
    else:
        raise HTTPException(409, "The coordinator cannot terminate a Docker container on another host. Stop/restart that edge container to demonstrate a node outage.")
    return {"message": f"Coordinator demo state is now {SIMULATION['status']}; use Docker on the edge host to stop a real node.", "action": action}


@app.post("/api/simulation/control")
def simulation_control(payload: dict[str, Any]) -> dict[str, Any]:
    action = payload.get("action")
    if action == "pause": SIMULATION["status"] = "paused"
    elif action in {"start", "reset"}: SIMULATION["status"] = "running"
    elif action == "peak": SIMULATION["traffic_multiplier"] = 3.0
    elif action == "increase": SIMULATION["traffic_multiplier"] = min(5.0, SIMULATION["traffic_multiplier"] + 0.5)
    return SIMULATION


@app.get("/api/events/recent")
def recent_events(limit: int = 20) -> list[dict[str, Any]]:
    result = [{k: v for k, v in event.items() if k != "_event_key"} for event in RECENT_LIVE_EVENTS]
    return sorted(result, key=lambda e: e.get("played_at", ""), reverse=True)[:max(0, min(limit, 100))]


@app.get("/api/replay/summary")
def replay_summary() -> dict[str, Any]:
    return {**REPLAY_SUMMARY, "revenue_since_start": round(REPLAY_SUMMARY["replayed_revenue"], 2),
            "items_since_start": round(REPLAY_SUMMARY["replayed_items"], 2)}


@app.get("/api/architecture")
def architecture() -> dict[str, Any]:
    return {"nodes": [{"id": n["node_id"], "status": n["status"], "pods": 1,
                        "partition": f"{n['partition_index']}/{n['partition_count']}", "cpu": None}
                       for n in edge_nodes()], "services": services()}


@app.get("/api/cost")
def cost() -> dict[str, Any]:
    return {"available": False, "message": "Cloud billing metrics are not connected."}


@app.get("/api/green-score")
def green_score() -> dict[str, Any]:
    return {"available": False, "message": "Energy telemetry is not connected."}


@app.websocket("/ws/events")
async def events_socket(ws: WebSocket) -> None:
    await ws.accept()
    WS_CLIENTS.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "snapshot", "nodes": edge_nodes()}))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        WS_CLIENTS.discard(ws)
    except Exception:
        WS_CLIENTS.discard(ws)
