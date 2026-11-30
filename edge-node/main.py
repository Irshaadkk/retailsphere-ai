"""Indian e-commerce edge agent: process one customer/order shard locally."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from fastapi import FastAPI
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.preprocessing import RobustScaler

NODE_ID = os.getenv("NODE_ID", socket.gethostname())
DATA_DIR = Path(os.getenv("DATA_DIR", "/data/indian-ecommerce"))
CENTRAL_API_URL = os.getenv("CENTRAL_API_URL", "http://backend:8000").rstrip("/")
EDGE_SHARED_TOKEN = os.getenv("EDGE_SHARED_TOKEN", "")
PARTITION_COUNT = max(1, int(os.getenv("PARTITION_COUNT", "1")))
PARTITION_INDEX = int(os.getenv("PARTITION_INDEX", "0")) % PARTITION_COUNT
HEARTBEAT_SECONDS = max(3, int(os.getenv("HEARTBEAT_SECONDS", "10")))
REFRESH_SECONDS = max(0, int(os.getenv("REFRESH_SECONDS", "0")))
PLAYBACK_SECONDS = max(1, int(os.getenv("PLAYBACK_SECONDS", "5")))

app = FastAPI(title=f"RetailSphere Edge Node {NODE_ID}", version="3.0.0")
REPORT: dict[str, Any] = {"node_id": NODE_ID, "partition_index": PARTITION_INDEX,
    "partition_count": PARTITION_COUNT, "status": "waiting_for_dataset", "dataset": {},
    "analytics": {}, "models": {}, "anomalies": []}
LAST_CENTRAL_POST: str | None = None
LAST_CENTRAL_ERROR: str | None = None
PLAYBACK_EVENTS: list[dict[str, Any]] = []
PLAYBACK_INDEX = 0

# Canonical fields map to likely header variants. Names are normalized by
# dropping punctuation and case, so Item Price, item_price, and ITEM-PRICE match.
ALIASES: dict[str, dict[str, list[str]]] = {
    "orders": {
        "order_id": ["order_id", "orderid", "transaction_id", "purchase_id"],
        "customer_id": ["customer_id", "customerid", "user_id", "buyer_id"],
        "date": ["order_date", "order_datetime", "order_timestamp", "purchase_date", "transaction_date", "created_at", "date", "timestamp"],
        "status": ["order_status", "status", "fulfillment_status", "delivery_status"],
    },
    "order_items": {
        "order_id": ["order_id", "orderid", "transaction_id", "purchase_id"],
        "item_id": ["order_item_id", "item_id", "line_item_id", "orderline_id"],
        "product_id": ["product_id", "productid", "sku", "sku_id", "item_sku"],
        "product_name": ["product_name", "item_name", "product", "name"],
        "category": ["category", "product_category", "category_name", "product_type"],
        "quantity": ["quantity", "qty", "units", "item_quantity"],
        "unit_price": ["unit_price", "price_per_unit", "selling_price", "sale_price", "item_price", "price", "unit_price_inr", "selling_price_inr", "final_price", "amount", "item_amount", "sales_value"],
        "line_total": ["line_total", "item_total", "total_price", "line_amount", "sales_amount", "revenue", "subtotal", "total_amount"],
        "discount": ["discount", "discount_amount", "discount_value", "discount_inr"],
    },
    "products": {
        "product_id": ["product_id", "productid", "sku", "sku_id", "item_sku"],
        "product_name": ["product_name", "item_name", "name", "title"],
        "category": ["category", "product_category", "category_name", "product_type"],
        "unit_price": ["unit_price", "price_per_unit", "selling_price", "sale_price", "price", "unit_price_inr"],
        "stock": ["stock_quantity", "current_stock", "stock_on_hand", "inventory_quantity", "available_stock", "stock", "quantity_in_stock", "inventory"],
    },
    "customers": {
        "customer_id": ["customer_id", "customerid", "user_id", "buyer_id"],
        "city": ["city", "customer_city", "town"], "state": ["state", "customer_state", "province"],
        "region": ["region", "zone", "area"], "segment": ["segment", "customer_segment", "customer_type"],
    },
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def table_path(table: str) -> Path:
    matches = sorted(DATA_DIR.glob(f"{table}.csv"))
    if not matches:
        raise FileNotFoundError(f"Missing {table}.csv in {DATA_DIR}")
    return matches[0]


def load_table(table: str, required: list[str], optional: list[str] | None = None) -> pd.DataFrame:
    path = table_path(table)
    headers = list(pd.read_csv(path, nrows=0).columns)
    by_normalized = {norm(header): header for header in headers}
    schema = ALIASES.get(table, {})
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for field in required + (optional or []):
        candidates = schema.get(field, [field])
        original = next((by_normalized[norm(candidate)] for candidate in candidates if norm(candidate) in by_normalized), None)
        if original:
            resolved[field] = original
        elif field in required:
            missing.append(f"{field} (accepted names: {', '.join(candidates)})")
    if missing:
        raise ValueError(f"{path.name} missing required field(s): {'; '.join(missing)}. Found columns: {', '.join(headers)}")
    frame = pd.read_csv(path, usecols=list(dict.fromkeys(resolved.values())), dtype=str, low_memory=False)
    return frame.rename(columns={original: canonical for canonical, original in resolved.items()})


def number(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce").fillna(default)


def stable_partition(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:12], 16) % PARTITION_COUNT


FORECAST_LAGS = (1, 2, 3, 7, 14, 28)
FORECAST_WINDOWS = (7, 14, 28)
MIN_FORECAST_DAYS = 56


def series_features(history: list[float], day: pd.Timestamp) -> list[float]:
    """Create lag, rolling-statistic and cyclical calendar features from past values."""
    values = np.asarray(history, dtype=float)
    features = [float(values[-lag]) for lag in FORECAST_LAGS]
    for window in FORECAST_WINDOWS:
        recent = values[-window:]
        features.extend([float(np.mean(recent)), float(np.std(recent))])
    features.extend([
        float(np.sin(2 * np.pi * day.dayofweek / 7)),
        float(np.cos(2 * np.pi * day.dayofweek / 7)),
        float(np.sin(2 * np.pi * day.dayofyear / 365.25)),
        float(np.cos(2 * np.pi * day.dayofyear / 365.25)),
    ])
    return features


def supervised_series(daily: pd.Series) -> tuple[np.ndarray, np.ndarray, list[int]]:
    values = daily.to_numpy(dtype=float)
    dates = list(daily.index)
    positions = list(range(max(FORECAST_LAGS), len(values)))
    x = np.asarray([series_features(values[:i].tolist(), dates[i]) for i in positions], dtype=float)
    y = np.asarray([values[i] for i in positions], dtype=float)
    return x, y, positions


def fit_selected_forecaster(daily: pd.Series) -> dict[str, Any] | None:
    """Select a forest only when it beats time-series naive baselines on validation."""
    if len(daily) < MIN_FORECAST_DAYS:
        return None
    x, y, positions = supervised_series(daily)
    if len(x) < 10:
        return None
    split = min(max(1, int(len(x) * 0.8)), len(x) - 1)
    values = daily.to_numpy(dtype=float)
    validation_positions = positions[split:]
    actual = y[split:]
    seasonal = np.asarray([values[i - 7] for i in validation_positions], dtype=float)
    last_value = np.asarray([values[i - 1] for i in validation_positions], dtype=float)
    baseline_scores = {
        "seasonal_naive_7_day": float(mean_absolute_error(actual, seasonal)),
        "last_value": float(mean_absolute_error(actual, last_value)),
    }
    baseline_name = min(baseline_scores, key=baseline_scores.get)
    choices = [(baseline_scores[baseline_name], baseline_name, None)]

    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.8,
        random_state=42, n_jobs=1)
    forest.fit(x[:split], y[:split])
    forest_score = float(mean_absolute_error(actual, forest.predict(x[split:])))
    choices.append((forest_score, "random_forest", forest))
    validation_mae, selected, _ = min(choices, key=lambda choice: choice[0])

    fitted_model = None
    if selected == "random_forest":
        fitted_model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.8,
            random_state=42, n_jobs=1)
        fitted_model.fit(x, y)
    return {"name": selected, "model": fitted_model, "validation_mae": validation_mae,
        "baseline_name": baseline_name, "baseline_mae": baseline_scores[baseline_name],
        "x": x, "y": y}


def selected_prediction(selection: dict[str, Any], history: list[float], day: pd.Timestamp) -> float:
    if selection["name"] == "random_forest":
        return max(0.0, float(selection["model"].predict(np.asarray([series_features(history, day)]))[0]))
    if selection["name"] == "seasonal_naive_7_day":
        return max(0.0, float(history[-7]))
    return max(0.0, float(history[-1]))


def forecast_daily(daily: pd.Series) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selection = fit_selected_forecaster(daily)
    if selection is None:
        return [], {"status": "insufficient_history", "observations": int(len(daily)),
                    "minimum_required": MIN_FORECAST_DAYS}
    history = daily.to_list()
    output = []
    for offset in range(1, 8):
        day = daily.index[-1] + pd.Timedelta(days=offset)
        prediction = selected_prediction(selection, history, day)
        history.append(prediction)
        error = selection["validation_mae"]
        output.append({"date": day.date().isoformat(), "predicted": round(prediction, 2),
            "lower": round(max(0, prediction-error), 2), "upper": round(prediction+error, 2), "node_id": NODE_ID})
    return output, {"status": "trained", "algorithm": selection["name"], "observations": len(daily),
        "validation_mae": round(selection["validation_mae"], 2), "baseline": selection["baseline_name"],
        "baseline_validation_mae": round(selection["baseline_mae"], 2), "forecast_horizon_days": 7,
        "feature_count": int(selection["x"].shape[1])}


def evaluate_test_period(train_daily: pd.Series, test_daily: pd.Series) -> dict[str, float | str] | None:
    """Walk forward through held-out dates and compare the selected model to its baseline."""
    selection = fit_selected_forecaster(train_daily)
    if selection is None or test_daily.empty:
        return None
    history = train_daily.to_list()
    actual, predicted, baseline_predictions = [], [], []
    for day, value in test_daily.items():
        predicted.append(selected_prediction(selection, history, day))
        if selection["baseline_name"] == "seasonal_naive_7_day":
            baseline_predictions.append(max(0.0, float(history[-7])))
        else:
            baseline_predictions.append(max(0.0, float(history[-1])))
        actual.append(float(value))
        history.append(float(value))
    model_mae = float(mean_absolute_error(actual, predicted))
    baseline_mae = float(mean_absolute_error(actual, baseline_predictions))
    skill = (1 - model_mae / baseline_mae) * 100 if baseline_mae > 0 else 0.0
    return {"model_mae": model_mae, "baseline_mae": baseline_mae,
        "skill_vs_baseline_pct": skill, "selected_model": selection["name"]}


def cluster_counts(frame: pd.DataFrame, columns: list[str], prefix: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(frame) < 3:
        return [], {"status": "insufficient_entities", "entities": int(len(frame))}
    raw = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)
    values = RobustScaler().fit_transform(np.log1p(raw.to_numpy(dtype=float)))
    distinct = len(np.unique(np.round(values, decimals=8), axis=0))
    max_clusters = min(6, distinct - 1, len(frame) - 1)
    if max_clusters < 2:
        return [], {"status": "insufficient_variation", "entities": int(len(frame))}
    best: tuple[float, np.ndarray, int] | None = None
    for count in range(2, max_clusters + 1):
        labels = KMeans(n_clusters=count, random_state=42, n_init=10).fit_predict(values)
        score = float(silhouette_score(values, labels, sample_size=min(2000, len(values)), random_state=42))
        if best is None or score > best[0]:
            best = (score, labels, count)
    assert best is not None
    score, labels, count = best
    counts = pd.Series(labels).value_counts().sort_index()
    return ([{"name": f"{prefix} {int(i)+1}", "value": int(n)} for i, n in counts.items()],
            {"status": "trained", "algorithm": "log1p + RobustScaler + silhouette-selected KMeans",
             "entities": int(len(frame)), "clusters": count, "silhouette_score": round(score, 3)})


def build_report() -> dict[str, Any]:
    orders = load_table("orders", ["order_id", "date"], ["customer_id", "status"])
    items = load_table("order_items", ["order_id"], ["item_id", "product_id", "product_name", "category", "quantity", "unit_price", "line_total", "discount"])
    products = load_table("products", [], ["product_id", "product_name", "category", "unit_price", "stock"])
    customers = load_table("customers", [], ["customer_id", "city", "state", "region", "segment"])
    if "customer_id" not in orders:
        orders["customer_id"] = orders["order_id"]
    if "quantity" not in items:
        items["quantity"] = "1"
    items["quantity"] = number(items["quantity"], 1)
    if "unit_price" not in items and "product_id" in items and "product_id" in products and "unit_price" in products:
        items = items.merge(products[["product_id", "unit_price"]].drop_duplicates("product_id"), on="product_id", how="left", suffixes=("", "_product"))
        if "unit_price" not in items:
            items["unit_price"] = items["unit_price_product"]
    if "unit_price" in items:
        items["unit_price"] = number(items["unit_price"])
    if "line_total" in items:
        items["line_total"] = number(items["line_total"], np.nan)
    if "discount" in items:
        items["discount"] = number(items["discount"])
    else:
        items["discount"] = 0.0
    if "line_total" in items and items["line_total"].notna().any():
        items["sales_amount"] = items["line_total"].fillna(items.get("unit_price", 0) * items["quantity"] - items["discount"])
    elif "unit_price" in items:
        items["sales_amount"] = (items["unit_price"] * items["quantity"] - items["discount"]).clip(lower=0)
    else:
        raise ValueError("order_items.csv needs a line total or unit price column; see README for supported names")

    orders["order_id"] = orders["order_id"].astype(str).str.strip()
    orders["customer_id"] = orders["customer_id"].fillna(orders["order_id"]).astype(str).str.strip()
    items["order_id"] = items["order_id"].astype(str).str.strip()
    orders["date"] = pd.to_datetime(orders["date"], errors="coerce", dayfirst=True, utc=True)
    orders = orders.dropna(subset=["date"])
    if "status" in orders:
        canceled = orders["status"].fillna("").str.lower().str.contains(r"cancel|fail|void", regex=True)
        orders = orders[~canceled]

    timeline_dates = sorted(orders["date"].dt.strftime("%Y-%m-%d").unique())
    split_index = min(max(1, int(len(timeline_dates) * 0.8)), len(timeline_dates) - 1) if len(timeline_dates) > 1 else len(timeline_dates)
    split_date = timeline_dates[split_index] if split_index < len(timeline_dates) else None

    key_field = "customer_id"
    assigned_orders = orders[orders[key_field].map(stable_partition) == PARTITION_INDEX].copy()
    if assigned_orders.empty:
        return {"node_id": NODE_ID, "partition_index": PARTITION_INDEX, "partition_count": PARTITION_COUNT,
            "status": "ready", "sent_at": utcnow(), "dataset": {"order_rows": 0, "item_rows": 0, "customer_count": 0},
            "analytics": {}, "models": {"forecast": {"status": "no_partition_data"}}, "anomalies": [],
            "_playback_events": []}
    joined = items.merge(assigned_orders, on="order_id", how="inner")
    if joined.empty:
        raise ValueError("No order_items matched orders in this node's partition; check order_id values and CSV versions")

    product_cols = [c for c in ["product_id", "product_name", "category", "unit_price", "stock"] if c in products]
    if "product_id" in joined and "product_id" in products:
        joined["product_id"] = joined["product_id"].astype(str).str.strip()
        p = products[product_cols].drop_duplicates("product_id").copy()
        p["product_id"] = p["product_id"].astype(str).str.strip()
        joined = joined.merge(p, on="product_id", how="left", suffixes=("", "_product"))
        for field in ["product_name", "category"]:
            if f"{field}_product" in joined:
                joined[field] = joined.get(field, pd.Series(index=joined.index, dtype=object)).fillna(joined[f"{field}_product"])
    for field, fallback in [("category", "Uncategorized"), ("product_name", "Unknown product")]:
        if field not in joined:
            joined[field] = fallback
        else:
            joined[field] = joined[field].fillna(fallback)
    joined["date"] = joined["date"].dt.strftime("%Y-%m-%d")
    joined["quantity"] = number(joined["quantity"])
    joined["sales_amount"] = number(joined["sales_amount"])
    joined["item_id"] = joined["item_id"] if "item_id" in joined else joined.index.astype(str)

    if "customer_id" in customers and "customer_id" in assigned_orders:
        customers["customer_id"] = customers["customer_id"].astype(str).str.strip()
        cust_cols = [c for c in ["customer_id", "city", "state", "region", "segment"] if c in customers]
        cust = customers[cust_cols].drop_duplicates("customer_id")
        joined["customer_id"] = joined["customer_id"].astype(str).str.strip()
        joined = joined.merge(cust, on="customer_id", how="left", suffixes=("", "_customer"))
    for field in ["city", "state", "region"]:
        if field not in joined:
            joined[field] = "Unknown"
        else:
            joined[field] = joined[field].fillna("Unknown")
    joined["location"] = joined["city"].astype(str) + ", " + joined["state"].astype(str)

    if split_date:
        test_rows = joined[joined["date"] >= split_date].copy()
        joined = joined[joined["date"] < split_date].copy()
    else:
        test_rows = joined.iloc[0:0].copy()

    playback_groups = test_rows.groupby(["date", "location", "category"], as_index=False).agg(
        amount=("sales_amount", "sum"), item_count=("quantity", "sum")).sort_values(["date", "location"])
    playback_events = [{"date": str(row.date), "location": str(row.location), "category": str(row.category),
        "amount": round(float(row.amount), 2), "item_count": round(float(row.item_count), 2)}
        for row in playback_groups.head(10000).itertuples(index=False)]

    if joined.empty:
        raise ValueError("The chronological training portion is empty; provide orders across more than one date")

    daily = joined.groupby("date")["sales_amount"].sum().sort_index()
    date_index = pd.date_range(pd.to_datetime(daily.index).min(), pd.to_datetime(daily.index).max(), freq="D")
    daily.index = pd.to_datetime(daily.index)
    daily = daily.reindex(date_index, fill_value=0.0)
    forecast, forecast_info = forecast_daily(daily)
    test_daily = pd.Series(dtype=float)
    if not test_rows.empty:
        test_daily = test_rows.groupby("date")["sales_amount"].sum().sort_index()
        test_daily.index = pd.to_datetime(test_daily.index)
        test_daily = test_daily.reindex(pd.date_range(test_daily.index.min(), test_daily.index.max(), freq="D"), fill_value=0.0)
    test_metrics = evaluate_test_period(daily, test_daily)
    forecast_info["test_period_mae"] = round(test_metrics["model_mae"], 2) if test_metrics else None
    forecast_info["baseline_test_mae"] = round(test_metrics["baseline_mae"], 2) if test_metrics else None
    forecast_info["skill_vs_baseline_pct"] = round(test_metrics["skill_vs_baseline_pct"], 2) if test_metrics else None
    forecast_info["test_selected_model"] = test_metrics["selected_model"] if test_metrics else None
    anomaly_rows: list[dict[str, Any]] = []
    if len(daily) >= 20 and float(daily.std()) > 0:
        model = IsolationForest(contamination=0.04, random_state=42, n_estimators=100)
        labels = model.fit_predict(daily.to_numpy().reshape(-1, 1))
        scores = model.decision_function(daily.to_numpy().reshape(-1, 1))
        anomaly_rows = [{"date": day.date().isoformat(), "metric": "Daily sales", "value": round(float(value), 2),
            "severity": "High" if score < -0.1 else "Medium", "description": f"Unusual sales on {day.date().isoformat()} at {NODE_ID}", "node_id": NODE_ID}
            for (day, value), label, score in zip(daily.items(), labels, scores) if label == -1]
        anomaly_info = {"status": "trained", "algorithm": "IsolationForest", "observations": len(daily), "flagged": len(anomaly_rows)}
    else:
        anomaly_info = {"status": "insufficient_variation", "observations": len(daily)}

    customer_orders = joined.groupby(["customer_id", "order_id"], as_index=False).agg(
        order_value=("sales_amount", "sum"), last_order=("date", "max"))
    customer_features = customer_orders.groupby("customer_id").agg(revenue=("order_value", "sum"),
        order_count=("order_id", "nunique"), avg_order=("order_value", "mean"),
        last_order=("last_order", "max")).reset_index()
    customer_features["recency_days"] = (pd.to_datetime(daily.index.max()) - pd.to_datetime(customer_features["last_order"])).dt.days.clip(lower=0)
    customer_segments, customer_model = cluster_counts(customer_features,
        ["revenue", "order_count", "avg_order", "recency_days"], "Customer segment")
    item_group = joined.groupby("product_name").agg(qty=("quantity", "sum"), revenue=("sales_amount", "sum"), category=("category", "first")).sort_values("qty", ascending=False).head(15)
    top_products = [{"name": str(index), "qty": round(float(row.qty), 2), "revenue": round(float(row.revenue), 2), "category": str(row.category)} for index, row in item_group.iterrows()]
    category_sales = joined.groupby("category")["sales_amount"].sum().sort_values(ascending=False)
    location_sales = joined.groupby(["location", "city", "state"], as_index=False).agg(revenue=("sales_amount", "sum"),
        order_count=("order_id", "nunique"), item_count=("quantity", "sum")).sort_values("revenue", ascending=False)
    locations = [{"id": str(row.location), "name": str(row.city), "city": str(row.city), "state": str(row.state),
        "revenue": round(float(row.revenue), 2), "order_count": int(row.order_count), "item_count": round(float(row.item_count), 2)}
        for row in location_sales.itertuples(index=False)]
    by_location = [{"name": str(row.location), "revenue": round(float(row.revenue), 2)} for row in location_sales.itertuples(index=False)]

    inventory = []
    if "stock" in products and "product_id" in products:
        stock_rows = products[[c for c in ["product_id", "product_name", "category", "stock"] if c in products]].drop_duplicates("product_id")
        for row in stock_rows.itertuples(index=False):
            if str(row.product_id) in set(joined["product_id"].astype(str)):
                inventory.append({"product_id": str(row.product_id), "product_name": str(getattr(row, "product_name", row.product_id)),
                    "category": str(getattr(row, "category", "Uncategorized")), "stock": float(number(pd.Series([row.stock])).iloc[0]) if pd.notna(row.stock) else None})

    trend = [{"date": day.date().isoformat(), "revenue": round(float(value), 2)} for day, value in daily.tail(180).items()]
    event_groups = joined.groupby(["date", "location", "category"], as_index=False).agg(amount=("sales_amount", "sum"), item_count=("quantity", "sum")).sort_values("date", ascending=False).head(12)
    recent_events = [{"timestamp": str(r.date), "store": str(r.location), "store_id": str(r.location),
        "product": str(r.category), "amount": round(float(r.amount), 2), "item_count": round(float(r.item_count), 2),
        "type": "DAILY_CATEGORY_AGGREGATE", "node_id": NODE_ID} for r in event_groups.itertuples(index=False)]

    analytics = {"total_revenue": round(float(joined["sales_amount"].sum()), 2),
        "order_count": int(joined["order_id"].nunique()), "trend": trend, "forecast": forecast,
        "by_location": by_location,
        "by_category": [{"name": str(k), "value": round(float(v), 2)} for k, v in category_sales.items()],
        "top_products": top_products, "locations": locations, "customer_segments": customer_segments,
        "customer_count": int(customer_features["customer_id"].nunique()),
        "customer_value_sum": round(float(customer_features["revenue"].sum()), 2),
        "inventory": inventory, "recent_events": recent_events}
    return {"node_id": NODE_ID, "partition_index": PARTITION_INDEX, "partition_count": PARTITION_COUNT,
        "status": "ready", "sent_at": utcnow(),
        "dataset": {"order_rows": int(len(assigned_orders)), "item_rows": int(len(joined) + len(test_rows)),
            "training_item_rows": int(len(joined)), "test_item_rows": int(len(test_rows)),
            "split_date": split_date, "test_replay_events": len(playback_events),
            "customer_count": int(customer_features["customer_id"].nunique()), "source": "Indian E-Commerce Sales & Customer Analytics"},
        "analytics": analytics,
        "models": {"revenue_forecast": forecast_info, "sales_anomaly": anomaly_info,
            "customer_segmentation": customer_model}, "anomalies": anomaly_rows,
        "_playback_events": playback_events}


def post_to_central(report: dict[str, Any]) -> None:
    global LAST_CENTRAL_POST, LAST_CENTRAL_ERROR
    headers = {"Content-Type": "application/json"}
    if EDGE_SHARED_TOKEN:
        headers["X-Edge-Token"] = EDGE_SHARED_TOKEN
    request = Request(f"{CENTRAL_API_URL}/api/edge/reports", data=json.dumps(report).encode(), headers=headers, method="POST")
    with urlopen(request, timeout=8) as response:
        response.read()
    LAST_CENTRAL_POST, LAST_CENTRAL_ERROR = utcnow(), None


async def heartbeat_loop() -> None:
    last_attempt = 0.0
    next_playback = 0.0
    while True:
        elapsed = time.monotonic() - last_attempt
        retry_dataset = REPORT.get("status") in {"waiting_for_dataset", "dataset_error"} and elapsed >= 60
        refresh = REFRESH_SECONDS > 0 and last_attempt > 0 and elapsed >= REFRESH_SECONDS
        if last_attempt == 0 or retry_dataset or refresh:
            last_attempt = time.monotonic()
            try:
                REPORT.clear()
                fresh_report = await asyncio.to_thread(build_report)
                global PLAYBACK_EVENTS, PLAYBACK_INDEX
                PLAYBACK_EVENTS = fresh_report.pop("_playback_events", [])
                PLAYBACK_INDEX = 0
                REPORT.update(fresh_report)
            except (FileNotFoundError, ValueError) as exc:
                REPORT.update({"status": "dataset_error" if isinstance(exc, ValueError) else "waiting_for_dataset",
                    "dataset": {"source": str(DATA_DIR), "detail": str(exc)}, "analytics": {}, "models": {}, "anomalies": [], "sent_at": utcnow()})
                PLAYBACK_EVENTS, PLAYBACK_INDEX = [], 0
            except Exception as exc:
                REPORT.update({"status": "dataset_error", "dataset": {"source": str(DATA_DIR), "detail": str(exc)},
                    "analytics": {}, "models": {}, "anomalies": [], "sent_at": utcnow()})
                PLAYBACK_EVENTS, PLAYBACK_INDEX = [], 0
        if REPORT.get("status") == "ready" and PLAYBACK_EVENTS and time.monotonic() >= next_playback:
            event = PLAYBACK_EVENTS[PLAYBACK_INDEX]
            REPORT["live_event"] = {**event, "event_id": f"{NODE_ID}-{PLAYBACK_INDEX}", "node_id": NODE_ID,
                "source": "held_out_test_data", "played_at": utcnow()}
            PLAYBACK_INDEX = (PLAYBACK_INDEX + 1) % len(PLAYBACK_EVENTS)
            next_playback = time.monotonic() + PLAYBACK_SECONDS
        REPORT["sent_at"] = utcnow()
        try:
            await asyncio.to_thread(post_to_central, dict(REPORT))
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            global LAST_CENTRAL_ERROR
            LAST_CENTRAL_ERROR = str(exc)
        await asyncio.sleep(HEARTBEAT_SECONDS)


@app.on_event("startup")
async def startup() -> None:
    app.state.heartbeat_task = asyncio.create_task(heartbeat_loop())


@app.on_event("shutdown")
async def shutdown() -> None:
    task = getattr(app.state, "heartbeat_task", None)
    if task:
        task.cancel()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": REPORT.get("status"), "node_id": NODE_ID, "dataset": REPORT.get("dataset", {}),
        "last_central_post": LAST_CENTRAL_POST, "central_error": LAST_CENTRAL_ERROR}


@app.get("/api/node/status")
def node_status() -> dict[str, Any]:
    return REPORT | {"last_central_post": LAST_CENTRAL_POST, "central_error": LAST_CENTRAL_ERROR,
        "central_api_url": CENTRAL_API_URL, "data_dir": str(DATA_DIR)}
