# RetailSphere AI: Indian e-commerce edge analytics

RetailSphere demonstrates edge-first analytics for the Kaggle [Indian E-Commerce Sales and Customer Analytics](https://www.kaggle.com/datasets/shiyalkishan01/indian-e-commerce-sales-and-customer-analytics) dataset. Each Docker edge node reads a deterministic customer shard, prepares features and runs most analytics/ML locally. It sends aggregate reports to a central FastAPI service; the React dashboard combines those reports. Raw CSV rows remain on the edge host.

The linked Kaggle collection includes orders, order items, products and customers, with optional payments, shipments, returns, campaigns and reviews. The loader currently consumes the core four CSVs. The dataset documentation describes generated/synthetic records; treat results as a reproducible demonstration, not production retail measurements.

## 1. Download and prepare data

Download the dataset from Kaggle (manually or with Kaggle's CLI) and extract the four core files into `data/indian-ecommerce/` at the repository root, preserving these base filenames:

```text
data/indian-ecommerce/
  orders.csv
  order_items.csv
  products.csv
  customers.csv
```

Keep the source CSVs local; they are ignored by Git. Additional dataset CSVs can remain in this directory. The edge loader normalizes header punctuation and capitalization and recognizes common header variants. Required data is an order ID and date in `orders.csv`, an order ID and item revenue (line total or unit price) in `order_items.csv`. Product and customer columns are optional, but their CSV files should be present. If the original files have different filenames, rename copies to the four names above. A schema error lists detected columns and the fields it could not map.

Supported values are derived from the supplied files. Currency is shown as INR for this Indian dataset, but verify the dataset's price documentation before interpreting values. Inventory is displayed only when a supported current-stock column exists; historical item quantities are not substituted for stock. Missing churn labels are not inferred.

## 2. Run locally with Docker Compose

Install Docker Desktop with Docker Compose, then from this repository root:

```powershell
Copy-Item .env.example .env
# Set EDGE_SHARED_TOKEN in .env to a private demo value shared by all nodes.
docker compose up --build
```

Open the dashboard at `http://localhost:3000`, the central API at `http://localhost:8000`, and API docs at `http://localhost:8000/docs`. Compose starts the coordinator, dashboard, and two edge containers. They divide customers deterministically across partitions 0/2 and 1/2. Their health endpoints are exposed at ports 8101 and 8102. Reports are held in coordinator memory, so they are cleared if the coordinator restarts; agents report again automatically.

Stop the stack with `docker compose down`. Dataset files are mounted read-only into edge containers. Keep `.env` private and do not commit it.

## 3. Run a node on another device

Run the central API and dashboard on a computer reachable from the other device. Find its LAN IP (example `192.168.1.20`) and allow inbound TCP port 8000 on the host firewall. Both devices must be able to reach each other. On the edge device, copy/clone the project, put the four CSVs in `data/indian-ecommerce/`, and install Docker. Build the image:

```powershell
docker build -t retailsphere-edge ./edge-node
```

Run a uniquely named node. Replace the IP and token with the central host address and the same token configured in its `.env`:

```powershell
docker run -d --name edge-laptop-02 -p 8100:8100 `
  -e NODE_ID=edge-laptop-02 `
  -e DATA_DIR=/data/indian-ecommerce `
  -e CENTRAL_API_URL=http://192.168.1.20:8000 `
  -e EDGE_SHARED_TOKEN=change-this-demo-token `
  -e PARTITION_INDEX=1 -e PARTITION_COUNT=2 `
  -v "${PWD}/data/indian-ecommerce:/data/indian-ecommerce:ro" retailsphere-edge
```

Choose a unique partition index from `0` through `PARTITION_COUNT - 1`. The nodes must use the same partition count and dataset version. Since partitioning hashes customer IDs, each customer's orders go to one node; every node needs the full source files so it can select its shard. The node should appear in **Edge Nodes** within a heartbeat interval. Check `http://localhost:8100/health` on the edge device. Demonstrate failure and recovery with:

```powershell
docker stop edge-laptop-02
docker start edge-laptop-02
```

For local Compose, the edge agents reach the coordinator by Docker service name `backend`. A separately hosted edge device must use a routable LAN/cloud URL, not `localhost` or the Compose-only `backend` name.

## Data flow and ML location

```text
Kaggle CSVs on each edge host (read-only)
             ↓ customer-ID hash shard
Docker edge node: join + feature preparation + ML
  Random Forest or naive-baseline revenue forecast | Isolation Forest anomalies | K-means customer groups
             ↓ aggregate JSON over HTTP
Central FastAPI: authenticate + retain latest report per node + aggregate summaries
             ↓ REST polling + WebSocket report events
React dashboard
```

- **Partitioning:** SHA-256 of customer ID modulo the configured partition count.
- **Forecast:** the node creates lag, rolling-average, rolling-variation and calendar features. It compares a Random Forest with seasonal-naive (same weekday last week) and last-day baselines on a chronological validation slice, then selects the lowest-MAE method. The selected method makes a seven-day forecast. On the later held-out dates, it reports MAE alongside the baseline and skill percentage; positive skill means lower error than the baseline.
- **Anomaly detection:** Isolation Forest flags unusual daily sales values when enough observations and variation exist.
- **Customer segmentation:** log-transformed spend, order frequency, average order value and recency are robust-scaled locally. K-means tries between two and six groups and selects the count with the best silhouette score when enough distinct customers exist.
- **Coordinator:** combines node-level trend, revenue, category, location, product, customer-cluster, forecast and anomaly summaries; no raw order records are ingested.

## Train/test split and demo replay

For each edge node, the order timeline is split chronologically: roughly the first 80% of distinct dates are the training period, and the final 20% are held out. Orders from the same date stay together, so the split is by time rather than random rows. Forecast selection and customer groups use training-period records. The forecast evaluation walks forward through held-out dates, using each preceding observed day as available history, and compares MAE with a simple baseline. This provides a meaningful reference score; actual accuracy depends on the dataset and should be read from the running dashboard.

The held-out period is replayed to the dashboard as simulated live activity. The node groups test records by date, location, and category, then sends one group every five seconds (`PLAYBACK_SECONDS` controls the pace). This makes the edge-to-central reporting flow visible without describing historical purchases as new live sales. The activity screen and dashboard show replayed test events. If fewer than two distinct order dates are present, there is no test period to replay. Set `REFRESH_SECONDS` to a positive value on an edge node to reload the CSV and rebuild its split periodically; it still does not create a live transaction feed.

This setup shows containers acting as edge nodes on separate devices, with a central reporting/dashboard tier. It does not provide durable storage, TLS termination, remote container orchestration, or an offline report queue. For a public cloud deployment, use a reachable HTTPS endpoint and configure a strong shared token, CORS allowlist and ingress/firewall rules. Free-tier availability and limits depend on the selected cloud provider; the project can be containerized for a free-tier host, but this README does not claim a live deployment.

## Project services

- `edge-node/`: data ingestion, sharding, local ML, report sender and node health endpoint.
- `backend/`: FastAPI coordinator, report validation/aggregation, REST API and WebSocket updates.
- `frontend/`: React + TypeScript dashboard, served by Nginx in Docker.
- `docker-compose.yml`: local multi-container demonstration.
- `data/indian-ecommerce/`: local dataset location (CSV files excluded from Git).
