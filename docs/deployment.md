# Single-VM Deployment Guide (Docker Compose + HTTPS)

This guide deploys the full RoadScan stack (`api`, `frontend`, `mlflow`, `prometheus`, `grafana`, and `caddy` HTTPS reverse proxy) onto a single Linux VM (e.g. Ubuntu 22.04/24.04).

## 1. Prerequisites on the VM

- Docker Engine & Docker Compose plugin (`docker compose version`)
- Ports `80/tcp` and `443/tcp` open in the VM firewall/security group
- A DNS `A` record pointing your domain (e.g., `roadscan.example.com`) to the VM's public IP (or `DOMAIN=localhost` for local self-signed TLS testing)
- Trained & exported ONNX model placed at `models/best.onnx`

## 2. Configure Environment

```bash
git clone <YOUR_REPO_URL> RoadScan
cd RoadScan
cp .env.example .env
```

Edit `.env` for production:

```ini
ROADSCAN_ENV=production
MODEL_PATH=models/best.onnx
MODEL_VERSION=v1.0.0
DOMAIN=roadscan.example.com
ACME_EMAIL=you@example.com
GRAFANA_USER=admin
GRAFANA_PASSWORD=<strong-password>
```

Place your promoted ONNX artifact into `models/best.onnx` (or copy `models/smoke/best.onnx` when verifying deployment).

## 3. Launch with HTTPS Reverse Proxy

```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build
```

In production mode:
- **Public HTTPS (`443` / `80`):** Caddy terminates TLS automatically via Let's Encrypt and routes `/predict`, `/health`, `/model-info`, `/metrics`, and `/docs` to `api:8000` and `/` to `frontend:80`.
- **Loopback-only internal ports (`127.0.0.1`):** `mlflow` (`5000`), `prometheus` (`9090`), and `grafana` (`3001`) bind only to `127.0.0.1` so they are never exposed to the public internet.

## 4. Verify Deployment

```bash
curl -sf https://$DOMAIN/health
curl -sf https://$DOMAIN/model-info
```

To access Grafana or MLflow securely from your workstation, open an SSH tunnel:

```bash
ssh -N -L 3001:127.0.0.1:3001 -L 5000:127.0.0.1:5000 user@your-vm-ip
# Grafana: http://localhost:3001
# MLflow:  http://localhost:5000
```

## 5. Updating the Model Zero-Rebuild

Because `./models` is bind-mounted into the `api` container, promoting a new `best.onnx` only requires replacing `models/best.onnx`, updating `MODEL_VERSION` in `.env`, and recreating `api`:

```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --no-deps api
```
