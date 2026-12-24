# FairShare Backend Service

Backend REST API for **FairShare**: A code-aware contribution analysis platform for student software engineering teams using git activity mining, tree-sitter AST analysis, and graph-based contribution modeling.

---

## Technology Stack

- **Runtime:** Python 3.14
- **Web Framework:** FastAPI (Asynchronous ASGI)
- **ASGI Server:** Uvicorn
- **Database:** PostgreSQL 18.6
- **ORM / Migrations:** SQLAlchemy 2.0 & Alembic
- **Validation:** Pydantic v2
- **Testing:** Pytest

---

## Architecture Overview

```
backend/
├── alembic/                # Alembic database migrations
├── app/
│   ├── api/
│   │   ├── deps.py         # Auth, Role, Team Access & Consent Dependencies
│   │   └── v1/
│   │       ├── router.py   # API v1 Router Aggregator
│   │       └── endpoints/  # Health, Auth, Teams, Scores, Jobs, Identities
│   ├── core/
│   │   ├── config.py       # Pydantic BaseSettings & Environment Variables
│   │   └── security.py     # PBKDF2 Password Hashing, JWT & Fernet Encryption
│   ├── db/
│   │   ├── base.py         # SQLAlchemy Model Registry
│   │   ├── base_class.py   # Declarative Base
│   │   └── session.py      # Engine & SessionLocal Management
│   ├── models/             # SQLAlchemy ORM Models (Team, Git, Analysis, Operational)
│   ├── schemas/            # Pydantic Request/Response DTO Schemas
│   └── services/           # Business Logic (Audit, Consent, Cleanup, Identity, Ingestion)
├── backups/                # Automated and manual database dumps (.dump)
├── logs/                   # Scheduled backup logs and operational logs
├── scripts/                # Operational scripts (seed, backup, export, benchmark)
└── tests/                  # Pytest automated test suite
```

---

## Local Setup & Native Startup (Recommended)

### 1. Environment Configuration

Copy the example environment file and configure local credentials:

```powershell
cp .env.example .env
```

Ensure `.env` contains your PostgreSQL credentials:
```env
ENVIRONMENT=development
DEBUG=True
APP_NAME=FairShare Backend
API_V1_STR=/api/v1
PORT=8000
HOST=0.0.0.0
ALLOWED_ORIGINS="http://localhost:3000,http://127.0.0.1:3000"
DATABASE_URL=postgresql://postgres:<PASSWORD>@localhost:5432/fairshare_db
```

> **Security Note:** Never commit `.env` to version control. It is ignored in `.gitignore`.

### 2. Database Migration

Run Alembic migrations to apply all database tables:

```powershell
alembic upgrade head
```

### 3. Start the Backend Server

Start the application with Uvicorn:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or using Python:

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Health, Readiness & Documentation

- **Root Health Check:** `GET /health` (`http://localhost:8000/health`) — returns HTTP `200` when the process is up.
- **API v1 Health Check:** `GET /api/v1/health` (`http://localhost:8000/api/v1/health`) — returns HTTP `200` when the process is up.
- **Database Readiness Check:** `GET /ready` (`http://localhost:8000/ready`) — executes `SELECT 1` against PostgreSQL; returns HTTP `200` (`connected`) when reachable or HTTP `503` when unavailable.
- **Interactive Docs (Development/Testing only):** `/docs`, `/redoc`, and `/openapi.json` are enabled in development and automatically disabled (`404`) when `ENVIRONMENT=production`.

---

## Production Deployment Guide

### 1. Environment Variables

Copy `backend/.env.example` to `backend/.env` (or inject via your secret manager). Never commit `.env` or real secrets.

| Variable | Development Default | Production Requirement |
|---|---|---|
| `ENVIRONMENT` | `development` | `production` |
| `DEBUG` | `True` | `False` (enforced) |
| `SECRET_KEY` | dev placeholder | Random string >= 32 chars (enforced) |
| `FERNET_KEY` | placeholder | Valid 32-byte URL-safe base64 Fernet key (enforced) |
| `DATABASE_URL` | local placeholder | Non-placeholder `postgresql://...` URL (enforced) |
| `GITHUB_CLIENT_ID` | placeholder | Non-placeholder GitHub OAuth Client ID (enforced) |
| `GITHUB_CLIENT_SECRET` | placeholder | Non-placeholder GitHub OAuth Client Secret (enforced) |
| `GITHUB_WEBHOOK_SECRET` | `""` | Strong random secret for HMAC-SHA256 webhook verification |
| `ENABLE_DEV_TOKEN_ENDPOINT` | `False` | `False` (enforced) |
| `ENABLE_DEV_AUTH_FALLBACK` | `False` | `False` (enforced) |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Explicit HTTPS origin(s); `*` is forbidden (enforced) |
| `ENABLE_DAILY_SYNC` | `False` | `True` or `False` depending on whether scheduler is enabled |
| `DAILY_SYNC_INTERVAL_SECONDS` | `86400` | Integer `>= 1` |
| `DAILY_SYNC_MAX_RETRIES` | `2` | Integer `>= 0` |
| `SCORE_CACHE_TTL_SECONDS` | `3600` | Seconds (`0` disables expiration) |

### 2. Migrations & Startup

1. Install Python 3.14+ and dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run Alembic migrations as a **separate deployment step** before starting the server (migrations are never run automatically on startup):
   ```bash
   python -m alembic upgrade head
   ```
3. Start the FastAPI application with Uvicorn (without `--reload`):
   ```bash
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

### 3. Production Security Checklist

- **HTTPS Termination:** Terminate TLS at a reverse proxy (e.g., Nginx, Caddy, or cloud load balancer) and forward traffic to Uvicorn. In `production`, the backend emits `Strict-Transport-Security: max-age=31536000; includeSubDomains`.
- **Reverse-Proxy Rate Limiting:** Configure rate limiting at the reverse proxy for `/api/v1/auth/*` and `/api/v1/webhooks/github` to protect against brute-force and webhook flood traffic.
- **CORS & Docs:** Only explicit `ALLOWED_ORIGINS` are permitted, and `/docs`, `/redoc`, and `/openapi.json` are disabled in production.
- **Secrets:** Keep `.env` permissions restricted (`chmod 600` on Linux) and never log `SECRET_KEY`, `FERNET_KEY`, `DATABASE_URL`, or `GITHUB_WEBHOOK_SECRET`.

---

## Docker & Containerization (Optional)

> **Note on Docker:** Docker and Docker Compose are **strictly optional**. This machine runs Windows Home with native Python 3.14 and native PostgreSQL 18 installed locally. Docker Desktop is not required.
>
> For containerized environments (CI/CD, Linux deployments), a `docker-compose.yml` is provided at the repository root to launch PostgreSQL:
> ```bash
> docker compose up -d db
> ```

---

## Running Automated Tests

Run the test suite using pytest:

```powershell
pytest
```
