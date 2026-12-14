# Vera AI – Merchant Engagement Assistant

## Overview

Vera AI is a context-aware merchant engagement assistant developed for the Magicpin AI Challenge. It uses merchant, category, customer, and trigger context to generate relevant engagement actions and handle customer replies.

The application is built using Python and FastAPI and exposes HTTP endpoints for context management, engagement decisions, and conversation handling.

## Tech Stack

- **Language:** Python
- **Backend Framework:** FastAPI
- **ASGI Server:** Uvicorn
- **Data Validation:** Pydantic

## Project Structure

```text
vera-ai-bot/
├── bot.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd vera-ai-bot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
uvicorn bot:app --host 0.0.0.0 --port 8080
```

The application will be available at:

```text
http://localhost:8080
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/v1/healthz` | Health check |
| GET | `/v1/metadata` | Application metadata |
| POST | `/v1/context` | Receives and updates context |
| POST | `/v1/tick` | Evaluates available triggers and generates engagement actions |
| POST | `/v1/reply` | Processes customer replies |
| POST | `/v1/teardown` | Optional cleanup endpoint |

## API Documentation

FastAPI provides interactive API documentation at:

```text
http://localhost:8080/docs
```

## Key Features

- Context-aware merchant engagement.
- Category-specific and merchant-specific messaging.
- Context version handling and duplicate request management.
- Trigger expiry handling.
- Customer consent checks before sending engagement messages.
- Conversation state and reply handling.
- Handling of positive intent, delayed responses, hostile replies, and opt-out requests.
- Protection against repetitive automated messaging.

## Deployment

The application can be deployed as a web service using Render or another hosting platform.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
uvicorn bot:app --host 0.0.0.0 --port $PORT
```

## Challenge

Developed as a solution for the Magicpin AI Challenge.

**Project:** Vera AI – Merchant Engagement Assistant

**Developer:** Anudeep Kaur
