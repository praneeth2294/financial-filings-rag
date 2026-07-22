"""
main.py — the query service: a small web UI + JSON API over the RAG pipeline.

This is where you actually ASK QUESTIONS and SEE RESULTS.

  Web UI : http://localhost:8000
  API    : POST http://localhost:8000/api/ask   {"question": "..."}
  Health : GET  http://localhost:8000/health

Models load ONCE at startup (embedder, BM25, reranker, LLM) instead of per request — that is
why the CLI feels slow on first use but the server is fast after warm-up.

Run:  uv run uvicorn api.main:app --port 8000
"""

import logging
import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from api.cache import cache  # noqa: E402
from auth import users as auth_users  # noqa: E402
from conversation import store as convo  # noqa: E402
from conversation.rewrite import rewrite_if_needed  # noqa: E402
from config import (DEVICE, EMBED_MODEL, LLM_MODEL, RATE_LIMIT_REQUESTS,  # noqa: E402
                    RATE_LIMIT_WINDOW_S, REQUIRE_AUTH, SEMANTIC_CACHE_ENABLED, TOP_K)
from generation.answer import answer as generate_answer  # noqa: E402
from generation.answer import answer_general  # noqa: E402
from generation.llm import active_backend  # noqa: E402
from conversation.meta import answer_about_conversation  # noqa: E402
from generation.router import (CONVERSATION, GENERAL, SYSTEM,  # noqa: E402
                               route, system_answer)
from ingestion.embed.embedder import embed_query  # noqa: E402
from ingestion.index import qdrant_store  # noqa: E402
from observability import feedback as fb  # noqa: E402
from observability import metrics as om  # noqa: E402
from observability import trace as tr  # noqa: E402
from retrieval.query_filters import extract_filters  # noqa: E402
from retrieval.search import retrieve  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s | %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once at startup so the first real question isn't slow.
    log.info("warming up models ...")
    retrieve("warm up query", k=1)
    log.info("ready: embed=%s llm=%s device=%s", EMBED_MODEL, LLM_MODEL, DEVICE)
    yield


app = FastAPI(title="Financial Filings RAG", lifespan=lifespan)

# --- simple in-process rate limiter (per client IP, sliding window) ---
_requests: dict[str, deque] = defaultdict(deque)


def _rate_limited(client: str) -> bool:
    now = time.time()
    q = _requests[client]
    while q and now - q[0] > RATE_LIMIT_WINDOW_S:
        q.popleft()
    if len(q) >= RATE_LIMIT_REQUESTS:
        return True
    q.append(now)
    return False


class Ask(BaseModel):
    question: str
    top_k: int = TOP_K
    session_id: str | None = None      # conversation thread; enables follow-up questions


def _current_user(request: Request) -> dict | None:
    """Resolve the caller from the Authorization: Bearer <api-key> header."""
    header = request.headers.get("authorization", "")
    key = header[7:].strip() if header.lower().startswith("bearer ") else None
    return auth_users.authenticate(key)


@app.get("/health")
def health() -> dict:
    try:
        n = qdrant_store.count()
        status = "ok"
    except Exception as exc:                     # vector store unreachable
        n, status = None, f"degraded: {exc}"
    return {"status": status, "device": DEVICE, "llm": LLM_MODEL,
            "llm_backend": active_backend(),
            "chunks_indexed": n, "cache": cache.stats()}


@app.post("/api/ask")
def api_ask(req: Ask, request: Request) -> dict:
    client = request.client.host if request.client else "unknown"
    if _rate_limited(client):
        return JSONResponse(status_code=429, content={
            "error": "rate limit exceeded",
            "detail": f"max {RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW_S}s"})

    # --- AUTHENTICATION + PERMISSION SCOPE -------------------------------------------
    user = _current_user(request)
    if REQUIRE_AUTH and not user:
        return JSONResponse(status_code=401, content={
            "error": "unauthorized", "detail": "send 'Authorization: Bearer <api-key>'"})
    allowed = auth_users.allowed_companies(user) if user else None
    scope = auth_users.scope_key(user) if user else "all"

    question = req.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"error": "question is required"})

    t0 = time.time()
    try:
        corpus_version = str(qdrant_store.count())
    except Exception as exc:                     # nothing to answer from
        log.error("vector store unavailable: %s", exc)
        return JSONResponse(status_code=503, content={
            "error": "search backend unavailable", "detail": str(exc)})

    # --- CONVERSATION: turn a follow-up into a standalone question BEFORE retrieval ---
    resolved_q, rewritten = rewrite_if_needed(question, req.session_id)

    # --- SEMANTIC CACHE ---------------------------------------------------------------
    # Key includes corpus version AND the permission scope: two users may be entitled to
    # different answers to the same question, so a question-only key would leak.
    cache_version = f"{corpus_version}|{scope}"
    qvec = None
    if SEMANTIC_CACHE_ENABLED:
        qvec = embed_query(resolved_q)
        cached = cache.get(qvec, cache_version)
        if cached:
            log.info("cache HIT (sim=%s) user=%s | %s", cached.get("cache_similarity"),
                     (user or {}).get("user_id"), resolved_q[:60])
            if req.session_id:
                convo.add_turn(req.session_id, (user or {}).get("user_id"),
                               question, cached["answer"])
            return {**cached, "cached": True,
                    "timing": {"total_s": round(time.time() - t0, 3)}}

    # --- ROUTE: grounded RAG, or general knowledge for clearly non-financial questions --
    mode = route(resolved_q)

    try:
        if mode == CONVERSATION:
            # About THIS chat -> answered from the session log, never from the filings.
            t_ret, chunks, filters = 0.0, [], {}
            t_g = time.time()
            result = {"answer": answer_about_conversation(resolved_q, req.session_id),
                      "citations": [], "chunks": [], "mode": CONVERSATION,
                      "injection_incidents": []}
            t_gen = time.time() - t_g
        elif mode == SYSTEM:
            # Server-known facts (date/time): no retrieval, no model guessing.
            t_ret, chunks, filters = 0.0, [], {}
            t_g = time.time()
            result = {"answer": system_answer(resolved_q), "citations": [], "chunks": [],
                      "mode": SYSTEM, "injection_incidents": []}
            t_gen = time.time() - t_g
        elif mode == GENERAL:
            t_ret, chunks = 0.0, []
            filters = {}
            t_g = time.time()
            result = answer_general(resolved_q)
            t_gen = time.time() - t_g
        else:
            filters = extract_filters(resolved_q)
            t_r = time.time()
            chunks = retrieve(resolved_q, k=req.top_k, allowed_companies=allowed)
            t_ret = time.time() - t_r

            t_g = time.time()
            result = generate_answer(resolved_q, chunks, k=req.top_k)
            t_gen = time.time() - t_g
    except Exception as exc:
        log.exception("answer failed")
        return JSONResponse(status_code=500, content={
            "error": "could not answer", "detail": str(exc)})

    trace_id = tr.new_trace_id()
    timings = {"retrieval_s": round(t_ret, 2), "generation_s": round(t_gen, 2),
               "total_s": round(time.time() - t0, 2)}
    payload = {
        "trace_id": trace_id,
        "question": question,
        "resolved_question": resolved_q if rewritten else None,
        "mode": mode,
        "user": (user or {}).get("user_id"),
        "scope": scope,
        "session_id": req.session_id,
        "answer": result["answer"],
        "filters": filters,
        "refused": result.get("refused"),
        "injection_incidents": result.get("injection_incidents", []),
        "sources": [
            {"doc_id": c.get("doc_id"),
             "page": c.get("printed_page") or c.get("pdf_page"),
             "company": c.get("company_name"),
             "fiscal_year": c.get("fiscal_year"),
             "text": " ".join(c.get("text", "").split())[:400]}
            for c in result.get("chunks", [])
        ],
        "timing": timings,
    }
    log.info("answered mode=%s user=%s in %.2fs trace=%s | %s",
             mode, (user or {}).get("user_id"), timings["total_s"], trace_id, resolved_q[:60])

    trace = tr.build(trace_id, resolved_q, filters=filters,
                     chunks=result.get("chunks", []), answer=result["answer"],
                     timings=timings, cached=False, refused=result.get("refused"),
                     injection_incidents=result.get("injection_incidents", []),
                     top_k=req.top_k)
    trace["mode"] = mode
    trace["usage"] = result.get("usage")          # token accounting -> cost model
    tr.record(trace)

    if req.session_id:
        convo.add_turn(req.session_id, (user or {}).get("user_id"), question, result["answer"])

    if SEMANTIC_CACHE_ENABLED and qvec is not None and not result.get("refused"):
        cache.put(qvec, cache_version, payload)
    return {**payload, "cached": False}


class ClearSession(BaseModel):
    session_id: str


@app.post("/api/session/clear")
def api_session_clear(req: ClearSession) -> dict:
    return {"ok": True, "deleted_turns": convo.clear(req.session_id)}


@app.get("/api/session/{session_id}")
def api_session(session_id: str) -> dict:
    return {"session_id": session_id, "turns": convo.history(session_id)}


class Feedback(BaseModel):
    trace_id: str
    question: str
    answer: str
    rating: str          # "up" | "down"
    comment: str | None = None


@app.post("/api/feedback")
def api_feedback(req: Feedback) -> dict:
    """Capture thumbs up/down. Thumbs-down feeds the golden-set flywheel."""
    if req.rating not in ("up", "down"):
        return JSONResponse(status_code=400,
                            content={"error": "rating must be 'up' or 'down'"})
    fb.record(req.trace_id, req.question, req.answer, req.rating, req.comment)
    log.info("feedback %s for trace=%s", req.rating, req.trace_id)
    return {"ok": True, "stats": fb.stats()}


@app.get("/api/metrics")
def api_metrics() -> dict:
    """Aggregate latency / token / routing metrics computed from request traces."""
    return om.summarize()


@app.get("/api/traces")
def api_traces(limit: int = 20) -> dict:
    """Recent request traces — what was retrieved, in what order, and how long it took."""
    return {"traces": tr.read_recent(limit)}


@app.get("/api/stats")
def stats() -> dict:
    return {"cache": cache.stats(),
            "feedback": fb.stats(),
            "rate_limit": {"requests": RATE_LIMIT_REQUESTS, "window_s": RATE_LIMIT_WINDOW_S}}


# The UI lives in api/index.html — kept out of Python so the JS needs no escaping.
INDEX_PATH = Path(__file__).resolve().parent / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_PATH.read_text(encoding="utf-8")
