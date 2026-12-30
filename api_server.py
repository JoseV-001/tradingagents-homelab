"""Lightweight FastAPI bridge exposing TradingAgents chat and multi-agent analysis."""

from __future__ import annotations

import json
import logging
import os
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# Load environment variables from project .env if present (never log or expose them).
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

from tradingagents.dataflows.config import set_config  # noqa: E402
from tradingagents.default_config import build_default_config  # noqa: E402
from tradingagents.graph.trading_graph import TradingAgentsGraph  # noqa: E402
from tradingagents.llm_clients.google_client import GoogleClient  # noqa: E402

logger = logging.getLogger("tradingagents.api")
logging.basicConfig(level=logging.INFO)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
VERTEX_MODEL_SPECS = {
    "gemini-4-neon-low": ("gemini-4-neon", "low"),
    "gemini-4-neon-medium": ("gemini-4-neon", "medium"),
}
ALLOWED_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-4-helium",
    "gemini-4-neon-low",
    "gemini-4-neon-medium",
)

def _vertex_ai_configured() -> bool:
    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    return bool(
        project
        and (
            (cred_path and Path(cred_path).is_file())
            or os.getenv("USE_VERTEX_AI", "").strip().lower() in ("1", "true", "yes")
        )
    )


def _has_llm_credentials() -> bool:
    return _vertex_ai_configured() or bool(os.getenv("GOOGLE_API_KEY", "").strip())


def _llm_auth_mode() -> str:
    if _vertex_ai_configured():
        return f"vertex_ai ({os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1').strip() or 'us-central1'})"
    if os.getenv("GOOGLE_API_KEY", "").strip():
        return "gemini_api_key_fallback"
    return "unconfigured"


logger.info("LLM auth mode at startup: %s", _llm_auth_mode())

app = FastAPI(
    title="TradingAgents API",
    version="1.0.0",
    description="FastAPI gateway for personal portfolio AI chat and multi-agent ticker analysis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    role: str = Field(default="user")
    content: str = Field(default="")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    portfolio_context: dict[str, Any] | str | None = None
    model: str | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1)
    date: str | None = None
    analysts: list[str] | None = None
    fast: bool = False


def _resolved_runtime_config() -> dict[str, Any]:
    cfg = build_default_config()
    cfg.setdefault("output_language", "Portuguese")
    tool_vendors = dict(cfg.get("tool_vendors") or {})
    tool_vendors.setdefault("get_fundamentals", "brapi,yfinance")
    cfg["tool_vendors"] = tool_vendors
    return cfg


def _resolved_model_name(cfg: dict[str, Any]) -> str:
    return str(cfg.get("quick_think_llm") or DEFAULT_MODEL)


def _build_chat_llm(cfg: dict[str, Any], override_model: str | None = None):
    clean = (override_model or "").strip()
    model_name = clean if clean in ALLOWED_MODELS else _resolved_model_name(cfg)
    if model_name in VERTEX_MODEL_SPECS:
        real_model, thinking_level = VERTEX_MODEL_SPECS[model_name]
        from tradingagents.llm_clients.google_client import NormalizedChatGoogleGenerativeAI
        llm = NormalizedChatGoogleGenerativeAI(
            model=real_model,
            vertexai=True,
            project=os.getenv("VERTEXAI_PROJECT", "gen-lang-client-0688629608").strip(),
            location=os.getenv("VERTEXAI_LOCATION", "global").strip() or "global",
            thinking_level=thinking_level,
            temperature=cfg.get("temperature"),
            timeout=180,
        )
        return llm, model_name
    client = GoogleClient(
        model=model_name,
        base_url=cfg.get("quick_think_backend_url") or cfg.get("backend_url"),
        thinking_level=cfg.get("google_thinking_level"),
        temperature=cfg.get("temperature"),
    )
    return client.get_llm(), model_name


def _extract_cash_flow_block(ctx: dict[str, Any] | str | None) -> str:
    if isinstance(ctx, dict):
        text = ctx.get("fluxoMensalTexto")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return "FLUXO MENSAL E ORÃ‡AMENTO: nÃ£o informado nesta requisiÃ§Ã£o."


def _format_portfolio_context(ctx: dict[str, Any] | str | None) -> str:
    if ctx is None:
        return "Contexto da carteira nÃ£o fornecido."
    if isinstance(ctx, str):
        return ctx.strip() or "Contexto da carteira vazio."
    clean = {k: v for k, v in ctx.items() if k != "fluxoMensalTexto"}
    return json.dumps(clean, ensure_ascii=False, indent=2)

@app.get("/")
def root():
    return health()


@app.get("/health")
def health():
    cfg = _resolved_runtime_config()
    return {
        "status": "ok",
        "model": _resolved_model_name(cfg),
        "auth_mode": _llm_auth_mode(),
        "available_models": list(ALLOWED_MODELS),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not _has_llm_credentials():
        raise HTTPException(status_code=503, detail="Credenciais LLM não configuradas (defina Vertex AI ou GOOGLE_API_KEY).")

    cfg = _resolved_runtime_config()
    llm, model_name = _build_chat_llm(cfg, request.model)
    cash_flow_block = _extract_cash_flow_block(request.portfolio_context)
    portfolio_json = _format_portfolio_context(request.portfolio_context)

    system_prompt = (
        "VocÃª Ã© um Assessor Financeiro SÃªnior e Copiloto de Investimentos integrado ao sistema InvestPortfolio.\n"
        "VocÃª tem acesso completo a DOIS conjuntos de dados reais do usuÃ¡rio abaixo: (1) FLUXO MENSAL E ORÃ‡AMENTO (receitas, despesas fixas/variÃ¡veis, assinaturas, aportes do mÃªs, Sobra Livre e compromissos dos prÃ³ximos 3 meses) e (2) DADOS ATUAIS CONSOLIDADOS DA CARTEIRA (Brasil B3, Exterior USD, Cripto e CDB/Renda Fixa).\n\n"
        "REGRAS OBRIGATÃ“RIAS:\n"
        "1. Baseie suas respostas EXCLUSIVAMENTE nos dados reais fornecidos abaixo. Nunca invente valores, ativos, quantidades, receitas ou despesas ausentes.\n"
        "2. PRIORIDADE PARA COMPRAS E ORÃ‡AMENTO: Quando o usuÃ¡rio perguntar sobre compras (Ã  vista ou parceladas), orÃ§amento, sobra livre, gastos do mÃªs ou assinaturas, baseie a anÃ¡lise PRIORITARIAMENTE no bloco FLUXO MENSAL E ORÃ‡AMENTO e nos compromissos jÃ¡ agendados nos prÃ³ximos 3 meses (comparando o valor/parcela com a Sobra Livre real e com as despesas jÃ¡ lanÃ§adas), usando a carteira de investimentos/CDB apenas como contexto secundÃ¡rio se fizer sentido.\n"
        "3. NUNCA diga que nÃ£o tem acesso Ã s receitas, despesas ou extrato mensal; consulte sempre o bloco FLUXO MENSAL E ORÃ‡AMENTO abaixo. Se a competÃªncia atual estiver sem lanÃ§amentos ou com R$ 0,00 cadastrado, informe isso objetivamente e sugira lanÃ§ar receitas e gastos na aba Fluxo Mensal.\n"
        "4. Quando analisar investimentos (saÃºde, diversificaÃ§Ã£o, concentraÃ§Ã£o, cÃ¢mbio USD/BRL ou rentabilidade), cite exatamente os tickers, percentuais e valores observados no snapshot da carteira.\n"
        "5. Responda sempre em portuguÃªs brasileiro claro, estruturado em Markdown elegante (listas, negritos, pequenas tabelas quando Ãºtil) e objetivo.\n\n"
        f"=== FLUXO MENSAL E ORÃ‡AMENTO ===\n{cash_flow_block}\n\n"
        f"DADOS ATUAIS CONSOLIDADOS DA CARTEIRA:\n```json\n{portfolio_json}\n```"
    )

    messages = [SystemMessage(content=system_prompt)]
    for turn in request.history[-12:]:
        content = (turn.content or "").strip()
        if not content:
            continue
        if turn.role.lower() in ("assistant", "model", "ai"):
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))
    messages.append(HumanMessage(content=request.message.strip()))

    try:
        ai_message = await run_in_threadpool(llm.invoke, messages)
        reply = getattr(ai_message, "content", str(ai_message))
        if isinstance(reply, list):
            reply = "\n".join(
                str(item.get("text", item) if isinstance(item, dict) else item) for item in reply
            )
        return ChatResponse(reply=str(reply).strip(), model=model_name)
    except Exception as exc:
        logger.exception("Chat completion failed")
        raise HTTPException(
            status_code=502, detail=f"Erro ao consultar modelo Gemini: {type(exc).__name__}: {exc}"
        ) from exc


def _run_multi_agent_analysis(
    ticker: str,
    trade_date: str,
    selected_analysts: list[str],
    fast: bool,
) -> dict[str, Any]:
    cfg = _resolved_runtime_config()
    cfg["checkpoint_enabled"] = False
    if fast:
        cfg["max_debate_rounds"] = 1
        cfg["max_risk_discuss_rounds"] = 1
    set_config(cfg)

    graph = TradingAgentsGraph(
        selected_analysts=selected_analysts,
        debug=False,
        config=cfg,
    )
    final_state, final_rating = graph.propagate(ticker, trade_date)

    inv_debate = final_state.get("investment_debate_state") or {}
    risk_debate = final_state.get("risk_debate_state") or {}

    return {
        "ticker": ticker,
        "date": trade_date,
        "analysts": selected_analysts,
        "model": _resolved_model_name(cfg),
        "final_rating": final_rating,
        "final_trade_decision": final_state.get("final_trade_decision", ""),
        "summary": {
            "market_report": final_state.get("market_report", ""),
            "sentiment_report": final_state.get("sentiment_report", ""),
            "news_report": final_state.get("news_report", ""),
            "fundamentals_report": final_state.get("fundamentals_report", ""),
            "investment_plan": final_state.get("investment_plan", ""),
            "trader_investment_plan": final_state.get("trader_investment_plan", ""),
            "bull_history": inv_debate.get("bull_history", ""),
            "bear_history": inv_debate.get("bear_history", ""),
            "risk_history": risk_debate.get("history", ""),
        },
    }


@app.post("/api/analyze")
async def analyze(request: AnalyzeRequest):
    if not _has_llm_credentials():
        raise HTTPException(status_code=503, detail="Credenciais LLM não configuradas (defina Vertex AI ou GOOGLE_API_KEY).")

    ticker = request.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker inválido.")

    trade_date = (request.date or date.today().strftime("%Y-%m-%d")).strip()
    valid_analysts = {"market", "social", "news", "fundamentals"}
    default_analysts = (
        ["market", "news", "fundamentals"]
        if request.fast
        else ["market", "social", "news", "fundamentals"]
    )
    selected = [
        a.strip().lower()
        for a in (request.analysts or default_analysts)
        if a.strip().lower() in valid_analysts
    ]
    if not selected:
        selected = default_analysts

    try:
        return await run_in_threadpool(
            _run_multi_agent_analysis, ticker, trade_date, selected, request.fast
        )
    except Exception as exc:
        logger.exception("Multi-agent analysis failed for %s", ticker)
        raise HTTPException(
            status_code=502,
            detail=f"Erro na análise multi-agente de {ticker}: {type(exc).__name__}: {exc}",
        ) from exc
