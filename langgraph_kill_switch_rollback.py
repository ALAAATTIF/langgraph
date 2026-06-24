"""
langgraph_kill_switch_rollback.py
Projet   : Dashboard Supervision Agent IA — SAV Automobile
Version  : v1.0.0
Auteur   : ABA Technologie — Juin 2026

Fonctionnalités de sécurité implémentées :
  ▶ KILL-SWITCH  : arrêt immédiat de l'agent via variable d'env ou fichier flag
  ▶ ROLLBACK     : rechargement de la configuration d'une version antérieure (v0.9.0)
  ▶ CIRCUIT-BREAKER : compteur d'erreurs → bascule auto sur DLQ si seuil atteint

Architecture du graphe avec Kill-Switch :
  ChatInput
    → kill_switch_check (PRIORITAIRE — vérifié en PREMIER)
        ├── KILL_SWITCH_ACTIVE → dlq_kill_switch (quarantaine totale)
        └── OK → agent_principal
                    → smart_router
                         ├── en_stock / normal → chat_output
                         ├── anomalie          → alerte_slack
                         └── failure           → dlq_failure
"""
import os
import json
import time
import operator
import requests
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────
# CONFIGURATION & CHEMINS
# ─────────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY", "YOUR_GOOGLE_API_KEY_HERE")
DLQ_ENDPOINT     = os.getenv("DLQ_ENDPOINT", "https://webhook.site/votre-url")
SLACK_WEBHOOK    = os.getenv("SLACK_WEBHOOK", "https://hooks.slack.com/votre-webhook")
AGENT_VERSION    = os.getenv("AGENT_VERSION", "v1.0.0")
FALLBACK_VERSION = "v0.9.0"

# Fichier flag pour le Kill-Switch (alternative à la variable d'env)
KILL_SWITCH_FILE = Path("/tmp/AGENT_KILL_SWITCH.flag")
CONFIG_DIR       = Path("configs")
CONFIG_DIR.mkdir(exist_ok=True)

# Circuit-breaker
ERROR_THRESHOLD  = 3       # Nombre d'erreurs avant bascule auto
error_counter    = 0
circuit_open     = False

FAILURE_MARKER   = "AGENT_FAILURE_DETECTED"


# ─────────────────────────────────────────────────────────────────────────
# CONFIGURATIONS VERSIONNÉES (v1.0.0 et v0.9.0 fallback)
# ─────────────────────────────────────────────────────────────────────────
CONFIGS = {
    "v1.0.0": {
        "version":          "v1.0.0",
        "model":            "gemini-2.5-flash",
        "temperature":      0.1,
        "seuil_alerte":     5,
        "seuil_tokens_latence": 2000,
        "seuil_tokens_cout":    3000,
        "max_retries":      3,
        "timeout_sec":      15,
        "system_prompt":    (
            "You are an expert SAV automobile assistant. "
            "Answer clearly and accurately. "
            "Include urgency level, recommended actions, and expected delays."
        ),
        "deployed_at": "2026-06-23T10:00:00Z",
        "changelog":   "Version production — observabilité complète + 3 alertes Slack",
    },
    "v0.9.0": {
        "version":          "v0.9.0",
        "model":            "gemini-2.5-flash",
        "temperature":      0.2,
        "seuil_alerte":     10,
        "seuil_tokens_latence": 3000,
        "seuil_tokens_cout":    5000,
        "max_retries":      2,
        "timeout_sec":      10,
        "system_prompt":    (
            "You are a SAV automobile assistant. "
            "Answer the user question concisely."
        ),
        "deployed_at": "2026-06-15T08:00:00Z",
        "changelog":   "Version stable précédente — seuils alertes plus souples",
    }
}

# Sauvegarder les configs sur disque
for ver, cfg in CONFIGS.items():
    path = CONFIG_DIR / f"agent_config_{ver}.json"
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

log.info(f"Configurations v1.0.0 et v0.9.0 sauvegardées dans {CONFIG_DIR}/")


# ─────────────────────────────────────────────────────────────────────────
# KILL-SWITCH HELPERS
# ─────────────────────────────────────────────────────────────────────────

def is_kill_switch_active() -> bool:
    """Vérifie le Kill-Switch via variable d'env OU fichier flag.
    Deux mécanismes pour garantir l'arrêt même si l'env est figé.
    """
    # Mécanisme 1 : variable d'environnement
    env_switch = os.getenv("AGENT_KILL_SWITCH", "false").strip().lower()
    if env_switch in ("true", "1", "yes"):
        log.warning("⛔ KILL-SWITCH ACTIF (variable d'env AGENT_KILL_SWITCH=true)")
        return True
    # Mécanisme 2 : fichier flag sur disque
    if KILL_SWITCH_FILE.exists():
        log.warning(f"⛔ KILL-SWITCH ACTIF (fichier flag détecté : {KILL_SWITCH_FILE})")
        return True
    return False


def activate_kill_switch(reason: str = "Manuel") -> None:
    """Active le Kill-Switch en créant le fichier flag."""
    KILL_SWITCH_FILE.write_text(
        json.dumps({
            "activated_at": datetime.now(timezone.utc).isoformat(),
            "reason":       reason,
            "version":      AGENT_VERSION,
        }, indent=2)
    )
    log.warning(f"⛔ Kill-Switch ACTIVÉ — Raison : {reason}")


def deactivate_kill_switch() -> None:
    """Désactive le Kill-Switch en supprimant le fichier flag."""
    if KILL_SWITCH_FILE.exists():
        KILL_SWITCH_FILE.unlink()
    log.info("✅ Kill-Switch DÉSACTIVÉ — Agent opérationnel")


# ─────────────────────────────────────────────────────────────────────────
# ROLLBACK HELPERS
# ─────────────────────────────────────────────────────────────────────────

def load_config(version: str = AGENT_VERSION) -> dict:
    """Charge la configuration d'une version donnée."""
    if version in CONFIGS:
        cfg = CONFIGS[version]
        log.info(f"🔧 Configuration chargée : {version} (modèle: {cfg['model']})")
        return cfg
    # Fallback disque
    path = CONFIG_DIR / f"agent_config_{version}.json"
    if path.exists():
        cfg = json.loads(path.read_text())
        log.info(f"🔧 Configuration chargée depuis disque : {version}")
        return cfg
    raise FileNotFoundError(f"Configuration introuvable : {version}")


def rollback(target_version: str = FALLBACK_VERSION) -> dict:
    """Effectue un rollback vers une version antérieure.

    Étapes :
    1. Charge la config cible
    2. Met à jour AGENT_VERSION dans l'env
    3. Réinitialise le circuit-breaker
    4. Logge l'événement

    Returns:
        La configuration de la version cible.
    """
    global error_counter, circuit_open

    log.warning(f"🔄 ROLLBACK DÉCLENCHÉ : {AGENT_VERSION} → {target_version}")

    try:
        cfg = load_config(target_version)
    except FileNotFoundError:
        log.error(f"❌ Rollback impossible — version {target_version} introuvable")
        raise

    # Réinitialiser le circuit-breaker
    error_counter = 0
    circuit_open  = False
    os.environ["AGENT_VERSION"] = target_version

    rollback_event = {
        "event":           "ROLLBACK",
        "from_version":    AGENT_VERSION,
        "to_version":      target_version,
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "config_applied":  cfg,
    }
    log.warning(f"✅ Rollback effectué : {json.dumps(rollback_event, indent=2)}")

    # Notification Slack si disponible
    try:
        requests.post(SLACK_WEBHOOK, json={
            "text": (
                f"🔄 *ROLLBACK EFFECTUÉ*\n"
                f"*De :* {AGENT_VERSION} → *Vers :* {target_version}\n"
                f"*Heure :* {rollback_event['timestamp']}\n"
                f"*Modèle actif :* {cfg['model']}"
            )
        }, timeout=5)
    except Exception:
        pass

    return cfg


# ─────────────────────────────────────────────────────────────────────────
# CIRCUIT-BREAKER HELPER
# ─────────────────────────────────────────────────────────────────────────

def record_error() -> bool:
    """Enregistre une erreur et ouvre le circuit si seuil atteint.
    Returns: True si le circuit vient de s'ouvrir.
    """
    global error_counter, circuit_open
    error_counter += 1
    log.warning(f"⚠️  Erreur #{error_counter}/{ERROR_THRESHOLD}")
    if error_counter >= ERROR_THRESHOLD and not circuit_open:
        circuit_open = True
        log.error(f"🔴 CIRCUIT OUVERT — {error_counter} erreurs consécutives")
        activate_kill_switch(f"Circuit-breaker déclenché après {error_counter} erreurs")
        return True
    return False


def reset_error_counter() -> None:
    """Réinitialise le compteur d'erreurs après un succès."""
    global error_counter, circuit_open
    error_counter = 0
    circuit_open  = False


# ─────────────────────────────────────────────────────────────────────────
# LLM & OUTILS (chargés depuis la config active)
# ─────────────────────────────────────────────────────────────────────────

active_cfg = load_config(AGENT_VERSION)

llm = ChatGoogleGenerativeAI(
    model=active_cfg["model"],
    google_api_key=GOOGLE_API_KEY,
    temperature=active_cfg["temperature"],
)

@tool
def check_sav_info(query: str) -> str:
    """Recherche des informations SAV automobile.
    Args:
        query: Question technique ou demande de diagnostic.
    Returns:
        Réponse structurée avec urgence, actions et délais.
    """
    # Simulation d'un appel API SAV
    return f"Réponse SAV pour : {query} — Niveau urgence : MOYEN — Délai estimé : 48h."


tools         = [check_sav_info]
tool_executor = ToolNode(tools)
llm_with_tools = llm.bind_tools(tools)


# ─────────────────────────────────────────────────────────────────────────
# ÉTAT DU GRAPHE
# ─────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:        Annotated[list[BaseMessage], operator.add]
    original_input:  str
    agent_response:  str
    correlation_id:  str
    estimated_tokens: int
    status:          str          # success / error / partial
    route:           str          # ok / anomalie / kill_switch / dlq
    anomalie_type:   str
    score_anomalie:  int
    kill_switch_hit: bool
    rollback_done:   bool
    version:         str


# ─────────────────────────────────────────────────────────────────────────
# NŒUDS DU GRAPHE
# ─────────────────────────────────────────────────────────────────────────

def kill_switch_check_node(state: AgentState) -> AgentState:
    """NŒUD PRIORITAIRE — Vérifie le Kill-Switch avant toute exécution."""
    if is_kill_switch_active():
        log.error("⛔ REQUÊTE BLOQUÉE PAR LE KILL-SWITCH")
        return {
            "route":           "kill_switch",
            "kill_switch_hit": True,
            "status":          "KILL_SWITCH_ACTIVE",
        }
    if circuit_open:
        log.error("🔴 CIRCUIT OUVERT — Requête rejetée")
        return {
            "route":           "kill_switch",
            "kill_switch_hit": True,
            "status":          "CIRCUIT_BREAKER_OPEN",
        }
    return {"route": "ok", "kill_switch_hit": False, "version": AGENT_VERSION}


def agent_node(state: AgentState) -> AgentState:
    """Agent principal SAV — traite la requête utilisateur."""
    import uuid
    correlation_id = str(uuid.uuid4())
    start          = time.time()

    system = active_cfg["system_prompt"]
    messages = [HumanMessage(content=system + "\n\n" + state["original_input"])]

    try:
        response       = llm_with_tools.invoke(messages)
        elapsed        = time.time() - start
        estimated_tok  = int(len(state["original_input"].split()) * 1.3 +
                             len((response.content or "").split()) * 1.3)
        reset_error_counter()
        return {
            "messages":        [response],
            "agent_response":  response.content or "",
            "correlation_id":  correlation_id,
            "estimated_tokens": estimated_tok,
            "status":          "success",
        }
    except Exception as e:
        log.error(f"❌ Erreur agent : {e}")
        circuit_tripped = record_error()
        return {
            "agent_response":  f"{FAILURE_MARKER}: {str(e)}",
            "correlation_id":  correlation_id,
            "estimated_tokens": 0,
            "status":          "error",
        }


def smart_router_node(state: AgentState) -> AgentState:
    """Smart Router — analyse les métriques et détermine le chemin."""
    tok    = state.get("estimated_tokens", 0)
    status = state.get("status", "success")
    resp   = state.get("agent_response", "")

    if FAILURE_MARKER in resp or status == "error":
        score, anom_type = 40, "erreur"
    elif tok > active_cfg["seuil_tokens_cout"]:
        score, anom_type = 60, "cout_eleve"
    elif tok > active_cfg["seuil_tokens_latence"]:
        score, anom_type = 30, "latence"
    else:
        score, anom_type = 0, "aucune"

    route = "anomalie" if score > 0 else "ok"
    log.info(f"🔀 Smart Router → route={route} | score={score} | type={anom_type}")
    return {
        "route":          route,
        "score_anomalie": score,
        "anomalie_type":  anom_type,
    }


def chat_output_node(state: AgentState) -> AgentState:
    """ChatOutput — réponse normale au client."""
    log.info(f"✅ Réponse OK — {state.get('correlation_id','?')}")
    print(f"\n✅ RÉPONSE AGENT (v{state.get('version','?')}) :\n"
          f"{state.get('agent_response','')}\n"
          f"[Tokens: {state.get('estimated_tokens',0)} | "
          f"CID: {state.get('correlation_id','?')}]\n")
    return {}


def alerte_anomalie_node(state: AgentState) -> AgentState:
    """Alerte Slack selon le type d'anomalie détectée."""
    anom = state.get("anomalie_type", "erreur")
    icons = {"erreur": "🚨", "latence": "⏱️", "cout_eleve": "💰"}
    icon  = icons.get(anom, "⚠️")

    payload = {
        "text": (
            f"{icon} *ANOMALIE DÉTECTÉE — Agent SAV v{state.get('version','?')}*\n"
            f"*Correlation ID :* `{state.get('correlation_id','?')}`\n"
            f"*Type :* {anom.upper()}\n"
            f"*Score :* {state.get('score_anomalie',0)}/100\n"
            f"*Tokens :* {state.get('estimated_tokens',0)}\n"
            f"*Status :* {state.get('status','?')}\n"
            f"*Requête :* {state.get('original_input','')[:100]}"
        )
    }
    try:
        requests.post(SLACK_WEBHOOK, json=payload, timeout=5)
        log.warning(f"🔔 Alerte Slack envoyée — type={anom}")
    except Exception as e:
        log.error(f"Slack error : {e}")
    return {}


def dlq_failure_node(state: AgentState) -> AgentState:
    """DLQ — met en quarantaine les exécutions en erreur."""
    payload = {
        "type":            "AGENT_FAILURE",
        "correlation_id":  state.get("correlation_id", "?"),
        "original_input":  state.get("original_input", ""),
        "error_detail":    state.get("agent_response", ""),
        "status":          "FAILED_ROUTED_TO_DLQ",
        "version":         state.get("version", "?"),
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    }
    try:
        requests.post(DLQ_ENDPOINT, json=payload, timeout=5)
        log.error(f"🔴 DLQ : requête mise en quarantaine — {state.get('correlation_id','?')}")
    except Exception as e:
        log.error(f"DLQ error : {e}")
    return {}


def kill_switch_dlq_node(state: AgentState) -> AgentState:
    """Kill-Switch DLQ — toutes les requêtes sont bloquées et journalisées."""
    log.error(f"⛔ KILL-SWITCH DLQ — Requête rejetée : {state.get('original_input','')[:80]}")
    payload = {
        "type":           "KILL_SWITCH_REJECTION",
        "original_input": state.get("original_input", ""),
        "status":         state.get("status", "KILL_SWITCH_ACTIVE"),
        "version":        AGENT_VERSION,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
    }
    try:
        requests.post(DLQ_ENDPOINT, json=payload, timeout=5)
    except Exception:
        pass
    print(f"\n⛔ REQUÊTE REJETÉE PAR LE KILL-SWITCH\n"
          f"Raison : {state.get('status','?')}\n"
          f"Requête : {state.get('original_input','')[:100]}\n"
          f"→ Journalisée dans la DLQ.\n")
    return {}


# ─────────────────────────────────────────────────────────────────────────
# FONCTIONS DE ROUTAGE CONDITIONNEL
# ─────────────────────────────────────────────────────────────────────────

def after_kill_switch_check(state: AgentState) -> str:
    """Routage : si Kill-Switch actif → dlq_kill_switch, sinon → agent."""
    return "dlq_kill_switch" if state.get("kill_switch_hit") else "agent"


def after_smart_router(state: AgentState) -> str:
    """Routage : ok → chat_output, anomalie → alerte, error → dlq."""
    route = state.get("route", "ok")
    if route == "ok":
        return "chat_output"
    status = state.get("status", "success")
    if status == "error":
        return "dlq_failure"
    return "alerte_anomalie"


# ─────────────────────────────────────────────────────────────────────────
# CONSTRUCTION DU GRAPHE
# ─────────────────────────────────────────────────────────────────────────

graph = StateGraph(AgentState)

graph.add_node("kill_switch_check", kill_switch_check_node)
graph.add_node("agent",             agent_node)
graph.add_node("tools",             tool_executor)
graph.add_node("smart_router",      smart_router_node)
graph.add_node("chat_output",       chat_output_node)
graph.add_node("alerte_anomalie",   alerte_anomalie_node)
graph.add_node("dlq_failure",       dlq_failure_node)
graph.add_node("dlq_kill_switch",   kill_switch_dlq_node)

graph.set_entry_point("kill_switch_check")

graph.add_conditional_edges("kill_switch_check", after_kill_switch_check, {
    "agent":         "agent",
    "dlq_kill_switch": "dlq_kill_switch",
})

def agent_to_next(state: AgentState) -> str:
    last = state["messages"][-1] if state["messages"] else None
    if last and hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "smart_router"

graph.add_conditional_edges("agent", agent_to_next, {
    "tools":        "tools",
    "smart_router": "smart_router",
})
graph.add_edge("tools", "agent")

graph.add_conditional_edges("smart_router", after_smart_router, {
    "chat_output":    "chat_output",
    "alerte_anomalie":"alerte_anomalie",
    "dlq_failure":    "dlq_failure",
})
graph.add_edge("chat_output",     END)
graph.add_edge("alerte_anomalie", END)
graph.add_edge("dlq_failure",     END)
graph.add_edge("dlq_kill_switch", END)

app = graph.compile()


# ─────────────────────────────────────────────────────────────────────────
# FONCTIONS PUBLIQUES
# ─────────────────────────────────────────────────────────────────────────

def run_agent(query: str) -> dict:
    """Lance l'agent avec Kill-Switch et circuit-breaker actifs."""
    initial: AgentState = {
        "messages":        [],
        "original_input":   query,
        "agent_response":   "",
        "correlation_id":   "",
        "estimated_tokens": 0,
        "status":           "",
        "route":            "",
        "anomalie_type":    "",
        "score_anomalie":   0,
        "kill_switch_hit":  False,
        "rollback_done":    False,
        "version":          AGENT_VERSION,
    }
    return app.invoke(initial)


def emergency_rollback() -> dict:
    """Rollback d'urgence vers v0.9.0 + activation Kill-Switch temporaire."""
    global llm, llm_with_tools, active_cfg

    log.warning("🆘 ROLLBACK D'URGENCE DÉCLENCHÉ")
    activate_kill_switch("Rollback d'urgence en cours")

    try:
        new_cfg = rollback(FALLBACK_VERSION)
        active_cfg = new_cfg
        llm = ChatGoogleGenerativeAI(
            model=new_cfg["model"],
            google_api_key=GOOGLE_API_KEY,
            temperature=new_cfg["temperature"],
        )
        llm_with_tools = llm.bind_tools(tools)
        deactivate_kill_switch()
        log.info(f"✅ Rollback terminé — Agent actif sur {FALLBACK_VERSION}")
        return {"success": True, "version": FALLBACK_VERSION, "config": new_cfg}
    except Exception as e:
        log.error(f"❌ Rollback échoué : {e}")
        return {"success": False, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────
# POINT D'ENTRÉE CLI
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  Dashboard Supervision Agent SAV — v1.0.0")
    print("  Kill-Switch & Rollback activés")
    print("=" * 65)

    # Test 1 : exécution normale
    print("\n[1] Test exécution normale")
    run_agent("Quel est le délai standard pour changer des plaquettes de frein ?")

    # Test 2 : activation Kill-Switch
    print("\n[2] Test Kill-Switch (activation)")
    activate_kill_switch("Test manuel Kill-Switch")
    run_agent("Cette requête doit être bloquée")

    # Test 3 : désactivation Kill-Switch
    print("\n[3] Désactivation Kill-Switch")
    deactivate_kill_switch()
    run_agent("Cette requête doit passer normalement")

    # Test 4 : rollback d'urgence
    print("\n[4] Test Rollback d'urgence → v0.9.0")
    result = emergency_rollback()
    print(f"    Rollback {'✅ réussi' if result['success'] else '❌ échoué'}"
          f" → version : {result.get('version','?')}")
