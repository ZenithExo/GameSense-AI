import difflib
import json
import os
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from assistant_engine import answer_assistant_query, stream_assistant_chunks
from build_advisor import generate_build_upgrade_advice
from database import get_character, get_characters, get_games, init_db
from nlp_engine import analyze_text_nlp, ensure_nlp_models
from sync_data import enrich_character_live, is_build_incomplete
from tf_lock import TF_LOCK
from vision_engine import load_clip_model, load_cnn_model, load_index, scan_image

app = FastAPI(title="GameSense AI (GameSense.gg) API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    try:
        load_clip_model()
        load_cnn_model()
        load_index()
        ensure_nlp_models()
    except Exception:
        pass


class AssistantRequest(BaseModel):
    question: str
    history: List[Dict[str, Any]] = []
    char_id: Optional[str] = None
    game_id: Optional[str] = None
    scan_context: Optional[Dict[str, Any]] = None
    image_data_url: Optional[str] = None
    api_key: Optional[str] = None


GAME_LABELS = {
    "wuwa": ("Wuthering Waves", "Weapon", "Echo Sets", "Sequences (Resonance Chain)"),
    "zzz": ("Zenless Zone Zero", "W-Engine", "Drive Discs", "Mindscapes"),
    "hsr": ("Honkai: Star Rail", "Light Cone", "Relics & Planar Ornaments", "Eidolons"),
    "gi": ("Genshin Impact", "Weapon", "Artifacts", "Constellations"),
}

_NON_CHAR_WORDS = {
    "build", "best", "weapon", "weapons", "team", "teams", "echo", "echoes", "relic", "relics",
    "artifact", "artifacts", "disc", "discs", "stats", "guide", "what", "should", "which",
    "more", "any", "improve", "improvement", "improvements", "upgrade", "upgrades", "max",
    "maxed", "recommend", "recommended", "talent", "talents", "skill", "skills", "forte",
    "trace", "traces", "sequence", "sequences", "eidolon", "eidolons", "constellation",
    "constellations", "mindscape", "mindscapes", "dupe", "dupes", "level", "ready", "endgame",
    "better", "good", "done", "left", "next", "this", "that", "here", "look", "looks",
    "crit", "rate", "damage", "energy", "regen", "recharge", "character", "chars", "help",
}


def _find_character_in_question(
    question: str,
    fallback_char_id: Optional[str] = None,
    preferred_game_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    all_chars = get_characters(include_details=False)
    if not all_chars:
        return None

    q_lower = question.lower().strip()
    q_clean = re.sub(r"[^a-z0-9\s\-]", " ", q_lower)
    q_tokens = [t for t in q_clean.split() if len(t) >= 3]

    # 1. Exact whole-word or multi-word name match inside question (longest name wins)
    exact_hits: List[Dict[str, Any]] = []
    for c in all_chars:
        cname = c["name"].lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(cname)}(?![a-z0-9])", q_lower):
            exact_hits.append(c)

    if exact_hits:
        exact_hits.sort(
            key=lambda x: (
                len(x["name"]),
                1 if x["game_id"] == preferred_game_id else 0,
            ),
            reverse=True,
        )
        return get_character(exact_hits[0]["id"])

    # 2. Check alias/first-token or slug substring match (e.g. "Dan Heng", "Rover", "March")
    partial_hits: List[tuple] = []
    for c in all_chars:
        cname = c["name"].lower()
        parts = [p for p in re.split(r"[\s\-:]+", cname) if len(p) >= 4]
        for part in parts:
            if re.search(rf"(?<![a-z0-9]){re.escape(part)}(?![a-z0-9])", q_lower):
                bonus = 0.05 if c["game_id"] == preferred_game_id else 0.0
                partial_hits.append((len(part) / max(len(cname), 1) + bonus, c))
                break
    if partial_hits:
        partial_hits.sort(key=lambda x: x[0], reverse=True)
        return get_character(partial_hits[0][1]["id"])

    # 3. Fuzzy matching via difflib across character names using words and bigrams
    candidates = list(q_tokens)
    for i in range(len(q_tokens) - 1):
        candidates.append(f"{q_tokens[i]} {q_tokens[i + 1]}")

    names_map: Dict[str, List[Dict[str, Any]]] = {}
    for c in all_chars:
        names_map.setdefault(c["name"].lower(), []).append(c)
    all_names = list(names_map.keys())

    best_score = 0.0
    best_char: Optional[Dict[str, Any]] = None
    for cand in candidates:
        if cand in _NON_CHAR_WORDS or all(tok in _NON_CHAR_WORDS for tok in cand.split()):
            continue
        matches = difflib.get_close_matches(cand, all_names, n=2, cutoff=0.82)
        for m in matches:
            ratio = difflib.SequenceMatcher(None, cand, m).ratio()
            for c in names_map[m]:
                score = ratio + (0.03 if c["game_id"] == preferred_game_id else 0.0)
                if score > best_score:
                    best_score = score
                    best_char = c

    if best_char:
        return get_character(best_char["id"])

    # 4. Fallback to active selected character
    if fallback_char_id:
        return get_character(fallback_char_id)

    return None


def _format_structured_markdown(char: Dict[str, Any]) -> str:
    gid = char["game_id"]
    game_name, weapon_label, gear_label, dupe_label = GAME_LABELS.get(gid, (gid.upper(), "Weapon", "Gear", "Dupes"))
    b = char.get("build") or {}
    bis = b.get("bis_weapons") or []
    f2p = b.get("f2p_weapons") or []
    gears = b.get("gear_sets") or []
    planars = b.get("planar_sets") or []
    main_stats = b.get("main_stats") or {}
    substats = b.get("substats") or []
    targets = b.get("endgame_targets") or char.get("stats") or {}
    skills = b.get("skill_priority") or []
    rotation = b.get("rotation") or ""
    dupe_recs = b.get("dupe_recommendations") or []
    teams = char.get("teams") or []

    lines: List[str] = [
        f"### {char['name']} — {game_name} Build Card",
        f"**Tier:** `{char.get('tier', 'T1')}` · **Rarity:** `{char.get('rarity', 5)}★` · **Element:** `{char.get('element') or 'N/A'}` · **Role:** `{char.get('role') or char.get('weapon_type') or 'Combatant'}`",
        "",
    ]

    if bis or f2p:
        lines.append(f"**Best {weapon_label}s**")
        if bis:
            lines.append("- **BiS:** " + ", ".join(f"`{w['name']}`" for w in bis[:3]))
        if f2p:
            lines.append("- **F2P / Alt:** " + ", ".join(f"`{w['name']}`" for w in f2p[:3]))
        lines.append("")

    if gears or planars:
        lines.append(f"**Best {gear_label}**")
        if gears:
            lines.append("- **Set:** " + ", ".join(f"`{g['name']}`" for g in gears[:3]))
        if planars:
            lines.append("- **Planar:** " + ", ".join(f"`{p['name']}`" for p in planars[:2]))
        lines.append("")

    if main_stats:
        ms_str = " · ".join(f"**{k}:** {v}" for k, v in main_stats.items())
        lines.append(f"**Main Stats:** {ms_str}")

    if substats:
        lines.append(f"**Substat Priority:** `{' > '.join(substats)}`")

    if targets:
        tgt_str = " · ".join(f"**{k}:** `{v}`" for k, v in list(targets.items())[:5])
        lines.append(f"**Endgame Targets:** {tgt_str}")

    if skills:
        sp_str = " → ".join(f"**{s['skill']}**" for s in skills[:4])
        lines.append(f"**Skill Priority:** {sp_str}")

    if dupe_recs:
        lines.append("")
        lines.append(f"**Recommended {dupe_label}**")
        for rec in dupe_recs[:2]:
            lines.append(f"- **`{rec['node']}` — {rec['name']}** (*{rec.get('priority', 'Recommended')}*): {rec.get('reason', '')}")

    if rotation:
        lines.append("")
        lines.append(f"**Combat Rotation:** {rotation}")

    if teams:
        lines.append("")
        lines.append("**Best Teams**")
        for t in teams[:2]:
            members = " / ".join(t.get("members", []))
            lines.append(f"- **{t.get('name', 'Meta Team')}:** {members}")

    return "\n".join(lines)


def _ask_gemini(
    question: str,
    char: Dict[str, Any],
    scan_context: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        gid = char["game_id"]
        game_name, weapon_label, gear_label, dupe_label = GAME_LABELS.get(gid, (gid.upper(), "Weapon", "Gear", "Dupes"))
        grounded_record = json.dumps(char, ensure_ascii=False)
        scan_json = json.dumps(scan_context, ensure_ascii=False) if scan_context else "None"
        prompt = (
            f"You are GameSense AI (GameSense.gg), an expert gacha build advisor for {game_name}.\n"
            f"Answer the user's question STRICTLY grounded in the character SQLite JSON record (and uploaded screenshot OCR context if provided). "
            f"Never invent weapons, gear sets, or teammates from other games (strict {game_name} isolation). "
            f"Address whether detected skills are maxed or which unmaxed talent should be leveled next vs left optional, evaluate gear sets & CRIT/ER substats, weapon upgrades, and recommend the best {dupe_label}.\n\n"
            f"CHARACTER RECORD:\n{grounded_record}\n\n"
            f"UPLOADED SCREENSHOT CONTEXT:\n{scan_json}\n\n"
            f"USER QUESTION:\n{question}"
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = getattr(resp, "text", None)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    return None


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/games")
def api_games() -> Dict[str, Any]:
    return {"games": get_games()}


@app.get("/api/characters")
def api_characters(
    game_id: Optional[str] = Query(default=None, description="wuwa | zzz | hsr | gi")
) -> Dict[str, Any]:
    if game_id and game_id not in GAME_LABELS:
        raise HTTPException(status_code=400, detail=f"Unsupported game_id: {game_id}")
    chars = get_characters(game_id=game_id, include_details=False)
    return {"game_id": game_id, "count": len(chars), "characters": chars}


@app.get("/api/characters/{char_id}")
def api_character_detail(char_id: str) -> Dict[str, Any]:
    char = get_character(char_id)
    if not char:
        raise HTTPException(status_code=404, detail=f"Character not found: {char_id}")
    if is_build_incomplete(char):
        enriched = enrich_character_live(char_id)
        if enriched:
            char = enriched
    return {"character": char}


@app.post("/api/scan")
async def api_scan(
    file: UploadFile = File(...),
    game_hint: str = Form("auto"),
    question: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        with TF_LOCK:
            result = scan_image(content, game_hint=game_hint)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to process image: {exc}")

    matched = result.get("matched_character")
    if matched and is_build_incomplete(matched):
        enriched = enrich_character_live(matched["id"])
        if enriched:
            matched = enriched
            result["matched_character"] = enriched
            if result.get("top_5_matches"):
                result["top_5_matches"][0]["character"] = enriched

    if matched and question and question.strip():
        result["upgrade_advice"] = generate_build_upgrade_advice(
            matched,
            result.get("ocr_info"),
            user_question=question.strip(),
        )

    return result


def _run_safe_nlp(q: str) -> Optional[Dict[str, Any]]:
    try:
        with TF_LOCK:
            return analyze_text_nlp(q, generate_len=80)
    except Exception:
        return None


@app.post("/api/assistant")
def api_assistant(req: AssistantRequest) -> Dict[str, Any]:
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    nlp_analysis = _run_safe_nlp(question)
    answer_txt, char, source = answer_assistant_query(
        question=question,
        history=req.history,
        char_id=req.char_id,
        game_id=req.game_id,
        scan_context=req.scan_context,
        image_data_url=req.image_data_url,
        user_api_key=req.api_key,
        enrich_fn=enrich_character_live,
        incomplete_fn=is_build_incomplete,
    )
    return {
        "answer": answer_txt,
        "character": char,
        "game_id": char["game_id"] if char else req.game_id,
        "source": source,
        "nlp_analysis": nlp_analysis,
    }


@app.post("/api/assistant/stream")
def api_assistant_stream(req: AssistantRequest) -> StreamingResponse:
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    gen = stream_assistant_chunks(
        question=question,
        history=req.history,
        char_id=req.char_id,
        game_id=req.game_id,
        scan_context=req.scan_context,
        image_data_url=req.image_data_url,
        user_api_key=req.api_key,
        enrich_fn=enrich_character_live,
        incomplete_fn=is_build_incomplete,
        nlp_fn=_run_safe_nlp,
    )
    return StreamingResponse(gen, media_type="text/event-stream")
