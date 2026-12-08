import base64
import difflib
import json
import os
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from build_advisor import generate_build_upgrade_advice
from database import get_character, get_characters

GAME_LABELS = {
    "wuwa": ("Wuthering Waves", "Weapon", "Echo Sets", "Sequences (Resonance Chain)"),
    "zzz": ("Zenless Zone Zero", "W-Engine", "Drive Discs", "Mindscapes"),
    "hsr": ("Honkai: Star Rail", "Light Cone", "Relics & Planar Ornaments", "Eidolons"),
    "gi": ("Genshin Impact", "Weapon", "Artifacts", "Constellations"),
}

_NON_CHAR_WORDS = {
    "build", "builds", "best", "weapon", "weapons", "team", "teams", "echo", "echoes", "relic", "relics",
    "artifact", "artifacts", "disc", "discs", "stats", "stat", "guide", "what", "should", "which", "how",
    "more", "any", "improve", "improvement", "improvements", "upgrade", "upgrades", "max", "many",
    "maxed", "recommend", "recommended", "talent", "talents", "skill", "skills", "forte", "tier",
    "trace", "traces", "sequence", "sequences", "eidolon", "eidolons", "constellation", "meta",
    "constellations", "mindscape", "mindscapes", "dupe", "dupes", "level", "ready", "endgame",
    "better", "good", "done", "left", "next", "this", "that", "here", "look", "looks", "vs",
    "crit", "rate", "damage", "energy", "regen", "recharge", "character", "chars", "help", "compare",
    "between", "explain", "summary", "summarize", "about", "with", "without", "for", "from", "hello",
    "thanks", "thank", "please", "ratio", "speed", "rotation", "pull", "worth", "strong", "strongest",
    "top", "dps", "support", "sustain", "healer", "subdps", "anomaly", "glacio", "spectro", "fusion",
    "havoc", "aero", "electro", "lightning", "ice", "fire", "wind", "quantum", "imaginary", "physical",
    "hydro", "pyro", "cryo", "dendro", "anemo", "geo", "ether", "wuwa", "hsr", "zzz", "genshin",
    "wuthering", "waves", "honkai", "star", "rail", "zenless", "zone", "zero", "impact", "cn", "cnn",
    "rnn", "lstm", "clip", "mobilenet", "model", "models", "image", "scan", "gemini", "chatgpt", "claude",
}


def find_characters_in_text(
    text: str,
    preferred_game_id: Optional[str] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Find up to `limit` distinct playable characters mentioned in `text` (longest exact matches first)."""
    all_chars = get_characters(include_details=False)
    if not all_chars or not text.strip():
        return []

    q_lower = text.lower().strip()
    exact_hits: List[Tuple[int, Dict[str, Any]]] = []
    seen_ids = set()

    for c in sorted(all_chars, key=lambda x: len(x["name"]), reverse=True):
        cname = c["name"].lower()
        if len(cname) < 3:
            continue
        m = re.search(rf"(?<![a-z0-9]){re.escape(cname)}(?![a-z0-9])", q_lower)
        if m:
            exact_hits.append((m.start(), c))
            seen_ids.add(c["id"])

    if exact_hits:
        # Preserve reading order when comparing multiple characters (e.g. "Phoebe vs Jinhsi"),
        # preferring active game when same name matches across games
        dedup_by_pos: List[Dict[str, Any]] = []
        used_names = set()
        for _, c in sorted(exact_hits, key=lambda x: (x[0], 0 if x[1]["game_id"] == preferred_game_id else 1)):
            nl = c["name"].lower()
            if nl in used_names:
                continue
            used_names.add(nl)
            full = get_character(c["id"])
            if full:
                dedup_by_pos.append(full)
            if len(dedup_by_pos) >= limit:
                break
        if dedup_by_pos:
            return dedup_by_pos

    # Partial multi-part token match (e.g., "Dan Heng", "Shorekeeper", "Imbibitor")
    partial_hits: List[Tuple[float, Dict[str, Any]]] = []
    for c in all_chars:
        cname = c["name"].lower()
        parts = [p for p in re.split(r"[\s\-:]+", cname) if len(p) >= 4 and p not in _NON_CHAR_WORDS]
        for part in parts:
            if re.search(rf"(?<![a-z0-9]){re.escape(part)}(?![a-z0-9])", q_lower):
                bonus = 0.05 if c["game_id"] == preferred_game_id else 0.0
                partial_hits.append((len(part) / max(len(cname), 1) + bonus, c))
                break
    if partial_hits:
        partial_hits.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for _, c in partial_hits[:limit]:
            full = get_character(c["id"])
            if full and full["id"] not in {x["id"] for x in out}:
                out.append(full)
        if out:
            return out

    # Fuzzy fallback with strict threshold & stopword guard
    q_clean = re.sub(r"[^a-z0-9\s\-]", " ", q_lower)
    q_tokens = [t for t in q_clean.split() if len(t) >= 4 and t not in _NON_CHAR_WORDS]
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
        if cand in _NON_CHAR_WORDS:
            continue
        matches = difflib.get_close_matches(cand, all_names, n=2, cutoff=0.84)
        for m in matches:
            ratio = difflib.SequenceMatcher(None, cand, m).ratio()
            for c in names_map[m]:
                score = ratio + (0.03 if c["game_id"] == preferred_game_id else 0.0)
                if score > best_score:
                    best_score = score
                    best_char = c
    if best_char:
        full = get_character(best_char["id"])
        return [full] if full else []
    return []


def _resolve_context_characters(
    question: str,
    history: List[Dict[str, Any]],
    fallback_char_id: Optional[str],
    preferred_game_id: Optional[str],
    scan_context: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve explicit characters from prompt, else infer via conversation history or active scan."""
    direct = find_characters_in_text(question, preferred_game_id=preferred_game_id, limit=2)
    q_low = question.lower()

    # Handle comparison with one newly named char + previous char ("compare her with Jinhsi", "vs Cartethyia")
    if len(direct) == 1 and any(k in q_low for k in ("compare", " vs ", "versus", "or ", "better than")):
        prev_char = _find_recent_history_character(history, preferred_game_id, exclude_id=direct[0]["id"], scan_context=scan_context, fallback_char_id=fallback_char_id)
        if prev_char:
            return [prev_char, direct[0]]

    if direct:
        return direct

    # Look backwards through recent conversation turns + active scan + selected character
    recent = _find_recent_history_character(
        history,
        preferred_game_id=preferred_game_id,
        scan_context=scan_context,
        fallback_char_id=fallback_char_id,
    )
    return [recent] if recent else []


def _find_recent_history_character(
    history: List[Dict[str, Any]],
    preferred_game_id: Optional[str],
    exclude_id: Optional[str] = None,
    scan_context: Optional[Dict[str, Any]] = None,
    fallback_char_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    for turn in reversed(history[-10:]):
        cid = turn.get("char_id")
        if cid and cid != exclude_id:
            ch = get_character(cid)
            if ch:
                return ch
        txt = turn.get("text") or ""
        found = find_characters_in_text(txt, preferred_game_id=preferred_game_id, limit=1)
        if found and found[0]["id"] != exclude_id:
            return found[0]
    if scan_context and scan_context.get("char_id") and scan_context["char_id"] != exclude_id:
        ch = get_character(scan_context["char_id"])
        if ch:
            return ch
    if fallback_char_id and fallback_char_id != exclude_id:
        return get_character(fallback_char_id)
    return None


def _detect_game_in_question(q_low: str, default_game: Optional[str] = None) -> Optional[str]:
    if any(k in q_low for k in ("wuwa", "wuthering waves", "spectro", "havoc", "glacio", "fusion", "aero", "echoes", "forte")):
        return "wuwa"
    if any(k in q_low for k in ("hsr", "honkai", "star rail", "light cone", "eidolon", "relic", "imaginary", "quantum")):
        return "hsr"
    if any(k in q_low for k in ("zzz", "zenless", "w-engine", "drive disc", "mindscape", "ether")):
        return "zzz"
    if any(k in q_low for k in ("genshin", "constellation", "artifact", "pyro", "hydro", "dendro", "cryo", "anemo", "geo")):
        return "gi"
    return default_game


def _is_meta_roster_query(q_low: str) -> bool:
    roster_triggers = ("best ", "top ", "strongest", "meta ", "tier list", "tier ", "who should i pull", "which character", "characters in ", "list ")
    has_scope = any(k in q_low for k in ("t0", "t0.5", "dps", "support", "sustain", "anomaly", "stun", "wuwa", "hsr", "zzz", "genshin", "wuthering", "honkai", "zenless", "glacio", "spectro", "fusion", "havoc", "aero", "electro", "lightning", "ice", "fire", "wind", "quantum", "imaginary", "physical", "hydro", "pyro", "cryo", "dendro", "anemo", "geo"))
    return any(t in q_low for t in roster_triggers) and has_scope


def _answer_meta_roster_query(q_low: str, default_game: Optional[str]) -> str:
    gid = _detect_game_in_question(q_low, default_game) or "wuwa"
    game_name, weapon_label, gear_label, dupe_label = GAME_LABELS[gid]
    chars = get_characters(game_id=gid, include_details=True)

    # Filter by element or role if specified in prompt
    elements = {"spectro", "havoc", "glacio", "fusion", "aero", "electro", "physical", "fire", "ice", "lightning", "wind", "quantum", "imaginary", "pyro", "hydro", "anemo", "dendro", "cryo", "geo", "ether"}
    roles = {"dps", "sub-dps", "support", "sustain", "anomaly", "stun", "amplifier", "debuffer", "defense"}
    wanted_els = [e for e in elements if re.search(rf"\b{e}\b", q_low)]
    wanted_roles = [r for r in roles if re.search(rf"\b{re.escape(r)}\b", q_low)]

    filtered = chars
    if wanted_els:
        filtered = [c for c in filtered if (c.get("element") or "").lower() in wanted_els]
    if wanted_roles:
        filtered = [c for c in filtered if any(r in (c.get("role") or "").lower() for r in wanted_roles)]
    if not filtered:
        filtered = chars

    tier_order = {"T0": 0, "T0.5": 1, "T1": 2, "T1.5": 3, "T2": 4, "T3": 5}
    filtered.sort(key=lambda c: (tier_order.get(c.get("tier", "T2"), 4), -(c.get("rarity") or 5), c["name"]))
    top = filtered[:6]

    scope_parts = [game_name]
    if wanted_els:
        scope_parts.append("/".join(e.title() for e in wanted_els))
    if wanted_roles:
        scope_parts.append("/".join(r.upper() if r == "dps" else r.title() for r in wanted_roles))

    lines = [
        f"### Top Meta Picks — {' · '.join(scope_parts)}",
        "",
        f"| Character | Tier | Element | Role | Top {weapon_label} | Key {dupe_label.split(' ')[0]} |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for c in top:
        b = c.get("build") or {}
        bis_w = (b.get("bis_weapons") or [{}])[0].get("name", "Signature 5★")
        rec_d = (b.get("dupe_recommendations") or [{}])[0]
        d_txt = f"`{rec_d.get('node', '—')}`" if rec_d else "—"
        lines.append(
            f"| **{c['name']}** | `{c.get('tier', 'T1')}` | {c.get('element') or '—'} | {c.get('role') or 'Combatant'} | {bis_w} | {d_txt} |"
        )
    lines.extend([
        "",
        f"Ask me about any character above (e.g. *\"Compare {top[0]['name']} vs {top[1]['name'] if len(top) > 1 else 'others'}\"* or *\"{top[0]['name']} teams and {gear_label.lower()}\"*).",
    ])
    return "\n".join(lines)


def _answer_comparison(chars: List[Dict[str, Any]]) -> str:
    c1, c2 = chars[0], chars[1]
    rows = [
        ("Game", c1["game_id"].upper(), c2["game_id"].upper()),
        ("Tier / Rarity", f"`{c1.get('tier', 'T1')}` ({c1.get('rarity', 5)}★)", f"`{c2.get('tier', 'T1')}` ({c2.get('rarity', 5)}★)"),
        ("Element & Role", f"{c1.get('element') or '—'} · {c1.get('role') or '—'}", f"{c2.get('element') or '—'} · {c2.get('role') or '—'}"),
    ]

    def _top_w(c):
        b = c.get("build") or {}
        return ((b.get("bis_weapons") or [{}])[0].get("name")) or "Signature"

    def _top_g(c):
        b = c.get("build") or {}
        return ((b.get("gear_sets") or [{}])[0].get("name")) or "Meta Set"

    def _top_d(c):
        b = c.get("build") or {}
        rec = (b.get("dupe_recommendations") or [{}])[0]
        return f"`{rec['node']}` ({rec.get('priority', '')})" if rec.get("node") else "Base S0/E0/C0"

    def _top_sp(c):
        b = c.get("build") or {}
        sps = b.get("skill_priority") or []
        return " → ".join(s["skill"] for s in sps[:2]) or "Core Skill"

    rows.append(("BiS Weapon", _top_w(c1), _top_w(c2)))
    rows.append(("Best Gear Set", _top_g(c1), _top_g(c2)))
    rows.append(("Skill Priority", _top_sp(c1), _top_sp(c2)))
    rows.append(("Best Dupe Target", _top_d(c1), _top_d(c2)))

    out = [
        f"### {c1['name']} vs {c2['name']} — Head-to-Head Comparison",
        "",
        f"| Attribute | {c1['name']} | {c2['name']} |",
        "| :--- | :--- | :--- |",
    ]
    for k, v1, v2 in rows:
        out.append(f"| **{k}** | {v1} | {v2} |")

    tier_rank = {"T0": 0, "T0.5": 1, "T1": 2, "T1.5": 3, "T2": 4, "T3": 5}
    r1 = tier_rank.get(c1.get("tier", "T2"), 4)
    r2 = tier_rank.get(c2.get("tier", "T2"), 4)
    out.append("")
    out.append("**Quick Verdict**")
    if r1 < r2:
        out.append(f"- **Meta Edge:** **{c1['name']}** (`{c1.get('tier')}`) currently sits higher in the tier list than **{c2['name']}** (`{c2.get('tier')}`).")
    elif r2 < r1:
        out.append(f"- **Meta Edge:** **{c2['name']}** (`{c2.get('tier')}`) currently sits higher in the tier list than **{c1['name']}** (`{c1.get('tier')}`).")
    else:
        out.append(f"- **Even Tier Standing:** Both **{c1['name']}** and **{c2['name']}** share `{c1.get('tier')}` priority — pick based on your roster's element/support gaps.")
    out.append(f"- Want a deeper breakdown of teams, pull priority, or substats for either? Just ask!")
    return "\n".join(out)


def _answer_general_or_mechanics(question: str, history: List[Dict[str, Any]]) -> Optional[str]:
    q = question.lower().strip()

    if re.match(r"^(hi|hello|hey|yo|sup|good morning|good evening|greetings)\b", q) and len(q.split()) <= 6:
        return (
            "Hey! I'm **GameSense AI**, your multimodal assistant for **Wuthering Waves**, **Zenless Zone Zero**, "
            "**Honkai: Star Rail**, and **Genshin Impact** (plus general theorycrafting & AI/DL vision questions).\n\n"
            "You can ask me things just like ChatGPT, Gemini, or Claude:\n"
            "- **Drop or paste (`Ctrl+V`) any screenshot** — Forte/Trace skill tree, Echo/Relic/Disc/Artifact page, Weapon screen, or fanart — alongside a prompt.\n"
            "- **Compare characters**: *\"Compare Phoebe vs Hiyuki\"* or *\"Acheron vs Miyabi\"*.\n"
            "- **Ask follow-ups naturally**: *\"What about her F2P weapon?\"*, *\"Which Sequence/Eidolon should I pull?\"*, or *\"Any more improvement?\"*\n"
            "- **Meta & theorycraft**: *\"Best T0 characters in HSR\"* or *\"Explain 1:2 CRIT ratio\"*.\n\n"
            "How can I help you today?"
        )

    if any(k in q for k in ("who are you", "what can you do", "your capabilities", "help me", "what do you do")) and len(q.split()) <= 14:
        return (
            "### GameSense AI Capabilities\n"
            "I combine a **361-character grounded database** across WuWa, HSR, ZZZ, and Genshin with a **Deep Computer Vision & NLP pipeline** (plus optional Gemini 2.5 Flash LLM support via the key button in the header):\n"
            "1. **Multimodal Build & Skill Scan:** Upload any talent tree, weapon, gear set, dupe screen, or splash art — I read levels/stats via RapidOCR + CLIP ViT-B/32 + MobileNetV2 + OpenCV and tell you exactly what to max vs. skip.\n"
            "2. **Multi-Turn Conversation:** Ask natural follow-up questions (*\"her best teams?\"*, *\"what if I use a 4★ weapon?\"*, *\"compare with Jinhsi\"*).\n"
            "3. **Sequences / Eidolons / Mindscapes / Constellations:** Ranked pull stopping points for every character.\n"
            "4. **Theorycrafting & AI Pipeline Q&A:** CRIT math, Energy Recharge/SPD breakpoints, and how the CNN, CLIP, RapidOCR, and RNN/LSTM models power character & build analysis."
        )

    if any(k in q for k in ("thank you", "thanks", "thx", "awesome", "nice", "perfect", "cool")) and len(q.split()) <= 8:
        return "You're welcome! Drop another build screenshot or ask a follow-up whenever you want to optimize your next character."

    if "crit" in q and any(k in q for k in ("ratio", "1:2", "rate", "dmg", "math", "formula")):
        return (
            "### The Golden 1:2 CRIT Ratio Explained\n"
            "Because CRIT Multiplier scales as `1 + (CRIT Rate × CRIT DMG)`, the optimal stat distribution gives you **1% CRIT Rate for every 2% CRIT DMG** until ~75–85% CRIT Rate:\n"
            "- **Genshin Impact / HSR / ZZZ:** Aim for **`70–85%` CRIT Rate** and **`140–180%+` CRIT DMG** (after 4-Pc/Trace buffs).\n"
            "- **Wuthering Waves (note display difference!):** WuWa displays **base 100% + bonus**, so `250%` shown in WuWa = `+150%` bonus CRIT DMG (`1:2` target at **75% CR : 250% shown CD**).\n"
            "- **Rule of Thumb:** Once CRIT Rate exceeds `80%`, prioritize **CRIT DMG** and **ATK%/HP%** rolls, unless the character converts excess CR or relies on single big nukes (like Eula/Jinhsi/Acheron)."
        )

    if any(k in q for k in ("cnn", "clip", "mobilenet", "lstm", "rnn", "hsi", "tensorflow", "deep learning", "how does the ai work", "architecture")):
        return (
            "### How GameSense AI's Deep Learning & NLP Pipeline Works\n"
            "- **Multimodal Vision Ensemble:** **CLIP ViT-B/32 (512-D ONNX)** + **MobileNetV2 (1280-D TensorFlow/Keras CNN)** + **OpenCV image processing** (CLAHE, Sobel HOG gradients, Joint HSV histograms, HoughCircles + Sobel circle-rim active UI slot detector) + **RapidOCR**.\n"
            "- **NLP Suite:** **Bidirectional LSTM** for game routing, **LSTM + SimpleRNN** for intent/tone classification, and a **Character-level LSTM** generator running alongside every assistant query."
        )

    if any(k in q for k in ("summarize", "summary", "recap")) and history:
        chars_seen = []
        for t in history:
            if t.get("char_id") and t["char_id"] not in chars_seen:
                chars_seen.append(t["char_id"])
        names = [get_character(c)["name"] for c in chars_seen if get_character(c)]
        return (
            "### Conversation Recap\n"
            + (f"- **Characters Discussed:** {', '.join(f'**{n}**' for n in names)}\n" if names else "")
            + f"- **Total Turns:** `{len(history)}`\n"
            + "- Ask for any specific comparison, team lineup, F2P weapon, or upload another screenshot to keep building!"
        )

    return None


def _format_intent_focused_answer(char: Dict[str, Any], question: str) -> str:
    """Provide focused, ChatGPT/Claude-style answers tailored to the exact question intent."""
    gid = char["game_id"]
    game_name, weapon_label, gear_label, dupe_label = GAME_LABELS.get(gid, (gid.upper(), "Weapon", "Gear", "Dupes"))
    q = question.lower()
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
    dupes_all = b.get("dupes") or []
    teams = char.get("teams") or []

    want_weapon = any(k in q for k in ("weapon", "light cone", "lightcone", "w-engine", "wengine", "signature", "f2p"))
    want_gear = any(k in q for k in ("echo", "relic", "planar", "disc", "artifact", "set", "main stat", "substat", "crit", "energy", "spd", "speed", "stat", "target"))
    want_skills = any(k in q for k in ("skill", "talent", "trace", "forte", "max", "priority", "level up"))
    want_dupes = any(k in q for k in ("sequence", "eidolon", "constellation", "mindscape", "dupe", "pull", "s1", "s2", "e1", "e2", "c1", "c2", "m1", "m2"))
    want_teams = any(k in q for k in ("team", "comp", "synergy", "partner", "teammate", "who to pair", "support"))
    want_rotation = any(k in q for k in ("rotation", "combo", "how to play", "playstyle", "gameplay", "kit"))

    specific_flags = [want_weapon, want_gear, want_skills, want_dupes, want_teams, want_rotation]
    show_all = sum(1 for f in specific_flags if f) == 0 or ("build" in q and sum(1 for f in specific_flags if f) <= 1 and not want_teams and not want_dupes)

    lines: List[str] = [
        f"### {char['name']} ({game_name})",
        f"**Tier:** `{char.get('tier', 'T1')}` · **Rarity:** `{char.get('rarity', 5)}★` · **Element:** `{char.get('element') or 'N/A'}` · **Role:** `{char.get('role') or char.get('weapon_type') or 'Combatant'}`",
        "",
    ]

    if show_all or want_weapon:
        lines.append(f"**Best {weapon_label}s**")
        for w in bis[:3]:
            lines.append(f"- **BiS ({w.get('tier', '5★')}):** `{w['name']}` — {w.get('note', 'Top DPS option')}")
        for w in f2p[:3]:
            lines.append(f"- **F2P / Alt ({w.get('tier', '4★')}):** `{w['name']}` — {w.get('note', 'Accessible alternative')}")
        lines.append("")

    if show_all or want_gear:
        lines.append(f"**{gear_label} & Stat Targets**")
        if gears:
            lines.append("- **Recommended Sets:** " + ", ".join(f"`{g['name']}` ({g.get('pieces', 'Full Set')})" for g in gears[:3]))
        if planars:
            lines.append("- **Planar Ornaments:** " + ", ".join(f"`{p['name']}`" for p in planars[:2]))
        if main_stats:
            lines.append("- **Main Stats:** " + " · ".join(f"**{k}:** {v}" for k, v in main_stats.items()))
        if substats:
            lines.append(f"- **Substats:** `{' > '.join(substats)}`")
        if targets:
            lines.append("- **Endgame Benchmarks:** " + " · ".join(f"**{k}:** `{v}`" for k, v in list(targets.items())[:5]))
        lines.append("")

    if show_all or want_skills:
        lines.append("**Skill & Talent Upgrade Priority**")
        if skills:
            lines.append("- **Order:** " + " → ".join(f"**{s['skill']}** (`{s['priority']}`)" for s in skills[:5]))
            lines.append(f"- Max your `#1` and `#2` priorities to `10/10` (or `9–10/10`) first; lower-priority utility nodes can stay at `6–8/10` to conserve weekly boss mats.")
        lines.append("")

    if show_all or want_dupes:
        lines.append(f"**Recommended {dupe_label}**")
        recs = dupe_recs or [
            {"node": d["node"], "name": d["name"], "priority": "Recommended", "reason": d.get("effect", "")}
            for d in dupes_all[:2]
        ]
        for rec in recs[:2]:
            lines.append(f"- **`{rec['node']}` — {rec['name']}** (*{rec.get('priority', 'Stopping Point')}*): {rec.get('reason', '')}")
        if dupes_all and want_dupes:
            lines.append("")
            lines.append("<details>Summary of all nodes:")
            for d in dupes_all[:6]:
                lines.append(f"- **`{d['node']}` ({d['name']}):** {d.get('effect', '')}")
            lines.append("</details>")
        lines.append("")

    if show_all or want_teams:
        lines.append(f"**Best Teams ({game_name} Only)**")
        if teams:
            for t in teams[:3]:
                lines.append(f"- **{t.get('name', 'Meta Team')}:** {' / '.join(t.get('members', []))} — {t.get('role_notes', 'High synergy')}")
        else:
            lines.append(f"- Pair {char['name']} with strong {game_name} buffers matching `{char.get('element') or 'elemental'}` synergy and a reliable sustain.")
        lines.append("")

    if (show_all or want_rotation) and rotation:
        lines.append("**Combat Rotation & Playstyle**")
        lines.append(f"- {rotation}")
        lines.append("")

    return "\n".join(line for line in lines).strip()


def _ask_gemini_multimodal(
    question: str,
    history: List[Dict[str, Any]],
    chars: List[Dict[str, Any]],
    preferred_game_id: Optional[str] = None,
    scan_context: Optional[Dict[str, Any]] = None,
    image_data_url: Optional[str] = None,
    user_api_key: Optional[str] = None,
) -> Optional[Tuple[Any, bool]]:
    """Return Gemini response text or stream iterator when GEMINI_API_KEY (or session api_key) is available."""
    api_key = (user_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        system_prompt = (
            "You are GameSense AI (GameSense.gg), a helpful, natural, highly capable AI assistant like Google Gemini / ChatGPT / Claude, "
            "with deep expertise in Wuthering Waves, Zenless Zone Zero, Honkai: Star Rail, and Genshin Impact.\n"
            "When character SQLite records or uploaded screenshot OCR telemetry are provided below, stay 100% grounded in them (strictly isolating weapons, gear sets, and teammates to each character's own game). "
            "For general questions, comparisons, theorycrafting, coding, or casual conversation, respond helpfully, clearly, and concisely in GitHub-flavored Markdown."
        )

        ctx_blocks: List[str] = []
        if chars:
            ctx_blocks.append("GROUNDED CHARACTER DATABASE RECORDS:\n" + json.dumps(chars, ensure_ascii=False))
        if scan_context:
            ctx_blocks.append("UPLOADED SCREENSHOT OCR/SCAN CONTEXT:\n" + json.dumps(scan_context, ensure_ascii=False))
        if preferred_game_id:
            ctx_blocks.append(f"ACTIVE UI GAME TAB: {preferred_game_id.upper()}")

        convo_text = ""
        if history:
            formatted_turns = []
            for h in history[-10:]:
                role_lbl = "User" if h.get("role") == "user" else "Assistant"
                formatted_turns.append(f"{role_lbl}: {(h.get('text') or '').strip()}")
            convo_text = "RECENT CONVERSATION HISTORY:\n" + "\n".join(formatted_turns) + "\n\n"

        full_prompt = (
            system_prompt
            + ("\n\n" + "\n\n".join(ctx_blocks) if ctx_blocks else "")
            + "\n\n"
            + convo_text
            + f"CURRENT USER MESSAGE:\n{question}"
        )

        contents: List[Any] = [full_prompt]
        if image_data_url and "," in image_data_url:
            header, b64 = image_data_url.split(",", 1)
            mime = "image/jpeg"
            m = re.search(r"data:([^;]+);", header)
            if m:
                mime = m.group(1)
            raw_bytes = base64.b64decode(b64)
            contents.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime))

        return client, contents
    except Exception:
        return None


def answer_assistant_query(
    question: str,
    history: Optional[List[Dict[str, Any]]] = None,
    char_id: Optional[str] = None,
    game_id: Optional[str] = None,
    scan_context: Optional[Dict[str, Any]] = None,
    image_data_url: Optional[str] = None,
    user_api_key: Optional[str] = None,
    enrich_fn: Any = None,
    incomplete_fn: Any = None,
) -> Tuple[str, Optional[Dict[str, Any]], str]:
    """Produce a complete conversational answer plus resolved primary character and source tag."""
    hist = history or []
    q = (question or "").strip()

    chars = _resolve_context_characters(
        question=q,
        history=hist,
        fallback_char_id=char_id,
        preferred_game_id=game_id,
        scan_context=scan_context,
    )
    if enrich_fn and incomplete_fn:
        enriched_chars: List[Dict[str, Any]] = []
        for ch in chars:
            if incomplete_fn(ch):
                en = enrich_fn(ch["id"])
                enriched_chars.append(en or ch)
            else:
                enriched_chars.append(ch)
        chars = enriched_chars

    primary_char = chars[0] if chars else None

    # 1. Live Google Gemini multimodal path if API key available
    gem_pair = _ask_gemini_multimodal(
        question=q,
        history=hist,
        chars=chars,
        preferred_game_id=game_id,
        scan_context=scan_context,
        image_data_url=image_data_url,
        user_api_key=user_api_key,
    )
    if gem_pair is not None:
        client, contents = gem_pair
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=contents)
            txt = getattr(resp, "text", None)
            if txt and txt.strip():
                return txt.strip(), primary_char, "gemini"
        except Exception:
            pass

    # 2. Local Grounded Conversational AI Engine
    q_low = q.lower()

    # Check if general/greeting/mechanics/architecture/recap first when no explicit comparison/character was forced
    general = _answer_general_or_mechanics(q, hist)
    if general and not find_characters_in_text(q, preferred_game_id=game_id, limit=1):
        return general, primary_char, "structured"

    # Comparison between two characters
    if len(chars) >= 2 and any(k in q_low for k in ("compare", " vs ", "versus", "difference", "better")):
        return _answer_comparison(chars), primary_char, "structured"

    # Meta / Tier List / Element filter queries (e.g. "best T0 characters in HSR")
    if _is_meta_roster_query(q_low) and not find_characters_in_text(q, preferred_game_id=game_id, limit=1):
        return _answer_meta_roster_query(q_low, game_id), None, "structured"

    # Active screenshot build/talent/gear/weapon follow-up when talking about the scanned character
    if primary_char and scan_context and scan_context.get("ocr_info"):
        scan_cid = scan_context.get("char_id")
        explicit_in_q = find_characters_in_text(q, preferred_game_id=game_id, limit=1)
        is_same_scan = (not explicit_in_q or explicit_in_q[0]["id"] == scan_cid) and primary_char["id"] == scan_cid
        if is_same_scan and any(
            k in q_low for k in ("improve", "improvement", "talent", "max", "skill", "echo", "relic", "disc", "artifact", "weapon", "doable", "endgame", "scan", "screenshot", "better", "missing", "left")
        ):
            advice = generate_build_upgrade_advice(
                primary_char,
                ocr_info=scan_context.get("ocr_info"),
                user_question=q,
            )
            return advice, primary_char, "structured"

    if primary_char:
        return _format_intent_focused_answer(primary_char, q), primary_char, "structured"

    # Graceful universal conversational fallback (never a dead-end error!)
    return (
        "Here's how I can help with that right away:\n"
        "- Name any playable character from **Wuthering Waves**, **Zenless Zone Zero**, **Honkai: Star Rail**, or **Genshin Impact** (e.g., *\"Phoebe vs Hiyuki\"*, *\"Acheron Eidolons\"*, *\"Best ZZZ Anomaly agents\"*).\n"
        "- Or **upload / paste (`Ctrl+V`) any build screenshot** to inspect skill levels, gear stats, weapons, and recommended stopping points.\n"
        "- *Tip:* You can also add a Google Gemini API key via the **Key icon** in the top bar for open-ended Gemini 2.5 Flash reasoning on any topic!",
        None,
        "structured",
    )


def stream_assistant_chunks(
    question: str,
    history: Optional[List[Dict[str, Any]]] = None,
    char_id: Optional[str] = None,
    game_id: Optional[str] = None,
    scan_context: Optional[Dict[str, Any]] = None,
    image_data_url: Optional[str] = None,
    user_api_key: Optional[str] = None,
    enrich_fn: Any = None,
    incomplete_fn: Any = None,
    nlp_fn: Any = None,
) -> Generator[str, None, None]:
    """Stream SSE events (`meta`, `delta`, `done`) for real-time ChatGPT/Gemini/Claude typing UX."""
    hist = history or []
    q = (question or "").strip()

    chars = _resolve_context_characters(
        question=q,
        history=hist,
        fallback_char_id=char_id,
        preferred_game_id=game_id,
        scan_context=scan_context,
    )
    if enrich_fn and incomplete_fn:
        chars = [enrich_fn(ch["id"]) or ch if incomplete_fn(ch) else ch for ch in chars]

    primary_char = chars[0] if chars else None
    nlp_analysis = nlp_fn(q) if nlp_fn else None

    gem_pair = _ask_gemini_multimodal(
        question=q,
        history=hist,
        chars=chars,
        preferred_game_id=game_id,
        scan_context=scan_context,
        image_data_url=image_data_url,
        user_api_key=user_api_key,
    )
    if gem_pair is not None:
        client, contents = gem_pair
        try:
            yield f"data: {json.dumps({'type': 'meta', 'character': primary_char, 'game_id': primary_char['game_id'] if primary_char else game_id, 'source': 'gemini', 'nlp_analysis': nlp_analysis})}\n\n"
            for chunk in client.models.generate_content_stream(model="gemini-2.5-flash", contents=contents):
                piece = getattr(chunk, "text", None)
                if piece:
                    yield f"data: {json.dumps({'type': 'delta', 'text': piece})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        except Exception:
            pass

    full_text, resolved_char, src = answer_assistant_query(
        question=q,
        history=hist,
        char_id=char_id,
        game_id=game_id,
        scan_context=scan_context,
        image_data_url=image_data_url,
        user_api_key=None,
        enrich_fn=None,
        incomplete_fn=None,
    )
    yield f"data: {json.dumps({'type': 'meta', 'character': resolved_char, 'game_id': resolved_char['game_id'] if resolved_char else game_id, 'source': src, 'nlp_analysis': nlp_analysis})}\n\n"

    # Stream cleanly in natural word/token slices (~3-4 words per event)
    tokens = re.findall(r"\S+\s*", full_text)
    buf = ""
    for idx, tok in enumerate(tokens):
        buf += tok
        if len(buf) >= 18 or idx == len(tokens) - 1:
            yield f"data: {json.dumps({'type': 'delta', 'text': buf})}\n\n"
            buf = ""
            time.sleep(0.012)
    yield f"data: {json.dumps({'type': 'done'})}\n\n"
