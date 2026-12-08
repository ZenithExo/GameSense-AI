import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from database import get_characters

_OCR_ENGINE: Any = None
_OCR_FAILED = False

GAME_GEAR_TERMS = {
    "wuwa": ("Echo Sets", "Resonance Skills (Forte)", "Weapon", 90, "Sequences (Resonance Chain)"),
    "hsr": ("Relics & Planar Ornaments", "Traces & Abilities", "Light Cone", 80, "Eidolons"),
    "zzz": ("Drive Discs", "Core & Combat Skills", "W-Engine", 60, "Mindscapes"),
    "gi": ("Artifacts", "Talents", "Weapon", 90, "Constellations"),
}

_CHAR_LOOKUP_CACHE: Optional[List[Dict[str, Any]]] = None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _get_ocr():
    global _OCR_ENGINE, _OCR_FAILED
    if _OCR_FAILED:
        return None
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_FAILED = True
            return None
    return _OCR_ENGINE


def _get_char_lookup(force_refresh: bool = False) -> List[Dict[str, Any]]:
    global _CHAR_LOOKUP_CACHE
    if _CHAR_LOOKUP_CACHE is None or force_refresh:
        _CHAR_LOOKUP_CACHE = get_characters(include_details=True)
    return _CHAR_LOOKUP_CACHE


def invalidate_char_cache() -> None:
    global _CHAR_LOOKUP_CACHE
    _CHAR_LOOKUP_CACHE = None


def _detect_ui_game(norm_joined: str, joined_low: str) -> Optional[str]:
    scores = {"wuwa": 0, "hsr": 0, "zzz": 0, "gi": 0}
    wuwa_kw = [
        ("fortecircuit", 4), ("resonanceliberation", 4), ("resonanceskill", 3),
        ("resonancechain", 4), ("sonataeffect", 4), ("echoskill", 4),
        ("ascensiontips", 3), ("tunebreak", 3), ("introskill", 3), ("outroskill", 3),
        ("echo", 2), ("forte", 3),
    ]
    hsr_kw = [
        ("lightcone", 4), ("planarornament", 4), ("planarsphere", 4), ("linkrope", 4),
        ("eidolon", 4), ("traces", 3), ("relic", 3), ("superimposition", 4),
    ]
    zzz_kw = [
        ("wengine", 4), ("drivedisc", 4), ("mindscape", 4), ("coreskill", 4),
        ("chainattack", 3), ("specialattack", 3), ("anomalyproficiency", 3),
        ("anomalymastery", 3), ("impact", 2),
    ]
    gi_kw = [
        ("constellation", 4), ("elementalburst", 4), ("elementalskill", 4),
        ("artifacts", 3), ("energyrecharge", 3), ("refinement", 3),
        ("sands", 2), ("goblet", 2), ("circlet", 2), ("talents", 2),
    ]
    for kw, w in wuwa_kw:
        if kw in norm_joined:
            scores["wuwa"] += w
    for kw, w in hsr_kw:
        if kw in norm_joined:
            scores["hsr"] += w
    for kw, w in zzz_kw:
        if kw in norm_joined:
            scores["zzz"] += w
    for kw, w in gi_kw:
        if kw in norm_joined:
            scores["gi"] += w

    best_game, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score >= 3:
        return best_game
    if "lv.90/90" in joined_low or "lv. 90/90" in joined_low:
        return None
    return None


def _detect_screen_type(
    norm_joined: str,
    joined_low: str,
    skill_levels: Dict[str, Tuple[int, int]],
    matched_weapon: Optional[str],
    matched_sets: List[str],
) -> str:
    if len(skill_levels) >= 2 or any(
        k in norm_joined for k in ("fortecircuit", "ascensiontips", "traces", "coreskill", "elementalburst", "talents")
    ):
        return "talent_tree"
    if any(k in norm_joined for k in ("resonancechain", "eidolons", "eidolon", "mindscapes", "mindscape", "constellation")):
        return "dupes"
    if matched_sets or any(
        k in norm_joined for k in ("sonataeffect", "echoskill", "planarornament", "drivedisc", "relicset", "artifactset", "cost1212")
    ):
        return "gear_set"
    if matched_weapon or any(k in norm_joined for k in ("lightcone", "wengine", "superimposition", "refinement")) or (
        "weapon" in norm_joined and ("lv9090" in norm_joined or "lv8080" in norm_joined or "rank" in norm_joined)
    ):
        return "weapon"
    return "stats_overview"


def _canonical_skill_label(raw_text: str) -> Optional[str]:
    n = _norm(raw_text)
    if not n or len(n) < 4:
        return None
    if any(bad in n for bad in ("outroskill", "tunebreak", "ascensiontips", "userid", "switch", "suggest")):
        return None
    mapping = [
        ("fortecircuit", "Forte Circuit"),
        ("resonanceliberation", "Resonance Liberation"),
        ("liberation", "Resonance Liberation"),
        ("resonanceskill", "Resonance Skill"),
        ("normalattack", "Normal Attack"),
        ("introskill", "Intro Skill"),
        ("coreskill", "Core Skill"),
        ("specialattack", "Special Attack"),
        ("chainattack", "Chain Attack"),
        ("basicattack", "Basic Attack"),
        ("basicatk", "Basic ATK"),
        ("elementalburst", "Elemental Burst"),
        ("elementalskill", "Elemental Skill"),
        ("ultimate", "Ultimate"),
        ("talent", "Talent"),
        ("dodge", "Dodge"),
        ("assist", "Assist"),
        ("normal", "Normal Attack"),
        ("skill", "Skill"),
    ]
    for token, canon in mapping:
        if token in n:
            return canon
    return None


def _box_center(box: Any) -> Tuple[float, float]:
    xs = [float(pt[0]) for pt in box]
    ys = [float(pt[1]) for pt in box]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _extract_skill_levels(ocr_items: List[Tuple[Any, str]]) -> Dict[str, Tuple[int, int]]:
    """Pair Lv.X/Y OCR tokens to their closest skill label using 2D UI bounding-box geometry."""
    lv_nodes: List[Tuple[float, float, int, int]] = []
    label_nodes: List[Tuple[float, float, str]] = []

    for idx, (box, text) in enumerate(ocr_items):
        cx, cy = _box_center(box)
        m = re.search(r"(lv\.?)?\s*(\d{1,2})\s*/\s*(10|12|6|7|8|9|15)\b", text, re.I)
        if m:
            has_lv = bool(m.group(1))
            cur_lv, max_lv = int(m.group(2)), int(m.group(3))
            # Skip Gear Cost ratios like "12/12" unless "Lv." prefix is present or max_lv == 10
            if 1 <= cur_lv <= max_lv <= 15 and (has_lv or max_lv == 10):
                lv_nodes.append((cx, cy, cur_lv, max_lv))
                continue

        # Direct 1-box skill label or 2-box stacked label ("Resonance" + "Skill", "Normal" + "Attack")
        canon = _canonical_skill_label(text)
        if canon:
            label_nodes.append((cx, cy, canon))
        elif idx + 1 < len(ocr_items):
            nbox, ntext = ocr_items[idx + 1]
            ncx, ncy = _box_center(nbox)
            if abs(cx - ncx) < 110 and 0 < (ncy - cy) < 55:
                combined = _canonical_skill_label(f"{text} {ntext}")
                if combined:
                    label_nodes.append(((cx + ncx) / 2.0, (cy + ncy) / 2.0, combined))

    paired: Dict[str, Tuple[int, int]] = {}
    used_labels = set()
    for lcx, lcy, cur_lv, max_lv in lv_nodes:
        best_dist = 1e9
        best_idx = -1
        for li, (scx, scy, canon) in enumerate(label_nodes):
            if li in used_labels or canon in paired:
                continue
            dx = abs(scx - lcx)
            dy = scy - lcy
            # In skill trees/lists label is usually just below or right beside Lv.X/Y
            dist = math.hypot(dx * 1.4, dy if dy >= -25 else abs(dy) * 2.2)
            if dx < 120 and abs(dy) < 120 and dist < best_dist:
                best_dist = dist
                best_idx = li
        if best_idx != -1:
            used_labels.add(best_idx)
            canon = label_nodes[best_idx][2]
            paired[canon] = (cur_lv, max_lv)
        else:
            paired[f"Skill #{len(paired) + 1}"] = (cur_lv, max_lv)
    return paired


def extract_build_ocr_info(pil_img: Image.Image) -> Dict[str, Any]:
    """Run RapidOCR on any build/talent/gear/weapon screenshot across all 4 games."""
    ocr = _get_ocr()
    if ocr is None:
        return {"raw_lines": [], "matched_char_ids": [], "stats": {}, "skill_levels": {}}

    work = pil_img.convert("RGB")
    w, h = work.size
    if max(w, h) > 1280:
        scale = 1280.0 / max(w, h)
        work = work.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)

    try:
        result, _ = ocr(np.asarray(work))
    except Exception:
        return {"raw_lines": [], "matched_char_ids": [], "stats": {}, "skill_levels": {}}

    ocr_items = [(item[0], str(item[1]).strip()) for item in (result or []) if len(item) >= 2 and str(item[1]).strip()]
    lines = [t for _, t in ocr_items]
    norm_lines = [_norm(t) for t in lines]
    joined = " | ".join(lines)
    joined_low = joined.lower()
    norm_joined = _norm(joined)

    detected_ui_game = _detect_ui_game(norm_joined, joined_low)
    skill_levels = _extract_skill_levels(ocr_items)

    # 1. Match character name, equipped signature weapon, or equipped gear set across DB
    all_chars = _get_char_lookup()
    candidate_chars = [c for c in all_chars if (not detected_ui_game or c["game_id"] == detected_ui_game)]
    matched_ids: List[str] = []
    mc_fallback_ids: List[str] = []
    weapon_char_ids: List[str] = []
    matched_weapon: Optional[str] = None
    matched_sets: List[str] = []

    sorted_chars = sorted(candidate_chars, key=lambda c: len(c["name"]), reverse=True)
    for c in sorted_chars:
        cname = c["name"].lower()
        cnorm = _norm(c["name"])
        if len(cname) < 3:
            continue
        is_mc = "rover" in cname or "traveler" in cname
        if is_mc and c.get("element"):
            base = "rover" if "rover" in cname else "traveler"
            el = c["element"].lower()
            if re.search(rf"(?<![a-z0-9]){base}(?![a-z0-9])", joined_low) and re.search(
                rf"(?<![a-z0-9]){re.escape(el)}(?![a-z0-9])", joined_low
            ):
                mc_fallback_ids.append(c["id"])
        elif (
            re.search(rf"(?<![a-z0-9]){re.escape(cname)}(?![a-z0-9])", joined_low)
            or any(
                ln in (cnorm, f"by{cnorm}")
                or (len(cnorm) >= 5 and bool(re.search(rf"(?:^|by){re.escape(cnorm)}$", ln)))
                for ln in norm_lines
            )
            or (len(cnorm) >= 6 and bool(re.search(rf"equippedin(?:the)?mainslotby{re.escape(cnorm)}", norm_joined)))
        ):
            matched_ids.append(c["id"])

        b = c.get("build") or {}
        for w_entry in (b.get("bis_weapons") or []) + (b.get("f2p_weapons") or []):
            wn = (w_entry.get("name") or "").strip()
            wn_norm = _norm(wn)
            if len(wn_norm) >= 8 and wn_norm in norm_joined:
                if not matched_weapon:
                    matched_weapon = wn
                if "Signature" in (w_entry.get("note") or "") or (b.get("bis_weapons") and wn == b["bis_weapons"][0].get("name")):
                    if c["id"] not in weapon_char_ids:
                        weapon_char_ids.append(c["id"])

        for g_entry in (b.get("gear_sets") or []) + (b.get("planar_sets") or []):
            gn = (g_entry.get("name") or "").strip()
            gn_norm = _norm(gn)
            if len(gn_norm) >= 8 and gn_norm in norm_joined and gn not in matched_sets:
                matched_sets.append(gn)

    # Only treat a signature weapon as an unambiguous 1-to-1 match when exactly 1 character owns it!
    weapon_hint_ids: List[str] = []
    if len(weapon_char_ids) == 1:
        if weapon_char_ids[0] not in matched_ids:
            matched_ids.append(weapon_char_ids[0])
    elif len(weapon_char_ids) > 1:
        weapon_hint_ids = weapon_char_ids

    # Only fall back to Rover/Traveler text match when no specific non-MC character matched on screen
    if not matched_ids and mc_fallback_ids:
        matched_ids.extend(mc_fallback_ids)

    # 2. Extract Level, Gear Plus (+25/+20/+15), Set Count (5/5, 4/4), Rank & Core Build Stats
    parsed_stats: Dict[str, float] = {}
    lv_ratio_m = re.search(r"lv\.?\s*(\d{1,2})\s*/\s*(90|80|70|60|50)\b", joined_low)
    if lv_ratio_m:
        parsed_stats["level"] = float(lv_ratio_m.group(1))
        parsed_stats["level_cap"] = float(lv_ratio_m.group(2))
    else:
        lv_m = re.search(r"\b(?:lv\.?|level)\s*[:.]?\s*(\d{1,2})\b", joined_low)
        if lv_m and not skill_levels:
            parsed_stats["level"] = float(lv_m.group(1))

    plus_levels = [int(p) for p in re.findall(r"\+(12|15|16|20|25)\b", joined_low)]
    if plus_levels:
        parsed_stats["gear_max_plus"] = float(max(plus_levels))
        parsed_stats["gear_count_maxed"] = float(sum(1 for p in plus_levels if p in (15, 20, 25)))

    set_pc_matches = re.findall(r"\((\d)\s*/\s*(\d)\)", joined_low)
    if set_pc_matches:
        best_eq, best_tot = max(
            ((int(eq), int(tot)) for eq, tot in set_pc_matches if 1 <= int(eq) <= int(tot) <= 6),
            key=lambda x: (x[1], x[0]),
            default=(0, 0),
        )
        if best_tot > 0:
            parsed_stats["set_pieces_equipped"] = float(best_eq)
            parsed_stats["set_pieces_total"] = float(best_tot)

    rank_m = re.search(r"(?:rank|superimposition|refinement|r)\s*([1-5])\b", joined_low)
    if rank_m and any(k in norm_joined for k in ("weapon", "lightcone", "wengine", "rank1", "rank2")):
        parsed_stats["weapon_rank"] = float(rank_m.group(1))

    def _find_stat(patterns: List[str]) -> Optional[float]:
        for pat in patterns:
            m = re.search(pat, joined_low)
            if m:
                try:
                    return float(m.group(1).replace(",", ""))
                except ValueError:
                    continue
        return None

    cr = _find_stat([r"crit\.?\s*rate[^0-9]{0,14}(\d{1,3}(?:\.\d+)?)\s*%?"])
    if cr is not None and 0 < cr <= 150:
        parsed_stats["crit_rate"] = cr

    cd = _find_stat([r"crit\.?\s*dmg[^0-9]{0,14}(\d{2,3}(?:\.\d+)?)\s*%?"])
    if cd is not None and 20 <= cd <= 450:
        parsed_stats["crit_dmg"] = cd

    atk = _find_stat([r"\batk\b[^0-9]{0,12}(\d{3,4}(?:,\d{3})?)"])
    if atk is not None and 150 <= atk <= 9999:
        parsed_stats["atk"] = atk

    hp = _find_stat([r"\bhp\b[^0-9]{0,12}(\d{4,5}(?:,\d{3})?)"])
    if hp is not None and 1500 <= hp <= 99999:
        parsed_stats["hp"] = hp

    spd = _find_stat([r"\b(?:spd|speed)\b[^0-9]{0,10}(\d{2,3}(?:\.\d+)?)"])
    if spd is not None and 80 <= spd <= 250:
        parsed_stats["spd"] = spd

    er = _find_stat([r"energy\s*(?:regen|recharge|rate)[^0-9]{0,14}(\d{1,3}(?:\.\d+)?)\s*%?"])
    if er is not None and 5 <= er <= 350:
        parsed_stats["energy_regen"] = er

    screen_type = _detect_screen_type(norm_joined, joined_low, skill_levels, matched_weapon, matched_sets)

    return {
        "raw_lines": lines[:45],
        "matched_char_ids": matched_ids[:5],
        "weapon_hint_ids": weapon_hint_ids[:6],
        "detected_ui_game": detected_ui_game,
        "screen_type": screen_type,
        "stats": parsed_stats,
        "skill_levels": {k: [v[0], v[1]] for k, v in skill_levels.items()},
        "matched_weapon": matched_weapon,
        "matched_gear_sets": matched_sets[:3],
        "has_build_text": bool(parsed_stats or skill_levels or matched_weapon or matched_sets or len(lines) >= 3),
    }


def _extract_target_number(target_str: str) -> Optional[float]:
    nums = re.findall(r"\d+(?:\.\d+)?", str(target_str))
    if not nums:
        return None
    try:
        return float(nums[0])
    except ValueError:
        return None


def _skill_priority_rank(skill_name: str, priority_list: List[Dict[str, str]]) -> Tuple[int, str]:
    sn = _norm(skill_name)
    aliases = {
        "resliberation": "resonanceliberation",
        "resskill": "resonanceskill",
        "basicattack": "normalattack",
        "normalattack": "normalattack",
        "forte": "fortecircuit",
        "intro": "introskill",
    }
    sn_canon = aliases.get(sn, sn)
    for idx, sp in enumerate(priority_list):
        pn = _norm(sp.get("skill", ""))
        pn_canon = aliases.get(pn, pn)
        if sn_canon in pn_canon or pn_canon in sn_canon or (
            ("liberation" in sn and "liberation" in pn)
            or ("forte" in sn and "forte" in pn)
            or ("skill" in sn and "skill" in pn and "intro" not in sn and "intro" not in pn and "core" not in sn and "core" not in pn)
            or ("burst" in sn and "burst" in pn)
            or ("ultimate" in sn and "ultimate" in pn)
            or ("core" in sn and "core" in pn)
        ):
            return idx + 1, sp.get("priority", f"#{idx + 1}")
    if "intro" in sn or "dodge" in sn:
        return 5, "Low / Optional"
    return 4, "Optional"


def generate_build_upgrade_advice(
    char: Dict[str, Any],
    ocr_info: Optional[Dict[str, Any]] = None,
    user_question: str = "",
) -> str:
    """Screen-aware, build-aware advice across all 4 games (WuWa, HSR, ZZZ, GI)."""
    gid = char["game_id"]
    gear_label, skill_label, weapon_label, max_lv, dupe_label = GAME_GEAR_TERMS.get(
        gid, ("Gear Sets", "Skills", "Weapon", 90, "Dupes")
    )
    b = char.get("build") or {}
    bis = b.get("bis_weapons") or []
    f2p = b.get("f2p_weapons") or []
    gears = b.get("gear_sets") or []
    planars = b.get("planar_sets") or []
    main_stats = b.get("main_stats") or {}
    substats = b.get("substats") or []
    targets = b.get("endgame_targets") or char.get("stats") or {}
    skills_prio = b.get("skill_priority") or []
    dupe_recs = b.get("dupe_recommendations") or []
    dupes_all = b.get("dupes") or []

    info = ocr_info or {}
    ocr_stats = info.get("stats") or {}
    skill_levels = info.get("skill_levels") or {}
    screen_type = info.get("screen_type") or "stats_overview"
    matched_weapon = info.get("matched_weapon")
    matched_sets = info.get("matched_gear_sets") or []
    lines_joined = " ".join(info.get("raw_lines") or []).lower()
    q_low = (user_question or "").lower()

    out: List[str] = [
        f"### Build Scan & Upgrade Advice: {char['name']} ({gid.upper()})",
        f"**Tier:** `{char.get('tier', 'T1')}` · **Element:** `{char.get('element') or 'Adaptive'}` · **Role:** `{char.get('role') or char.get('weapon_type') or 'Combatant'}` · **Screen:** `{screen_type.replace('_', ' ').title()}`",
        "",
    ]

    # SECTION 1: TALENT / FORTE / TRACE / CORE SKILL TREE ANALYSIS
    if screen_type == "talent_tree" and skill_levels:
        out.append(f"**1. {skill_label} Progress Verdict**")
        unmaxed: List[Tuple[int, str, int, int, str]] = []
        maxed_list: List[str] = []
        for sname, pair in skill_levels.items():
            cur, mx = int(pair[0]), int(pair[1])
            rank_i, prio_tag = _skill_priority_rank(sname, skills_prio)
            if cur >= mx or (mx >= 10 and cur >= 10):
                maxed_list.append(f"`{sname}` ({cur}/{mx})")
            else:
                unmaxed.append((rank_i, sname, cur, mx, prio_tag))

        if not unmaxed:
            out.append(
                f"- **Maxed & Endgame Ready:** All detected {skill_label.lower()} are already at max (`{', '.join(maxed_list)}`). "
                f"{char['name']} is completely ready for endgame content on skill levels — shift stamina/resin into Echo/Relic substats and team supports!"
            )
        else:
            if maxed_list:
                out.append(f"- **Already Maxed:** {', '.join(maxed_list)} ✅")
            unmaxed.sort(key=lambda x: (x[0], -x[2]))
            must_max = []
            optional_skip = []
            for rank_i, sname, cur, mx, prio_tag in unmaxed:
                if rank_i <= 3 or (cur < 9 and rank_i <= 4 and "intro" not in sname.lower()):
                    must_max.append(f"**{sname}** (`Lv.{cur}/{mx}`, `{prio_tag}`)")
                else:
                    optional_skip.append(f"**{sname}** (`Lv.{cur}/{mx}`, `{prio_tag}`)")
            if must_max:
                out.append(
                    f"- **Recommended to Max Next:** Push {' → '.join(must_max)} to `{unmaxed[0][3]}/{unmaxed[0][3]}` (high DPS/rotation impact)."
                )
            if optional_skip:
                out.append(
                    f"- **Optional / Can Leave As-Is:** {', '.join(optional_skip)} contribute minimal total team DPS compared to core skills — only max if you want full completion or have extra mats."
                )
    else:
        out.append(f"**1. What to Level Up ({skill_label})**")
        detected_lv = ocr_stats.get("level")
        if detected_lv is not None:
            if detected_lv < max_lv and screen_type != "weapon":
                out.append(
                    f"- **Character Level:** Detected `Lv. {int(detected_lv)}` → Level up to **`Lv. {max_lv}`** for base stats and minor traces."
                )
            elif screen_type == "weapon":
                cap = int(ocr_stats.get("level_cap") or max_lv)
                if detected_lv >= cap:
                    out.append(f"- **Equipped {weapon_label}:** `{matched_weapon or 'Weapon'}` is **MAXED (`Lv. {int(detected_lv)}/{cap}`)** ✅")
                else:
                    out.append(f"- **Equipped {weapon_label}:** `{matched_weapon or 'Weapon'}` is `Lv. {int(detected_lv)}/{cap}` → Upgrade it to `{cap}/{cap}` first for guaranteed flat ATK & sub-stat scaling.")
            else:
                out.append(f"- **Character Level:** Already at `Lv. {int(detected_lv)}` (Endgame Ready).")
        if skills_prio:
            priority_str = " → ".join(f"**{s['skill']}** (`{s['priority']}`)" for s in skills_prio[:4])
            out.append(f"- **Talent / Trace Priority:** {priority_str}")

    # SECTION 2: GEAR SET & STAT EVALUATION (DISTINGUISHES GEAR-ONLY BONUS VS FULL BUILD)
    is_gear_bonus_screen = screen_type == "gear_set"
    has_cr_cd = ("crit_rate" in ocr_stats or "crit_dmg" in ocr_stats) and screen_type != "weapon"
    if is_gear_bonus_screen or has_cr_cd or matched_sets:
        out.append("")
        out.append(f"**2. {gear_label} & Stat Check**")
        rec_set_names = [g["name"] for g in gears]
        equipped_rec = [s for s in matched_sets if any(_norm(s) == _norm(r) for r in rec_set_names)]
        plus_max = ocr_stats.get("gear_max_plus")
        pc_eq = ocr_stats.get("set_pieces_equipped")
        pc_tot = ocr_stats.get("set_pieces_total")

        if is_gear_bonus_screen:
            set_desc = f"`{matched_sets[0]}`" if matched_sets else f"your current {gear_label.lower()} set"
            pc_badge = f" ({int(pc_eq)}/{int(pc_tot)})" if (pc_eq and pc_tot) else ""
            plus_badge = f" at `+{int(plus_max)}`" if plus_max else ""
            if equipped_rec or matched_sets:
                out.append(
                    f"- **Set Status:** {set_desc}{pc_badge}{plus_badge} is **all set** (`BiS / Recommended Set` ✅) and definitely **doable for endgame**."
                )
            elif gears:
                out.append(f"- **Target Set:** Aim for `{gears[0]['name']}` ({gears[0].get('pieces', 'Full Set')}).")

            cr = ocr_stats.get("crit_rate")
            cd = ocr_stats.get("crit_dmg")
            er = ocr_stats.get("energy_regen")
            if cr is not None or cd is not None:
                # Gear bonus CR (~25-40% from 4-cost/substats) & gear bonus CD (~50-130%, or total 125%+ in Echo view)
                crit_notes = []
                if cr is not None:
                    if cr < 42.0:
                        crit_notes.append(f"CRIT Rate bonus `{cr}%` is usable/doable, though pushing higher CRIT Rate rolls improves consistency")
                    else:
                        crit_notes.append(f"CRIT Rate bonus `{cr}%` is strong")
                if cd is not None:
                    if cd < 140.0:
                        crit_notes.append(f"CRIT DMG `{cd}%` is doable right now, but fishing for double-CRIT substats would boost burst ceiling noticeably")
                    else:
                        crit_notes.append(f"CRIT DMG `{cd}%` is well-rolled")
                er_txt = f" · ER `{er}%`" if er is not None else ""
                out.append(f"- **CRIT & Substat Verdict:** {' ; '.join(crit_notes)}{er_txt}.")
        else:
            for k, target_val in targets.items():
                kl = k.lower()
                t_num = _extract_target_number(target_val)
                if t_num is None:
                    continue
                if "crit rate" in kl and "crit_rate" in ocr_stats:
                    cur = ocr_stats["crit_rate"]
                    out.append(
                        f"- **CRIT Rate (`{cur}%` vs `{target_val}`):** "
                        + ("Meets endgame target ✅" if cur >= t_num else f"Needs higher CRIT Rate rolls in {gear_label.lower()}.")
                    )
                elif "crit dmg" in kl and "crit_dmg" in ocr_stats:
                    cur = ocr_stats["crit_dmg"]
                    out.append(
                        f"- **CRIT DMG (`{cur}%` vs `{target_val}`):** "
                        + ("Meets endgame target ✅" if cur >= t_num else "Prioritize double-CRIT substats for higher CRIT DMG.")
                    )
                elif ("spd" in kl or "speed" in kl) and "spd" in ocr_stats:
                    cur = ocr_stats["spd"]
                    out.append(
                        f"- **SPD (`{cur}` vs `{target_val}`):** "
                        + ("Hits breakpoint ✅" if cur >= t_num else "Add SPD Boots or SPD substat rolls.")
                    )
                elif "energy" in kl and "energy_regen" in ocr_stats:
                    cur = ocr_stats["energy_regen"]
                    if gid == "wuwa" and cur < 80:
                        # WuWa gear-screen ER starts from +0% bonus
                        out.append(f"- **Energy Regen Bonus:** `+{cur}%` from gear toward `120%+` total ER.")
                    else:
                        out.append(
                            f"- **Energy Regen (`{cur}%` vs `{target_val}`):** "
                            + ("Sufficient uptime ✅" if cur >= t_num else "Add Energy Regen/Recharge rolls for smooth burst rotations.")
                        )

    # SECTION 3: EQUIPPED GEAR / RECOMMENDED SETS & MAIN STATS
    out.append("")
    out.append(f"**3. Optimal {gear_label} & Stats**")
    if gears:
        for g in gears[:2]:
            eq_tag = " *(Equipped ✅)*" if any(_norm(g["name"]) in _norm(lines_joined) or _norm(g["name"]) == _norm(s) for s in matched_sets) else ""
            out.append(f"- **Recommended Set:** `{g['name']}` ({g.get('pieces', 'Full Set')}){eq_tag}")
    if planars:
        for p in planars[:2]:
            out.append(f"- **Planar Ornament:** `{p['name']}` ({p.get('pieces', '2-Pc')})")
    if main_stats:
        out.append("- **Main Stats:** " + " · ".join(f"**{k}:** {v}" for k, v in main_stats.items()))
    if substats:
        out.append(f"- **Substat Priority:** `{' > '.join(substats)}`")

    # SECTION 4: WEAPON / LIGHT CONE / W-ENGINE ANALYSIS
    if bis or f2p or matched_weapon:
        out.append("")
        out.append(f"**4. {weapon_label} Check**")
        if matched_weapon:
            is_bis = any(_norm(matched_weapon) == _norm(w["name"]) for w in bis)
            is_top_sig = bis and _norm(matched_weapon) == _norm(bis[0]["name"])
            if is_top_sig:
                out.append(
                    f"- **Signature Equipped:** You already have **{char['name']}'s Signature (`{matched_weapon}`)**! "
                    f"Further {weapon_label.lower()} pulls are low priority compared to Artifacts/Echoes or key {dupe_label.split(' ')[0]}."
                )
            elif is_bis:
                out.append(f"- **Strong 5★ Equipped:** `{matched_weapon}` is already top-tier BiS on {char['name']}.")
            else:
                top_w = bis[0]["name"] if bis else "Signature 5★"
                out.append(f"- **Equipped:** `{matched_weapon}` — solid for now; upgrade goal is **`{top_w}`**.")
        else:
            if bis:
                out.append(f"- **Best-in-Slot:** " + " / ".join(f"**{w['name']}** (`{w.get('tier', '5★')}`)" for w in bis[:2]))
            if f2p:
                out.append(f"- **Accessible / F2P:** " + " / ".join(f"**{w['name']}** (`{w.get('tier', '4★')}`)" for w in f2p[:2]))

    # SECTION 5: SEQUENCES (WUWA) / EIDOLONS (HSR) / CONSTELLATIONS (GI) / MINDSCAPES (ZZZ)
    want_dupes = (
        screen_type in ("dupes", "weapon")
        or any(k in q_low for k in ("improve", "upgrade", "better", "sequence", "eidolon", "constellation", "mindscape", "dupe", "pull", "next"))
        or bool(dupe_recs)
    )
    if want_dupes and (dupe_recs or dupes_all):
        out.append("")
        out.append(f"**5. Recommended {dupe_label} to Target**")
        recs_to_show = dupe_recs if dupe_recs else [
            {"node": d["node"], "name": d["name"], "priority": "Recommended", "reason": d["effect"]}
            for d in dupes_all[:2]
        ]
        for rec in recs_to_show[:2]:
            out.append(f"- **`{rec['node']}` — {rec['name']}** (*{rec['priority']}*): {rec['reason']}")

    return "\n".join(out)
