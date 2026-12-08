import html as htmllib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import requests

from database import get_character, get_connection, init_db, upsert_character
from vision_engine import build_portrait_index

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

GAME_PATHS = {
    "wuwa": "wuthering-waves",
    "hsr": "star-rail",
    "zzz": "zenless",
    "gi": "genshin-impact",
}

FANDOM_APIS = {
    "wuwa": "https://wutheringwaves.fandom.com/api.php",
    "hsr": "https://honkai-star-rail.fandom.com/api.php",
    "zzz": "https://zenless-zone-zero.fandom.com/api.php",
    "gi": "https://genshin-impact.fandom.com/api.php",
}

TIER_ORDER = ["T0", "T0.5", "T1", "T1.5", "T2", "T3"]


def _clean_text(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw)
    txt = htmllib.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _normalize_prydwen_img(raw_src: str) -> str:
    if not raw_src:
        return ""
    src = htmllib.unescape(raw_src.strip()).split(" ")[0]
    if src.startswith("/_next/image"):
        qs = parse_qs(urlparse(src).query)
        if "url" in qs and qs["url"]:
            return unquote(qs["url"][0])
    if src.startswith("//"):
        return "https:" + src
    if src.startswith("/"):
        return "https://www.prydwen.gg" + src
    return src


_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)


def _fetch(url: str, timeout: int = 12) -> Optional[str]:
    try:
        r = _SESSION.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.text
    except Exception:
        pass
    return None


def _parse_roster_cards(game_id: str, html_text: str) -> List[Dict[str, Any]]:
    path = GAME_PATHS[game_id]
    results: List[Dict[str, Any]] = []
    seen_slugs = set()

    if game_id == "gi":
        # <a class="pw-card avatar-card rarity-5 element-geo" href="/genshin-impact/characters/albedo">
        pattern = re.compile(
            r'<a[^>]+class="([^"]*avatar-card[^"]*)"[^>]+href="/genshin-impact/characters/([^"/]+)"[^>]*>(.*?)</a>',
            re.S,
        )
        for cls_str, slug, inner in pattern.findall(html_text):
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            rarity = 5 if "rarity-5" in cls_str else 4
            el_m = re.search(r"element-([a-zA-Z]+)", cls_str)
            element = el_m.group(1).capitalize() if el_m else ""
            name_m = re.search(r'class="[^"]*card-name[^"]*"[^>]*>(.*?)<', inner, re.S)
            if not name_m:
                name_m = re.search(r'alt="([^"]+)"', inner)
            name = _clean_text(name_m.group(1)) if name_m else slug.replace("-", " ").title()
            img_m = re.search(r'<img[^>]+src="([^"]*cdn\.prydwen\.gg[^"]+)"', inner)
            avatar_url = img_m.group(1) if img_m else ""
            wp_m = re.search(r"weapon_([a-zA-Z]+)\.webp", inner)
            weapon_type = wp_m.group(1).capitalize() if wp_m else ""
            results.append(
                {
                    "id": f"{game_id}-{slug}",
                    "slug": slug,
                    "game_id": game_id,
                    "name": name,
                    "rarity": rarity,
                    "element": element,
                    "weapon_type": weapon_type,
                    "avatar_url": avatar_url,
                }
            )
    else:
        # <div class="pw-card avatar-card"><span><a href="/{path}/characters/{slug}"><div class="avatar pw-card ... rarity-5 ...">
        pattern = re.compile(
            rf'<a[^>]+href="/{path}/characters/([^"/]+)"[^>]*>(.*?)</a>',
            re.S,
        )
        for slug, inner in pattern.findall(html_text):
            if "avatar" not in inner or slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            rarity = 4
            if "rarity-5" in inner or "rarity-S" in inner:
                rarity = 5
            elif "rarity-4" in inner or "rarity-A" in inner:
                rarity = 4

            name_m = re.search(r'class="emp-name"[^>]*>(.*?)<', inner, re.S)
            if not name_m:
                name_m = re.search(r'<img[^>]+alt="([^"]+)"', inner)
            name = _clean_text(name_m.group(1)) if name_m else slug.replace("-", " ").title()

            img_m = re.search(r'<img[^>]+src="([^"]*cdn\.prydwen\.gg/images/[^"]+)"', inner)
            avatar_url = img_m.group(1) if img_m else ""

            # Element extraction
            element = ""
            el_block = re.search(r'floating-element.*?</span', inner, re.S)
            search_area = el_block.group(0) if el_block else inner
            el_icon = re.search(r'element_([a-zA-Z]+)', search_area)
            if el_icon:
                element = el_icon.group(1).capitalize()
            else:
                el_alt = re.search(r'floating-element[^>]*>.*?<img[^>]+alt="([^"]+)"', inner, re.S)
                if el_alt:
                    alt_txt = el_alt.group(1).strip()
                    # ZZZ has "Alice Physical element"
                    m_zzz = re.search(r"(Physical|Fire|Ice|Electric|Ether|Frost|Auric Ink)", alt_txt, re.I)
                    element = m_zzz.group(1).title() if m_zzz else alt_txt.split()[0]

            results.append(
                {
                    "id": f"{game_id}-{slug}",
                    "slug": slug,
                    "game_id": game_id,
                    "name": name,
                    "rarity": rarity,
                    "element": element,
                    "weapon_type": "",
                    "avatar_url": avatar_url,
                }
            )
    return results


def _parse_tier_list(game_id: str, html_text: str) -> Dict[str, Dict[str, str]]:
    """Return {slug: {'tier': 'T0', 'role': 'DPS'}} from Prydwen tier list."""
    path = GAME_PATHS[game_id]
    info: Dict[str, Dict[str, str]] = {}

    # Find tier markers
    markers = list(re.finditer(r'class="tier-rating[^"]*"[^>]*>.*?>(T[0-3](?:\.5)?)<', html_text, re.S))
    if not markers:
        markers = list(re.finditer(r'>(T[0-3](?:\.5)?)<', html_text))

    for idx, m in enumerate(markers):
        tier = m.group(1)
        start = m.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(html_text)
        chunk = html_text[start:end]

        # Split by column classes if available (dps, debuffer, amplifier, support, sustain)
        col_matches = list(re.finditer(r'class="[^"]*\b(dps|sub-dps|debuffer|amplifier|support|sustain|stun|anomaly|defense|hybrid)\b[^"]*"', chunk, re.I))
        links = list(re.finditer(rf'href="/{path}/characters/([^"/]+)"', chunk))
        for lk in links:
            slug = lk.group(1)
            role = ""
            # nearest preceding column marker
            for cm in col_matches:
                if cm.start() < lk.start():
                    role = cm.group(1).replace("-", " ").title()
            if slug not in info:
                info[slug] = {"tier": tier, "role": role or "Combatant"}
    return info


def _extract_section(html_text: str, start_markers: List[str], max_len: int = 12000) -> str:
    for m in start_markers:
        idx = html_text.find(m)
        if idx != -1:
            return html_text[idx : idx + max_len]
    return ""


def _parse_character_page(game_id: str, slug: str, name: str, html_text: str) -> Dict[str, Any]:
    """Extract deep build, weapons, gear sets, stats, skills, rotation, and teams from Prydwen HTML."""
    weapon_type = ""
    role = ""
    rarity = None
    element = ""

    # 1. Intro metadata
    intro = _extract_section(html_text, ['class="character-intro', 'Best guide and build for'], 2500)
    if intro:
        intro_txt = _clean_text(intro)
        if "5 ★" in intro_txt or "5★" in intro_txt or "S-Rank" in intro_txt or "is an S rank" in intro_txt:
            rarity = 5
        elif "4 ★" in intro_txt or "4★" in intro_txt or "A-Rank" in intro_txt or "is an A rank" in intro_txt:
            rarity = 4

        if game_id == "wuwa":
            m = re.search(r"from the\s+([A-Za-z]+)\s+element\s+who uses the\s+([A-Za-z]+)", intro_txt)
            if m:
                element, weapon_type = m.group(1), m.group(2)
        elif game_id == "hsr":
            m = re.search(r"Path of\s+(?:The\s+)?([A-Za-z]+)", intro_txt, re.I)
            if m:
                weapon_type = m.group(1)
            else:
                pm = re.search(r"\b(Destruction|The Hunt|Hunt|Erudition|Harmony|Nihility|Preservation|Abundance|Remembrance)\b", html_text[:18000])
                if pm:
                    weapon_type = pm.group(1)
            el_m = re.search(r"\b(Physical|Fire|Ice|Lightning|Wind|Quantum|Imaginary)\b", intro_txt)
            if el_m:
                element = el_m.group(1)
        elif game_id == "zzz":
            m = re.search(r"with the\s+([A-Za-z\s]+?)\s+attribute\s+who belongs to the\s+([A-Za-z]+)\s+Specialty", intro_txt)
            if m:
                element, weapon_type = m.group(1).strip(), m.group(2).strip()
        elif game_id == "gi":
            m = re.search(r"\b(Pyro|Hydro|Anemo|Electro|Dendro|Cryo|Geo)\b.*?\b(Sword|Claymore|Polearm|Catalyst|Bow)\b", intro_txt)
            if m:
                element, weapon_type = m.group(1), m.group(2)

    # Role tags from tier or combat role
    for r_cand in ["Main DPS", "Sub-DPS", "DPS", "Amplifier", "Support", "Sustain", "Healer", "Shielder", "Anomaly", "Stun", "Buffer", "Debuffer"]:
        if re.search(rf'\b{re.escape(r_cand)}\b', intro[:1800] if intro else ""):
            role = r_cand
            break

    # 2. Weapons / Light Cones / W-Engines (with icon_url!)
    bis_weapons: List[Dict[str, str]] = []
    f2p_weapons: List[Dict[str, str]] = []
    seen_w = set()

    def _add_weapon(wname: str, is_top: bool, tier_lbl: str, icon_url: str) -> None:
        wname = _clean_text(wname)
        if not wname or wname.lower() == name.lower() or wname in seen_w:
            return
        if any(bad in wname.lower() for bad in ["element", "slot_", "stat_"]):
            return
        seen_w.add(wname)
        entry = {
            "name": wname,
            "tier": tier_lbl,
            "note": "Signature / BiS Tier" if len(bis_weapons) == 0 and is_top else ("Strong Alternative" if is_top else "Accessible / F2P Option"),
            "icon_url": _normalize_prydwen_img(icon_url),
        }
        if is_top and len(bis_weapons) < 3:
            bis_weapons.append(entry)
        elif len(f2p_weapons) < 3:
            f2p_weapons.append(entry)

    if game_id == "wuwa":
        wp_sec = _extract_section(html_text, ["Best Weapons", "Best weapons"], 22000) or html_text
        for rar, img_tag in re.findall(r'<div[^>]+class="[^"]*ww-weapon-image[^"]*rarity-([345])[^"]*"[^>]*>(.*?)</div>', wp_sec, re.S):
            alt_m = re.search(r'alt="([^"]+)"', img_tag)
            src_m = re.search(r'src="([^"]+)"', img_tag) or re.search(r'srcSet="([^"]+)"', img_tag)
            if alt_m:
                _add_weapon(alt_m.group(1), rar == "5", f"{rar}★", src_m.group(1) if src_m else "")
    elif game_id == "zzz":
        wp_sec = _extract_section(html_text, ["Best W-Engines", "Best Weapons"], 22000) or html_text
        for rar, img_tag in re.findall(r'<div[^>]+class="[^"]*zzz-icon[^"]*rarity-([SAB])[^"]*"[^>]*>(.*?)</div>', wp_sec, re.S):
            alt_m = re.search(r'alt="([^"]+)"', img_tag)
            src_m = re.search(r'srcSet="([^"]+)"', img_tag) or re.search(r'src="([^"]+)"', img_tag)
            if alt_m:
                _add_weapon(alt_m.group(1), rar == "S", f"{rar}-Rank", src_m.group(1) if src_m else "")
    elif game_id == "hsr":
        for rar, src, wname in re.findall(
            r'<span class="hsr-gear-icon"[^>]*data-rarity="([345])"[^>]*><img[^>]+src="([^"]+/light-cones/[^"]+)"[^>]*></span>\s*<a class="hsr-gear-name"[^>]*href="/star-rail/light-cones/[^"]+"[^>]*>(.*?)</a>',
            html_text,
            re.S,
        ):
            _add_weapon(wname, rar == "5", f"{rar}★", src)
    elif game_id == "gi":
        wp_sec = _extract_section(html_text, ["Top Weapons", "Best Weapons", "Best weapons"], 25000) or html_text
        for cls_rar, src, wname in re.findall(
            r'<div class="usage-row\s*([^"]*)"[^>]*><img[^>]+src="([^"]+/weapons/[^"]+)"[^>]*><span><a[^>]+href="/genshin-impact/weapons/[^"]+"[^>]*>(.*?)</a>',
            wp_sec,
            re.S,
        ):
            is_five = "five" in cls_rar or "5" in cls_rar
            tier_lbl = "5★" if is_five else ("3★" if "three" in cls_rar else "4★")
            _add_weapon(wname, is_five, tier_lbl, src)
        if not bis_weapons and not f2p_weapons:
            for src, wname in re.findall(r'<img[^>]+src="([^"]+/weapons/[^"]+)"[^>]*>.*?<a[^>]+href="/genshin-impact/weapons/[^"]+"[^>]*>(.*?)</a>', wp_sec, re.S):
                _add_weapon(wname, len(bis_weapons) < 2, "Recommended", src)

    # 3. Gear Sets (Echoes / Relics / Drive Discs / Artifacts with icon_url!)
    gear_sets: List[Dict[str, str]] = []
    planar_sets: List[Dict[str, str]] = []
    seen_g = set()

    def _add_gear(sname: str, icon_url: str, target_list: List[Dict[str, str]], pieces: str) -> None:
        sname = _clean_text(sname)
        if not sname or sname.lower() in {"set", "icon", name.lower()} or sname in seen_g:
            return
        seen_g.add(sname)
        if len(target_list) < 3:
            target_list.append(
                {
                    "name": sname,
                    "pieces": pieces,
                    "note": "Recommended Set",
                    "icon_url": _normalize_prydwen_img(icon_url),
                }
            )

    if game_id == "hsr":
        for src, sname in re.findall(
            r'<span class="hsr-gear-icon"[^>]*><img[^>]+src="([^"]+/relics/[^"]+)"[^>]*></span>\s*<a class="hsr-gear-name"[^>]*href="/star-rail/relic-sets/[^"]+"[^>]*>(.*?)</a>',
            html_text,
            re.S,
        ):
            _add_gear(sname, src, gear_sets, "4-Pc / Mix")
        for src, sname in re.findall(
            r'<span class="hsr-gear-icon"[^>]*><img[^>]+src="([^"]+/relics/[^"]+)"[^>]*></span>\s*<a class="hsr-gear-name"[^>]*href="/star-rail/planar-ornaments/[^"]+"[^>]*>(.*?)</a>',
            html_text,
            re.S,
        ):
            _add_gear(sname, src, planar_sets, "2-Pc Planar")
    elif game_id == "gi":
        art_sec = _extract_section(html_text, ["Most Used Artifact Sets", "Best Artifacts", "Artifacts"], 20000) or html_text
        for src, sname in re.findall(
            r'<div class="usage-row"[^>]*><img[^>]+src="([^"]+/artifacts/[^"]+)"[^>]*><span><a[^>]+href="/genshin-impact/artifacts/[^"]+">([^<]+)</a>',
            art_sec,
            re.S,
        ):
            _add_gear(sname, src, gear_sets, "4-Pc / 2-Pc")
    elif game_id == "zzz":
        for img_tag in re.findall(r'<div[^>]+class="[^"]*zzz-icon[^"]*"[^>]*>(.*?)</div>', html_text, re.S):
            decoded_tag = unquote(img_tag)
            if "/drives/" not in decoded_tag:
                continue
            alt_m = re.search(r'alt="([^"]+)"', img_tag)
            src_m = re.search(r'srcSet="([^"]+)"', img_tag) or re.search(r'src="([^"]+)"', img_tag)
            if alt_m and src_m:
                _add_gear(alt_m.group(1), src_m.group(1), gear_sets, "4-Pc / 2-Pc")
    else:
        gear_sec = _extract_section(
            html_text,
            ["Best Echo Sets", "Best Sets"],
            18000,
        )
        if gear_sec:
            for sname, inner_g in re.findall(r'<div[^>]+class="ww-set-image ([^"]+)"[^>]*>(.*?)</div>', gear_sec, re.S):
                src_m = re.search(r'src="([^"]+)"', inner_g)
                _add_gear(sname, src_m.group(1) if src_m else "", gear_sets, "5-Pc Echo")

    # 4. Main Stats
    main_stats: Dict[str, str] = {}
    ms_sec = _extract_section(
        html_text,
        ["Relic Main Stats", "Artifact main stats", "Echo Main Stats", "Disc Main Stats", "Main Stats"],
        4500,
    )
    if ms_sec:
        ms_txt = _clean_text(ms_sec)
        slot_patterns = {
            "wuwa": ["Cost 4", "Cost 3", "Cost 1", "4-Cost", "3-Cost", "1-Cost"],
            "hsr": ["Body", "Feet", "Planar Sphere", "Link Rope"],
            "zzz": ["Disc 4", "Disc 5", "Disc 6", "Slot 4", "Slot 5", "Slot 6", "Partition 4", "Partition 5", "Partition 6"],
            "gi": ["Sands", "Goblet", "Circlet"],
        }
        slots = slot_patterns.get(game_id, [])
        for idx_s, slot in enumerate(slots):
            # Find slot label followed by stat text up to next slot or Substats
            next_slots = slots[idx_s + 1 :] + ["Substats", "Endgame", "Note"]
            stop_re = "|".join(re.escape(ns) for ns in next_slots)
            m = re.search(rf"{re.escape(slot)}\s*[:\-]?\s*(.{{2,75}}?)(?=\s*(?:{stop_re})|$)", ms_txt, re.I)
            if m:
                val = m.group(1).strip(" |·•")
                if val and len(val) < 80:
                    main_stats[slot] = val

    # 5. Substats
    substats: List[str] = []
    sub_m = re.search(r"Substats:?\s*</span>\s*(?:<!--.*?-->\s*)?(.*?)</p>", html_text, re.S | re.I)
    if not sub_m:
        sub_m = re.search(r"Substats:?\s*</strong>\s*(.*?)</p>", html_text, re.S | re.I)
    if sub_m:
        sub_line = _clean_text(sub_m.group(1))
        parts = re.split(r"\s*(?:>=|>|=|,)\s*", sub_line)
        substats = [p.strip() for p in parts if p.strip() and len(p.strip()) < 45][:6]

    # 6. Endgame Stats & Character Stats
    endgame_targets: Dict[str, str] = {}
    eg_sec = _extract_section(html_text, ["Endgame Stats"], 3500)
    if eg_sec:
        li_matches = re.findall(r"<li><p[^>]*>(.*?)</p>", eg_sec, re.S)
        for li in li_matches[:8]:
            clean_li = _clean_text(li)
            if ":" in clean_li:
                k, v = clean_li.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k and v and len(k) < 35 and len(v) < 55:
                    endgame_targets[k] = v

    # 7. Skill Priority
    skill_priority: List[Dict[str, str]] = []
    sp_sec = _extract_section(html_text, ['class="skill-priority', "Skill Priority", "Skill priority"], 2500)
    if sp_sec:
        sks = re.findall(r'<div class="skill"[^>]*>\s*<p>(.*?)</p>', sp_sec, re.S)
        for i, sk in enumerate(sks[:6]):
            sk_name = _clean_text(sk)
            if sk_name:
                skill_priority.append(
                    {
                        "skill": sk_name,
                        "priority": f"#{i + 1}" if i < 2 else f"Priority {i + 1}",
                    }
                )

    # 8. Rotation / Gameplay
    rotation = ""
    rot_sec = _extract_section(html_text, ["Rotation", "Gameplay and teams", "How to play"], 4000)
    if rot_sec:
        paras = re.findall(r"<p[^>]*>(.*?)</p>", rot_sec, re.S)
        good_paras = [_clean_text(p) for p in paras if len(_clean_text(p)) > 40]
        if good_paras:
            rotation = " ".join(good_paras[:2])[:520]

    # 9. Teams (strictly same-game characters from team-row)
    teams: List[Dict[str, Any]] = []
    team_sec = _extract_section(html_text, ["Best Team", "Teams"], 15000)
    if team_sec:
        rows = re.findall(r'<div class="team-row"[\s\S]{0,3500}?(?=<div class="team-row"|</section|<div class="content-header|$)', team_sec)
        for idx_t, row in enumerate(rows[:4]):
            members = re.findall(r'<img[^>]+alt="([^"]+)"', row)
            dedup: List[str] = []
            for mem in members:
                mem_c = _clean_text(mem)
                if mem_c and mem_c not in dedup and len(dedup) < 4:
                    dedup.append(mem_c)
            if len(dedup) >= 2:
                teams.append(
                    {
                        "name": f"Meta Team {idx_t + 1}" if idx_t > 0 else "Best Meta Team",
                        "members": dedup,
                        "role_notes": f"Core {name} synergy lineup",
                    }
                )

    # 10. Skills summary
    skills: List[Dict[str, str]] = []
    for sp in skill_priority[:5]:
        skills.append(
            {
                "name": sp["skill"],
                "type": sp["priority"],
                "description": f"Core kit ability prioritized at {sp['priority']} for {name}.",
            }
        )

    # 11. Dupes / Eidolons / Sequences / Constellations / Mindscapes
    dupes: List[Dict[str, str]] = []
    if game_id == "wuwa":
        dp_sec = _extract_section(html_text, ["Resonance Chain", "skill-with-coloring dupe"], 28000) or html_text
        blocks = re.findall(
            r'<div class="skill-icon[^"]*">(.*?)</div>\s*<div class="skill-info">\s*<p class="skill-name">(.*?)</p>.*?(?:skill-with-coloring dupe[^"]*">(.*?)</div>\s*</div>|(?=<div class="skill-icon|$))',
            dp_sec,
            re.S,
        )
        for lbl_raw, nm_raw, eff_raw in blocks:
            lbl = _clean_text(re.sub(r"<!--.*?-->", "", lbl_raw))
            if not re.match(r"^S[1-6]$", lbl):
                continue
            dupes.append(
                {
                    "node": lbl,
                    "name": _clean_text(nm_raw) or f"Sequence {lbl}",
                    "effect": _clean_text(eff_raw)[:280],
                }
            )
    elif game_id == "hsr":
        for card in re.findall(r'<article class="hsr-eidolon-card">(.*?)</article>', html_text, re.S):
            lm = re.search(r'<span class="mini-label">\s*(E[1-6])\s*</span>', card)
            hm = re.search(r'<h3>(.*?)</h3>', card, re.S)
            dm = re.search(r'<div class="kit-description">(.*?)</div>', card, re.S)
            if lm:
                dupes.append(
                    {
                        "node": lm.group(1),
                        "name": _clean_text(hm.group(1)) if hm else lm.group(1),
                        "effect": _clean_text(dm.group(1))[:280] if dm else "",
                    }
                )
    elif game_id == "zzz":
        dp_sec = _extract_section(html_text, ["talents eidolons", "Mindscapes"], 28000) or html_text
        blocks = re.findall(
            r'<div class="skill-icon[^"]*">\s*(M[1-6])\s*</div>\s*<div class="skill-info">\s*<p class="skill-name">(.*?)</p>.*?<div class="skill-with-coloring[^"]*">(.*?)</div>\s*</div>',
            dp_sec,
            re.S,
        )
        for lbl, nm_raw, eff_raw in blocks:
            dupes.append(
                {
                    "node": lbl,
                    "name": _clean_text(nm_raw) or f"Mindscape {lbl}",
                    "effect": _clean_text(eff_raw)[:280],
                }
            )
    elif game_id == "gi":
        for card in re.findall(r'<article class="genshin-kit-card constellation-database-card">(.*?)</article>', html_text, re.S):
            lm = re.search(r'<span class="mini-label">\s*(C[1-6])\s*</span>', card)
            hm = re.search(r'<h3>(.*?)</h3>', card, re.S)
            dm = re.search(r'<div class="genshin-rte kit-description">(.*?)</div>', card, re.S)
            if lm:
                dupes.append(
                    {
                        "node": lm.group(1),
                        "name": _clean_text(hm.group(1)) if hm else lm.group(1),
                        "effect": _clean_text(dm.group(1))[:280] if dm else "",
                    }
                )

    dupe_recommendations = _rank_dupe_recommendations(game_id, dupes)

    return {
        "rarity": rarity,
        "element": element,
        "weapon_type": weapon_type,
        "role": role,
        "stats": endgame_targets,
        "skills": skills,
        "build": {
            "bis_weapons": bis_weapons,
            "f2p_weapons": f2p_weapons,
            "gear_sets": gear_sets,
            "planar_sets": planar_sets,
            "main_stats": main_stats,
            "substats": substats,
            "endgame_targets": endgame_targets,
            "skill_priority": skill_priority,
            "rotation": rotation,
            "dupes": dupes[:6],
            "dupe_recommendations": dupe_recommendations,
        },
        "teams": teams,
    }


def _rank_dupe_recommendations(game_id: str, dupes: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Score Sequences / Eidolons / Constellations / Mindscapes to surface best value stopping points."""
    if not dupes:
        return []
    term_map = {
        "wuwa": "Resonance Chain",
        "hsr": "Eidolon",
        "zzz": "Mindscape",
        "gi": "Constellation",
    }
    term = term_map.get(game_id, "Upgrade")
    high_value_kw = (
        "ignore", "def", "res", "crit", "amplif", "vulnerability", "energy", "cooldown",
        "all allies", "stack", "additional", "immediately", "team", "dmg dealt", "dmg taken",
    )
    scored: List[Tuple[float, int, Dict[str, str]]] = []
    for d in dupes[:6]:
        node = d.get("node", "")
        eff = (d.get("effect") or "").lower()
        idx_num = int(re.sub(r"[^0-9]", "", node) or "6")
        score = 0.0
        # Early stopping points (1, 2, 3) have highest pull-value per cost
        if idx_num == 1:
            score += 3.0
        elif idx_num == 2:
            score += 3.4
        elif idx_num == 3:
            score += 1.6
        elif idx_num == 4:
            score += 1.5
        elif idx_num == 5:
            score += 0.6
        elif idx_num == 6:
            score += 2.1
        for kw in high_value_kw:
            if kw in eff:
                score += 0.85
        pcts = [int(p) for p in re.findall(r"(\d+)%", eff) if int(p) <= 400]
        if any(p >= 25 for p in pcts):
            score += 1.1
        scored.append((score, idx_num, d))

    scored.sort(key=lambda x: (-x[0], x[1]))
    recs: List[Dict[str, str]] = []
    # Ensure at most 3 recommendations, keeping node order readable or ranked by priority
    for rank_i, (_, idx_num, d) in enumerate(scored[:2]):
        tag = "Top Stopping Point" if rank_i == 0 else ("High-Value Spike" if idx_num <= 4 else "Max Ceiling Spike")
        eff_txt = d.get("effect") or f"Strong {term} upgrade for overall kit performance."
        recs.append(
            {
                "node": d["node"],
                "name": d.get("name") or f"{term} {d['node']}",
                "priority": tag,
                "reason": eff_txt,
            }
        )
    return recs


def _apply_game_defaults(char: Dict[str, Any], roster_names: List[str]) -> Dict[str, Any]:
    """Ensure every character has complete, strictly game-isolated build fields even if Prydwen lacks a full guide yet."""
    gid = char["game_id"]
    name = char["name"]
    element = char.get("element") or "Adaptive"
    role = char.get("role") or "DPS"
    build = char.get("build") or {}

    if not build.get("bis_weapons"):
        defaults = {
            "wuwa": [{"name": f"{name} Signature / 5★ Standard", "tier": "5★", "note": "Highest personal damage ceiling"}],
            "hsr": [{"name": f"{name} Signature Light Cone", "tier": "5★", "note": "Optimal base stats & passive synergy"}],
            "zzz": [{"name": f"{name} Signature W-Engine", "tier": "S-Rank", "note": "Tailored kit & stat amplification"}],
            "gi": [{"name": f"{name} 5★ BiS Weapon", "tier": "5★", "note": "Top CRIT / scaling weapon"}],
        }
        build["bis_weapons"] = defaults[gid]

    if not build.get("f2p_weapons"):
        f2p_defaults = {
            "wuwa": [{"name": "4★ Craftable / Battle Pass Weapon", "tier": "4★", "note": "Accessible F2P alternative"}],
            "hsr": [{"name": "Herta Shop / 4★ Gacha Light Cone", "tier": "4★/5★ F2P", "note": "High-value superimposition option"}],
            "zzz": [{"name": "Box Galaxy Craftable A-Rank W-Engine", "tier": "A-Rank", "note": "Reliable F2P W-Engine"}],
            "gi": [{"name": "4★ Craftable / Favonius Series", "tier": "4★", "note": "Strong F2P energy & damage support"}],
        }
        build["f2p_weapons"] = f2p_defaults[gid]

    if not build.get("gear_sets"):
        gear_defaults = {
            "wuwa": [{"name": f"{element} Sonata 5-Pc Set", "pieces": "5-Pc", "note": "Elemental & kit synergy"}],
            "hsr": [{"name": "4-Pc Meta Relic Set", "pieces": "4-Pc", "note": "Best-in-slot relic bonus"}],
            "zzz": [{"name": "4-Pc Core Drive Disc + 2-Pc", "pieces": "4-Pc + 2-Pc", "note": "Core attribute & stat boost"}],
            "gi": [{"name": "4-Pc Emblem / Marechaussee / Elemental Set", "pieces": "4-Pc", "note": "Primary artifact set"}],
        }
        build["gear_sets"] = gear_defaults[gid]

    if not build.get("main_stats"):
        ms_defaults = {
            "wuwa": {"Cost 4": "CRIT Rate / CRIT DMG", "Cost 3": f"{element} DMG% / ATK%", "Cost 1": "ATK%"},
            "hsr": {"Body": "CRIT Rate / CRIT DMG", "Feet": "SPD / ATK%", "Planar Sphere": f"{element} DMG%", "Link Rope": "ATK% / ERR"},
            "zzz": {"Disc 4": "CRIT Rate / Anomaly Proficiency", "Disc 5": f"{element} DMG% / PEN%", "Disc 6": "ATK% / Energy Regen"},
            "gi": {"Sands": "ATK% / Energy Recharge", "Goblet": f"{element} DMG%", "Circlet": "CRIT Rate / CRIT DMG"},
        }
        build["main_stats"] = ms_defaults[gid]

    if not build.get("substats"):
        build["substats"] = ["Energy Regen / Recharge", "CRIT Rate", "CRIT DMG", "ATK%"]

    if not build.get("endgame_targets"):
        eg_defaults = {
            "wuwa": {"ATK": "2000 - 2300+", "CRIT Rate": "70%+", "CRIT DMG": "240%+", "Energy Regen": "120%+"},
            "hsr": {"ATK / HP": "2800+", "SPD": "134+", "CRIT Rate": "75%+", "CRIT DMG": "150%+"},
            "zzz": {"ATK": "2600+", "CRIT Rate": "70%+", "CRIT DMG": "140%+", "Impact / AP": "Role Dependent"},
            "gi": {"ATK / HP": "1900+", "CRIT Rate": "70%+", "CRIT DMG": "160%+", "Energy Recharge": "130 - 160%"},
        }
        build["endgame_targets"] = eg_defaults[gid]

    if not build.get("skill_priority"):
        sp_defaults = {
            "wuwa": [{"skill": "Forte Circuit", "priority": "#1"}, {"skill": "Resonance Liberation", "priority": "#2"}, {"skill": "Resonance Skill", "priority": "#3"}],
            "hsr": [{"skill": "Ultimate", "priority": "#1"}, {"skill": "Skill", "priority": "#2"}, {"skill": "Talent", "priority": "#3"}],
            "zzz": [{"skill": "Core Skill", "priority": "#1"}, {"skill": "Special Attack", "priority": "#2"}, {"skill": "Ultimate", "priority": "#3"}],
            "gi": [{"skill": "Elemental Burst", "priority": "#1"}, {"skill": "Elemental Skill", "priority": "#2"}, {"skill": "Normal Attack", "priority": "#3"}],
        }
        build["skill_priority"] = sp_defaults[gid]

    if not build.get("rotation"):
        build["rotation"] = (
            f"Open with {name}'s supports to stack buffs, trigger {element} synergy, "
            f"execute {name}'s core burst window, and swap smoothly to maintain energy uptime."
        )

    if not build.get("dupes"):
        prefix_map = {"wuwa": "S", "hsr": "E", "zzz": "M", "gi": "C"}
        term_map = {
            "wuwa": "Sequence Node",
            "hsr": "Eidolon",
            "zzz": "Mindscape",
            "gi": "Constellation",
        }
        p = prefix_map.get(gid, "C")
        t = term_map.get(gid, "Upgrade")
        build["dupes"] = [
            {"node": f"{p}1", "name": f"{t} 1", "effect": f"Core rotation smoother and early energy/damage boost for {name}."},
            {"node": f"{p}2", "name": f"{t} 2", "effect": f"Major {element} / kit scaling breakpoint boosting team or personal damage."},
            {"node": f"{p}6", "name": f"{t} 6", "effect": f"Full hypercarry / peak kit multiplier unlock for {name}."},
        ]

    if not build.get("dupe_recommendations"):
        build["dupe_recommendations"] = _rank_dupe_recommendations(gid, build["dupes"])

    if not char.get("stats"):
        char["stats"] = build["endgame_targets"]

    if not char.get("skills"):
        char["skills"] = [
            {"name": s["skill"], "type": s["priority"], "description": f"Recommended upgrade priority {s['priority']} for {name}."}
            for s in build["skill_priority"]
        ]

    if not char.get("teams"):
        others = [n for n in roster_names if n != name][:3]
        if others:
            char["teams"] = [
                {
                    "name": f"{name} Core Lineup",
                    "members": [name] + others[:2],
                    "role_notes": f"Same-game {gid.upper()} synergy squad ({role})",
                }
            ]

    char["build"] = build
    return char


def _fetch_fandom_supplement(game_id: str) -> List[Dict[str, Any]]:
    """Backup roster query via MediaWiki APIs if Prydwen misses any playable unit."""
    api = FANDOM_APIS.get(game_id)
    if not api:
        return []
    cat_map = {
        "wuwa": "Category:Playable_Resonators",
        "hsr": "Category:Playable_Characters",
        "zzz": "Category:Playable_Agents",
        "gi": "Category:Playable_Characters",
    }
    try:
        r = requests.get(
            api,
            params={
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat_map[game_id],
                "cmlimit": 250,
                "format": "json",
            },
            headers=HEADERS,
            timeout=12,
        )
        if r.status_code == 200:
            members = r.json().get("query", {}).get("categorymembers", [])
            return [{"name": m["title"]} for m in members if m.get("ns") == 0]
    except Exception:
        pass
    return []


def is_build_incomplete(char: Optional[Dict[str, Any]]) -> bool:
    if not char:
        return True
    b = char.get("build") or {}
    bis = b.get("bis_weapons") or []
    gears = b.get("gear_sets") or []
    if not (bis and gears and b.get("main_stats")):
        return True
    if not bis[0].get("icon_url") or not b.get("dupe_recommendations"):
        return True
    return False


def enrich_character_live(char_id: str) -> Optional[Dict[str, Any]]:
    """On-demand live Prydwen enrichment for any character queried with incomplete build fields."""
    char = get_character(char_id)
    if not char:
        return None
    gid = char["game_id"]
    slug = char_id.split(f"{gid}-", 1)[-1]
    path = GAME_PATHS.get(gid)
    if not path:
        return char

    html_text = _fetch(f"https://www.prydwen.gg/{path}/characters/{slug}", timeout=15)
    if html_text:
        parsed = _parse_character_page(gid, slug, char["name"], html_text)
        if parsed.get("rarity"):
            char["rarity"] = parsed["rarity"]
        if parsed.get("element"):
            char["element"] = parsed["element"]
        if parsed.get("weapon_type"):
            char["weapon_type"] = parsed["weapon_type"]
        if parsed.get("role"):
            char["role"] = parsed["role"]
        if parsed.get("stats"):
            char["stats"] = parsed["stats"]
        if parsed.get("skills"):
            char["skills"] = parsed["skills"]
        if parsed.get("build"):
            char["build"] = parsed["build"]
        if parsed.get("teams"):
            char["teams"] = parsed["teams"]

    char = _apply_game_defaults(char, [char["name"]])
    upsert_character(char)
    return get_character(char_id)


def sync_all_games(max_workers: int = 8, rebuild_index: bool = True) -> Dict[str, int]:
    t0 = time.time()
    init_db()
    counts: Dict[str, int] = {}

    # 1. Fetch roster + tier list pages for all 4 games concurrently
    rosters: Dict[str, List[Dict[str, Any]]] = {}
    tier_maps: Dict[str, Dict[str, Dict[str, str]]] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {}
        for gid, path in GAME_PATHS.items():
            futs[pool.submit(_fetch, f"https://www.prydwen.gg/{path}/characters")] = (gid, "roster")
            futs[pool.submit(_fetch, f"https://www.prydwen.gg/{path}/tier-list")] = (gid, "tier")
        for fut in as_completed(futs):
            gid, kind = futs[fut]
            txt = fut.result() or ""
            if kind == "roster":
                rosters[gid] = _parse_roster_cards(gid, txt)
            else:
                tier_maps[gid] = _parse_tier_list(gid, txt)

    # 2. Fetch individual character pages concurrently for rich build data
    all_tasks: List[Tuple[str, Dict[str, Any]]] = []
    for gid, chars in rosters.items():
        tmap = tier_maps.get(gid, {})
        for c in chars:
            tinfo = tmap.get(c["slug"], {})
            c["tier"] = tinfo.get("tier", "T1.5")
            c["role"] = tinfo.get("role", "Combatant")
            all_tasks.append((gid, c))

    def _fetch_and_parse(item: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
        gid, c = item
        path = GAME_PATHS[gid]
        html_text = _fetch(f"https://www.prydwen.gg/{path}/characters/{c['slug']}", timeout=12)
        if html_text:
            parsed = _parse_character_page(gid, c["slug"], c["name"], html_text)
            if parsed.get("rarity") and not c.get("rarity"):
                c["rarity"] = parsed["rarity"]
            if parsed.get("element") and not c.get("element"):
                c["element"] = parsed["element"]
            if parsed.get("weapon_type") and not c.get("weapon_type"):
                c["weapon_type"] = parsed["weapon_type"]
            if parsed.get("role"):
                c["role"] = parsed["role"]
            c["stats"] = parsed.get("stats", {})
            c["skills"] = parsed.get("skills", [])
            c["build"] = parsed.get("build", {})
            c["teams"] = parsed.get("teams", [])
        else:
            existing = get_character(c["id"])
            if existing and not is_build_incomplete(existing):
                c["stats"] = existing.get("stats", {})
                c["skills"] = existing.get("skills", [])
                c["build"] = existing.get("build", {})
                c["teams"] = existing.get("teams", [])
                if existing.get("weapon_type"):
                    c["weapon_type"] = existing["weapon_type"]
        return c

    enriched_by_game: Dict[str, List[Dict[str, Any]]] = {g: [] for g in GAME_PATHS}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_and_parse, item) for item in all_tasks]
        for fut in as_completed(futs):
            c = fut.result()
            enriched_by_game[c["game_id"]].append(c)

    # 3. Check Fandom API backup if any game roster looks sparse (<20)
    for gid in GAME_PATHS:
        if len(enriched_by_game[gid]) < 20:
            fandom_chars = _fetch_fandom_supplement(gid)
            existing_names = {c["name"].lower() for c in enriched_by_game[gid]}
            for fc in fandom_chars:
                if fc["name"].lower() not in existing_names:
                    slug = re.sub(r"[^a-z0-9]+", "-", fc["name"].lower()).strip("-")
                    enriched_by_game[gid].append(
                        {
                            "id": f"{gid}-{slug}",
                            "slug": slug,
                            "game_id": gid,
                            "name": fc["name"],
                            "tier": "T2",
                            "rarity": 5,
                            "element": "",
                            "weapon_type": "",
                            "role": "Combatant",
                            "avatar_url": "",
                        }
                    )

    # 4. Save to SQLite cleanly inside a single transaction
    conn = get_connection()
    try:
        for gid, chars in enriched_by_game.items():
            roster_names = [c["name"] for c in chars]
            for c in chars:
                c = _apply_game_defaults(c, roster_names)
                upsert_character(c, conn=conn)
            counts[gid] = len(chars)
        conn.commit()
    finally:
        conn.close()

    # 5. Build visual portrait index (optional skip if already built and --no-index passed)
    idx_stats: Any = "skipped"
    if rebuild_index:
        idx_stats = build_portrait_index(max_workers=16)
    elapsed = round(time.time() - t0, 2)
    print(f"[Sync] Complete in {elapsed}s | Rosters: {counts} | Portrait Index: {idx_stats}")
    return counts


if __name__ == "__main__":
    skip_idx = "--no-index" in sys.argv
    sync_all_games(rebuild_index=not skip_idx)
