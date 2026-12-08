import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageOps
from sklearn.metrics.pairwise import cosine_similarity

from build_advisor import extract_build_ocr_info, generate_build_upgrade_advice
from database import get_character, get_characters
from tf_lock import TF_LOCK

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORTRAITS_DIR = os.path.join(BASE_DIR, "portraits")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INDEX_PATH = os.path.join(BASE_DIR, "portrait_index.npz")
CLIP_ONNX_PATH = os.path.join(MODELS_DIR, "clip_vit_b32_vision_quant.onnx")
ANIME_FACE_XML = os.path.join(MODELS_DIR, "lbpcascade_animeface.xml")

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}

GAME_ICON_PREFIX = {
    "wuwa": "https://cdn.prydwen.gg/images/wuthering-waves/characters",
    "hsr": "https://cdn.prydwen.gg/images/honkai-star-rail/characters",
    "zzz": "https://cdn.prydwen.gg/images/zenless-zone-zero/characters",
    "gi": "https://cdn.prydwen.gg/images/genshin-impact/characters",
}

FANDOM_APIS = {
    "wuwa": ("https://wutheringwaves.fandom.com/api.php", "https://wutheringwaves.fandom.com/"),
    "hsr": ("https://honkai-star-rail.fandom.com/api.php", "https://honkai-star-rail.fandom.com/"),
    "zzz": ("https://zenless-zone-zero.fandom.com/api.php", "https://zenless-zone-zero.fandom.com/"),
    "gi": ("https://genshin-impact.fandom.com/api.php", "https://genshin-impact.fandom.com/"),
}

_INDEX_CACHE: Optional[Dict[str, Any]] = None
_CNN_MODEL: Any = None
_CNN_PREPROCESS: Any = None
_CLIP_SESSION: Optional[ort.InferenceSession] = None


def load_cnn_model() -> Tuple[Any, Any]:
    """Lazy-load pretrained MobileNetV2 CNN backbone (1280-D global average pooled features)."""
    global _CNN_MODEL, _CNN_PREPROCESS
    if _CNN_MODEL is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        _CNN_MODEL = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(224, 224, 3),
        )
        _CNN_PREPROCESS = tf.keras.applications.mobilenet_v2.preprocess_input
    return _CNN_MODEL, _CNN_PREPROCESS


def load_clip_model() -> Optional[ort.InferenceSession]:
    """Lazy-load quantized CLIP ViT-B/32 Vision Transformer (512-D semantic embeddings)."""
    global _CLIP_SESSION
    if _CLIP_SESSION is None and os.path.exists(CLIP_ONNX_PATH):
        _CLIP_SESSION = ort.InferenceSession(
            CLIP_ONNX_PATH, providers=["CPUExecutionProvider"]
        )
    return _CLIP_SESSION


def _composite_rgba(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (11, 13, 19, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg.convert("RGB")
    return img.convert("RGB")


def _trim_uniform_borders(rgb: Image.Image) -> Image.Image:
    """Use OpenCV border thresholding against corner median to crop letterbox/UI margins."""
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 32 or w < 32:
        return rgb

    corners = np.vstack([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    bg_color = np.median(corners, axis=0)
    diff = np.abs(arr - bg_color).max(axis=2)
    mask = diff > 14.0
    ys, xs = np.where(mask)
    if len(ys) == 0 or len(xs) == 0:
        return rgb
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (y1 - y0) >= h * 0.16 and (x1 - x0) >= w * 0.16:
        return rgb.crop((x0, y0, x1, y1))
    return rgb


def _detect_anime_face_crops(rgb: Image.Image) -> List[Image.Image]:
    """Detect salient foreground character region via OpenCV Sobel gradient + color contrast density."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    if w < 48 or h < 48:
        return []

    small = cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_blur = cv2.GaussianBlur(edge_mag, (11, 11), 0)

    thresh = np.percentile(edge_blur, 68)
    ys, xs = np.where(edge_blur >= thresh)
    if len(ys) < 12:
        return []

    x0 = max(0, int((xs.min() / 96.0) * w) - int(w * 0.04))
    y0 = max(0, int((ys.min() / 96.0) * h) - int(h * 0.04))
    x1 = min(w, int((xs.max() / 96.0) * w) + int(w * 0.04))
    y1 = min(h, int((ys.max() / 96.0) * h) + int(h * 0.04))

    crops: List[Image.Image] = []
    if (x1 - x0) >= w * 0.22 and (y1 - y0) >= h * 0.22:
        salient = rgb.crop((x0, y0, x1, y1))
        crops.append(salient)
        sw, sh = salient.size
        # Upper half of salient subject (head/hair/upper torso)
        crops.append(salient.crop((0, 0, sw, max(24, int(sh * 0.62)))))
    return crops


def _apply_clahe_rgb(rgb_arr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return cv2.addWeighted(rgb_arr, 0.72, enhanced, 0.28, 0)


def _joint_hsv_hist(rgb_arr: np.ndarray, h_bins: int = 12, s_bins: int = 4, v_bins: int = 4) -> np.ndarray:
    hsv_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2HSV_FULL)
    h = np.clip((hsv_arr[:, :, 0].astype(np.int32) * h_bins) // 256, 0, h_bins - 1)
    s = np.clip((hsv_arr[:, :, 1].astype(np.int32) * s_bins) // 256, 0, s_bins - 1)
    v = np.clip((hsv_arr[:, :, 2].astype(np.int32) * v_bins) // 256, 0, v_bins - 1)
    flat_idx = (h * s_bins * v_bins + s * v_bins + v).ravel()
    hist = np.bincount(flat_idx, minlength=h_bins * s_bins * v_bins).astype(np.float32)
    hist = np.sqrt(hist)
    norm = np.linalg.norm(hist)
    if norm > 1e-6:
        hist /= norm
    return hist


def _opencv_hog_descriptor(rgb_arr: np.ndarray, grid: int = 4, bins: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(rgb_arr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    ang_bin = np.clip((ang * (bins / (2.0 * np.pi))).astype(np.int32), 0, bins - 1)

    cell = 64 // grid
    feats: List[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            m_cell = mag[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell].ravel()
            b_cell = ang_bin[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell].ravel()
            h_cell = np.bincount(b_cell, weights=m_cell, minlength=bins).astype(np.float32)
            feats.append(h_cell)
    vec = np.concatenate(feats)
    vec = np.sqrt(np.maximum(vec, 0.0))
    norm = np.linalg.norm(vec)
    if norm > 1e-6:
        vec /= norm
    return vec


def _spatial_grid_features(rgb_arr: np.ndarray, grid: int = 4) -> np.ndarray:
    small = cv2.resize(rgb_arr, (64, 64), interpolation=cv2.INTER_AREA)
    hsv_arr = cv2.cvtColor(small, cv2.COLOR_RGB2HSV_FULL).astype(np.float32) / 255.0
    rgb_f = small.astype(np.float32) / 255.0
    h, w, _ = rgb_f.shape
    ch, cw = h // grid, w // grid
    feats: List[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            patch_rgb = rgb_f[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            patch_hsv = hsv_arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            feats.append(patch_rgb.mean(axis=(0, 1)))
            feats.append(patch_hsv.mean(axis=(0, 1)))
    vec = np.concatenate(feats).astype(np.float32)
    vec = vec - vec.mean()
    norm = np.linalg.norm(vec)
    if norm > 1e-6:
        vec /= norm
    return vec


def extract_cv_vector(img: Image.Image) -> np.ndarray:
    """Extract classical AI Image Processing descriptor (CLAHE + Joint HSV + OpenCV Sobel HOG + Spatial Grid)."""
    rgb = _composite_rgba(img)
    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    full_96 = cv2.resize(rgb_arr, (96, 96), interpolation=cv2.INTER_AREA)
    full_eq = _apply_clahe_rgb(full_96)

    h, w, _ = rgb_arr.shape
    mx, my = int(w * 0.18), int(h * 0.14)
    center_crop = rgb_arr[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    center_96 = cv2.resize(center_crop, (96, 96), interpolation=cv2.INTER_AREA)
    center_eq = _apply_clahe_rgb(center_96)

    joint_full = _joint_hsv_hist(full_eq, h_bins=12, s_bins=4, v_bins=4)
    joint_center = _joint_hsv_hist(center_eq, h_bins=12, s_bins=4, v_bins=4)
    hog_full = _opencv_hog_descriptor(full_eq, grid=4, bins=8)
    hog_center = _opencv_hog_descriptor(center_eq, grid=4, bins=8)
    grid_vec = _spatial_grid_features(full_eq, grid=4)

    combined = np.concatenate(
        [
            joint_full * 1.1,
            joint_center * 1.3,
            hog_full * 1.1,
            hog_center * 1.0,
            grid_vec * 1.2,
        ]
    ).astype(np.float32)
    total_norm = np.linalg.norm(combined)
    if total_norm > 1e-6:
        combined /= total_norm
    return combined


def extract_cnn_batch(imgs: List[Image.Image], batch_size: int = 64) -> np.ndarray:
    """Extract L2-normalized 1280-D MobileNetV2 CNN embeddings for a batch of images."""
    with TF_LOCK:
        model, preprocess = load_cnn_model()
        tensors = []
        for img in imgs:
            rgb = _composite_rgba(img).resize((224, 224), Image.Resampling.BILINEAR)
            arr = _apply_clahe_rgb(np.asarray(rgb, dtype=np.uint8)).astype(np.float32)
            tensors.append(arr)
        batch = np.stack(tensors, axis=0)
        batch = preprocess(batch)
        if len(tensors) <= 64:
            feats = model(batch, training=False).numpy().astype(np.float32)
        else:
            feats = model.predict(batch, batch_size=batch_size, verbose=0).astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return np.divide(feats, np.maximum(norms, 1e-6))


def extract_clip_batch(imgs: List[Image.Image], batch_size: int = 32) -> np.ndarray:
    """Extract L2-normalized 512-D CLIP ViT-B/32 Vision Transformer embeddings via ONNX Runtime."""
    sess = load_clip_model()
    if sess is None:
        return np.zeros((len(imgs), 512), dtype=np.float32)

    all_feats: List[np.ndarray] = []
    for i in range(0, len(imgs), batch_size):
        chunk = imgs[i : i + batch_size]
        tensors = []
        for img in chunk:
            rgb = _composite_rgba(img).resize((224, 224), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            arr = (arr - CLIP_MEAN) / CLIP_STD
            tensors.append(arr.transpose(2, 0, 1))
        batch = np.stack(tensors, axis=0).astype(np.float32)
        embeds = sess.run(["image_embeds"], {"pixel_values": batch})[0].astype(np.float32)
        norms = np.linalg.norm(embeds, axis=1, keepdims=True)
        all_feats.append(np.divide(embeds, np.maximum(norms, 1e-6)))
    return np.vstack(all_feats) if all_feats else np.zeros((0, 512), dtype=np.float32)


def _generate_character_views(
    card_img: Optional[Image.Image],
    icon_img: Optional[Image.Image],
    fandom_img: Optional[Image.Image],
    splash_img: Optional[Image.Image] = None,
) -> List[Tuple[Image.Image, str]]:
    views: List[Tuple[Image.Image, str]] = []
    if card_img is not None:
        rgb = _composite_rgba(card_img)
        w, h = rgb.size
        views.append((rgb, "full"))
        side = min(w, int(h * 0.72))
        x0 = max(0, (w - side) // 2)
        views.append((rgb.crop((x0, 0, x0 + side, min(h, side))), "full"))
        views.append((rgb.crop((int(w * 0.14), int(h * 0.03), int(w * 0.86), int(h * 0.56))), "head"))
        head_tight = rgb.crop((int(w * 0.22), int(h * 0.03), int(w * 0.78), int(h * 0.44)))
        views.append((head_tight, "head"))
        views.append((ImageOps.mirror(head_tight), "head"))
        for sc in _detect_anime_face_crops(rgb):
            views.append((sc, "full"))
    if icon_img is not None:
        irgb = _composite_rgba(icon_img)
        iw, ih = irgb.size
        views.append((irgb, "icon"))
        views.append((ImageOps.mirror(irgb), "icon"))
        ic_inner = irgb.crop((int(iw * 0.14), int(ih * 0.08), int(iw * 0.86), int(ih * 0.82)))
        views.append((ic_inner, "icon"))
        views.append((ImageOps.mirror(ic_inner), "icon"))
    if fandom_img is not None:
        frgb = _composite_rgba(fandom_img)
        fw, fh = frgb.size
        views.append((frgb, "full"))
        fside = min(fw, int(fh * 0.72))
        fx0 = max(0, (fw - fside) // 2)
        views.append((frgb.crop((fx0, 0, fx0 + fside, min(fh, fside))), "full"))
        for sc in _detect_anime_face_crops(frgb):
            views.append((sc, "full"))
    if splash_img is not None:
        srgb = _composite_rgba(splash_img)
        views.append((srgb, "full"))
        for sc in _detect_anime_face_crops(srgb):
            views.append((sc, "full"))
    return views


def _fetch_fandom_splash_urls(chars: List[Dict[str, Any]]) -> Dict[str, Tuple[str, str]]:
    """Batch-fetch official Wish / Splash / Full Sprite / Mindscape artwork URLs from Fandom."""
    splash_map: Dict[str, Tuple[str, str]] = {}
    by_game: Dict[str, List[Dict[str, Any]]] = {}
    for c in chars:
        by_game.setdefault(c["game_id"], []).append(c)

    title_builders = {
        "wuwa": [lambda n: f"File:{n} Full Sprite.png", lambda n: f"File:{n} Splash Art.png"],
        "hsr": [lambda n: f"File:Character {n} Splash Art.png"],
        "zzz": [
            lambda n: f"File:Agent {n} Portrait.png",
            lambda n: f"File:Mindscape {n} Full.png",
            lambda n: f"File:Mindscape Hoshimi {n} Full.png" if n == "Miyabi" else f"File:{n} Portrait.png",
        ],
        "gi": [lambda n: f"File:{n} Wish.png"],
    }

    for gid, glist in by_game.items():
        api_pair = FANDOM_APIS.get(gid)
        if not api_pair:
            continue
        api_url, referer = api_pair
        builders = title_builders.get(gid, [])
        for bfn in builders:
            # Build title -> char_id lookup for remaining chars
            pending = [c for c in glist if c["id"] not in splash_map]
            if not pending:
                break
            title_to_id: Dict[str, str] = {}
            titles: List[str] = []
            for c in pending:
                t = bfn(c["name"])
                title_to_id[t.lower()] = c["id"]
                titles.append(t)
            for i in range(0, len(titles), 50):
                batch = titles[i : i + 50]
                try:
                    r = requests.get(
                        api_url,
                        params={
                            "action": "query",
                            "titles": "|".join(batch),
                            "prop": "imageinfo",
                            "iiprop": "url",
                            "iiurlwidth": 480,
                            "redirects": 1,
                            "format": "json",
                        },
                        headers=HEADERS,
                        timeout=15,
                    )
                    if r.status_code != 200:
                        continue
                    qdata = r.json().get("query", {})
                    redir_map = {rd["to"].lower(): rd["from"].lower() for rd in qdata.get("redirects", [])}
                    for p in qdata.get("pages", {}).values():
                        ii = (p.get("imageinfo") or [{}])[0]
                        thumb = ii.get("thumburl") or ii.get("url")
                        if not thumb:
                            continue
                        t_low = p.get("title", "").lower()
                        cid = title_to_id.get(t_low) or title_to_id.get(redir_map.get(t_low, ""))
                        if cid and cid not in splash_map:
                            splash_map[cid] = (thumb, referer)
                except Exception:
                    continue
    return splash_map


def _fetch_fandom_urls(chars: List[Dict[str, Any]]) -> Dict[str, Tuple[str, str]]:
    url_map: Dict[str, Tuple[str, str]] = {}
    by_game: Dict[str, List[Dict[str, Any]]] = {}
    for c in chars:
        by_game.setdefault(c["game_id"], []).append(c)

    for gid, glist in by_game.items():
        api_pair = FANDOM_APIS.get(gid)
        if not api_pair:
            continue
        api_url, referer = api_pair
        name_to_id = {c["name"].lower(): c["id"] for c in glist}
        names = [c["name"] for c in glist]
        for i in range(0, len(names), 50):
            batch = names[i : i + 50]
            try:
                r = requests.get(
                    api_url,
                    params={
                        "action": "query",
                        "titles": "|".join(batch),
                        "prop": "pageimages",
                        "pithumbsize": 320,
                        "redirects": 1,
                        "format": "json",
                    },
                    headers=HEADERS,
                    timeout=15,
                )
                if r.status_code != 200:
                    continue
                qdata = r.json().get("query", {})
                redir_map = {rd["to"].lower(): rd["from"].lower() for rd in qdata.get("redirects", [])}
                for p in qdata.get("pages", {}).values():
                    thumb = p.get("thumbnail", {}).get("source")
                    if not thumb:
                        continue
                    t_low = p.get("title", "").lower()
                    cid = name_to_id.get(t_low) or name_to_id.get(redir_map.get(t_low, ""))
                    if cid:
                        url_map[cid] = (thumb, referer)
            except Exception:
                continue
    return url_map


def _download_image(url: str, out_path: str, max_dim: int = 256, referer: Optional[str] = None) -> Optional[str]:
    if os.path.exists(out_path) and os.path.getsize(out_path) > 200:
        return out_path
    if not url:
        return None
    req_headers = dict(HEADERS)
    if referer:
        req_headers["Referer"] = referer
    try:
        resp = requests.get(url, headers=req_headers, timeout=12)
        if resp.status_code == 200 and resp.content and resp.headers.get("content-type", "").startswith("image"):
            img = Image.open(io.BytesIO(resp.content))
            rgb = _composite_rgba(img)
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            rgb.save(out_path, format="PNG")
            return out_path
    except Exception:
        pass
    return None


def _download_triplet(
    char: Dict[str, Any],
    fandom_entry: Optional[Tuple[str, str]],
    splash_entry: Optional[Tuple[str, str]] = None,
) -> Tuple[str, str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    char_id = char["id"]
    game_id = char["game_id"]
    slug = char_id.split(f"{game_id}-", 1)[-1]
    card_url = char.get("avatar_url", "")

    card_path = _download_image(card_url, os.path.join(PORTRAITS_DIR, f"{char_id}.png"), 256)

    icon_path = None
    icon_target = os.path.join(PORTRAITS_DIR, f"{char_id}_icon.png")
    if os.path.exists(icon_target) and os.path.getsize(icon_target) > 200:
        icon_path = icon_target
    else:
        candidates = []
        if card_url and "_card." in card_url:
            candidates.append(card_url.replace("_card.", "_icon."))
        prefix = GAME_ICON_PREFIX.get(game_id)
        if prefix:
            candidates.append(f"{prefix}/{slug}_icon.webp")
        for iurl in dict.fromkeys(candidates):
            icon_path = _download_image(iurl, icon_target, 192)
            if icon_path:
                break

    fandom_path = None
    if fandom_entry:
        f_url, f_ref = fandom_entry
        fandom_path = _download_image(
            f_url,
            os.path.join(PORTRAITS_DIR, f"{char_id}_fandom.png"),
            256,
            referer=f_ref,
        )

    splash_path = None
    if splash_entry:
        s_url, s_ref = splash_entry
        splash_path = _download_image(
            s_url,
            os.path.join(PORTRAITS_DIR, f"{char_id}_splash.png"),
            320,
            referer=s_ref,
        )

    return char_id, game_id, card_path, icon_path, fandom_path, splash_path


def _center_matrix(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean_vec = mat.mean(axis=0).astype(np.float32)
    centered = mat - mean_vec
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    centered = np.divide(centered, np.maximum(norms, 1e-6))
    return centered, mean_vec


def build_portrait_index(max_workers: int = 16) -> Dict[str, Any]:
    global _INDEX_CACHE
    os.makedirs(PORTRAITS_DIR, exist_ok=True)
    chars = get_characters(include_details=False)
    fandom_urls = _fetch_fandom_urls(chars)
    splash_urls = _fetch_fandom_splash_urls(chars)

    downloaded: Dict[str, Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_download_triplet, c, fandom_urls.get(c["id"]), splash_urls.get(c["id"]))
            for c in chars
        ]
        for fut in as_completed(futures):
            cid, gid, cpath, ipath, fpath, spath = fut.result()
            downloaded[cid] = (gid, cpath, ipath, fpath, spath)

    char_ids: List[str] = []
    game_ids: List[str] = []
    view_types: List[str] = []
    view_imgs: List[Image.Image] = []
    cv_raw_list: List[np.ndarray] = []

    for c in chars:
        cid = c["id"]
        gid, cpath, ipath, fpath, spath = downloaded.get(cid, (c["game_id"], None, None, None, None))
        card_img = Image.open(cpath).copy() if cpath and os.path.exists(cpath) else None
        icon_img = Image.open(ipath).copy() if ipath and os.path.exists(ipath) else None
        fandom_img = Image.open(fpath).copy() if fpath and os.path.exists(fpath) else None
        splash_img = Image.open(spath).copy() if spath and os.path.exists(spath) else None

        views = _generate_character_views(card_img, icon_img, fandom_img, splash_img)
        for vimg, vtype in views:
            try:
                cv_vec = extract_cv_vector(vimg)
                char_ids.append(cid)
                game_ids.append(gid)
                view_types.append(vtype)
                view_imgs.append(vimg)
                cv_raw_list.append(cv_vec)
            except Exception:
                continue

    if view_imgs:
        clip_raw = extract_clip_batch(view_imgs, batch_size=32)
        clip_centered, clip_mean = _center_matrix(clip_raw)
        cnn_raw = extract_cnn_batch(view_imgs, batch_size=64)
        cnn_centered, cnn_mean = _center_matrix(cnn_raw)
        cv_raw = np.vstack(cv_raw_list).astype(np.float32)
        cv_centered, cv_mean = _center_matrix(cv_raw)
    else:
        clip_centered = np.zeros((0, 512), dtype=np.float32)
        clip_mean = np.zeros((512,), dtype=np.float32)
        cnn_centered = np.zeros((0, 1280), dtype=np.float32)
        cnn_mean = np.zeros((1280,), dtype=np.float32)
        cv_centered = np.zeros((0, 736), dtype=np.float32)
        cv_mean = np.zeros((736,), dtype=np.float32)

    np.savez_compressed(
        INDEX_PATH,
        char_ids=np.array(char_ids),
        game_ids=np.array(game_ids),
        view_types=np.array(view_types),
        clip_vectors=clip_centered,
        clip_mean=clip_mean,
        cnn_vectors=cnn_centered,
        cnn_mean=cnn_mean,
        cv_vectors=cv_centered,
        cv_mean=cv_mean,
    )

    _INDEX_CACHE = {
        "char_ids": char_ids,
        "game_ids": game_ids,
        "view_types": view_types,
        "clip_vectors": clip_centered,
        "clip_mean": clip_mean,
        "cnn_vectors": cnn_centered,
        "cnn_mean": cnn_mean,
        "cv_vectors": cv_centered,
        "cv_mean": cv_mean,
    }
    return {
        "indexed_characters": len(set(char_ids)),
        "indexed_views": len(char_ids),
        "clip_dim": int(clip_centered.shape[1]),
        "cnn_dim": int(cnn_centered.shape[1]),
        "cv_dim": int(cv_centered.shape[1]),
        "total": len(chars),
        "index_path": INDEX_PATH,
    }


def load_index() -> Dict[str, Any]:
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE
    if not os.path.exists(INDEX_PATH):
        build_portrait_index()
    data = np.load(INDEX_PATH, allow_pickle=False)
    if "clip_vectors" not in data or "cnn_vectors" not in data or "cv_vectors" not in data:
        build_portrait_index()
        assert _INDEX_CACHE is not None
        return _INDEX_CACHE
    char_ids_list = data["char_ids"].tolist()
    view_types_list = data["view_types"].tolist() if "view_types" in data else ["full"] * len(char_ids_list)
    _INDEX_CACHE = {
        "char_ids": char_ids_list,
        "game_ids": data["game_ids"].tolist(),
        "view_types": view_types_list,
        "clip_vectors": data["clip_vectors"].astype(np.float32),
        "clip_mean": data["clip_mean"].astype(np.float32),
        "cnn_vectors": data["cnn_vectors"].astype(np.float32),
        "cnn_mean": data["cnn_mean"].astype(np.float32),
        "cv_vectors": data["cv_vectors"].astype(np.float32),
        "cv_mean": data["cv_mean"].astype(np.float32),
    }
    return _INDEX_CACHE


def _center_queries(mat: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    c = mat - mean_vec
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    return np.divide(c, np.maximum(norms, 1e-6))


def _find_active_ui_avatar_crops(rgb: Image.Image) -> List[Image.Image]:
    """Locate active highlighted party-strip avatar on skill/talent/build UI screens and extract clean inner crops."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    if w < 400 or h < 250:
        return []

    def _outer_gold_score(cx: int, cy: int, rad: int) -> float:
        r = max(14, rad)
        y0, y1 = max(0, cy - int(r * 1.6)), min(h, cy + int(r * 1.6))
        x0, x1 = max(0, cx - int(r * 1.6)), min(w, cx + int(r * 1.6))
        patch = arr[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.hypot(xx - cx, yy - cy)
        # Check halo/star ring strictly OUTSIDE avatar disk so hair color never causes false triggers
        outer_ring = (dist >= r * 1.04) & (dist <= r * 1.55)
        if not outer_ring.any():
            return 0.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 100)
        return float(gold[outer_ring].mean())

    def _refine_circle_center(cx0: int, cy0: int, rad0: int) -> Tuple[int, int, int]:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        best_s = (-1.0, cx0, cy0, rad0)
        for dy in range(-4, 8):
            for dx in range(-4, 5):
                ux, uy = cx0 + dx, cy0 + dy
                for r in range(max(14, rad0 - 2), rad0 + 5):
                    xs = np.clip(np.round(ux + r * cos_a).astype(int), 0, w - 1)
                    ys = np.clip(np.round(uy + r * sin_a).astype(int), 0, h - 1)
                    score = float(mag[ys, xs].mean())
                    if score > best_s[0]:
                        best_s = (score, ux, uy, r)
        return best_s[1], best_s[2], best_s[3]

    # 1. Right-side vertical circular party strip (WuWa Forte / Echo / Weapon / Overview)
    rx0 = int(w * 0.89)
    gray_r = cv2.cvtColor(arr[:, rx0:], cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray_r, (5, 5), 1.2),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(24, int(h * 0.075)),
        param1=80,
        param2=22,
        minRadius=max(12, int(h * 0.03)),
        maxRadius=max(28, int(h * 0.075)),
    )
    cands: List[Tuple[float, int, int, int]] = []
    if circles is not None:
        raw_circles = []
        for cx_s, cy_s, rad_f in circles[0]:
            cx, cy, rad = int(round(rx0 + cx_s)), int(round(cy_s)), int(round(rad_f))
            if int(h * 0.06) <= cy <= int(h * 0.84):
                raw_circles.append((cx, cy, rad))
        for cx, cy, rad in raw_circles:
            g_score = _outer_gold_score(cx, cy, rad)
            cands.append((g_score, cx, cy, rad))

    # 2. Top horizontal party strip fallback (GI / HSR) if right strip absent
    if len(cands) < 2:
        ty1 = int(h * 0.16)
        strip_t = arr[:ty1, int(w * 0.12) : int(w * 0.92)]
        bg_t = np.median(strip_t[:12, :40].reshape(-1, 3), axis=0)
        mask_t = (np.abs(strip_t.astype(np.float32) - bg_t).max(axis=2) > 25).astype(np.uint8)
        mask_t = cv2.morphologyEx(mask_t, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        num_t, _, stats_t, cent_t = cv2.connectedComponentsWithStats(mask_t)
        for k in range(1, num_t):
            _, _, bw, bh, area = stats_t[k]
            if 30 <= bw <= 105 and 30 <= bh <= 105 and 0.68 <= bw / float(bh) <= 1.45 and area >= 700:
                cx = int(w * 0.12 + cent_t[k][0])
                cy = int(cent_t[k][1])
                rad = int(min(bw, bh) // 2)
                g_score = _outer_gold_score(cx, cy, rad) + (area / 100000.0)
                cands.append((g_score, cx, cy, rad))

    if not cands:
        return []
    cands.sort(reverse=True)
    best_gold, cx0, cy0, rad0 = cands[0]
    if len(cands) < 2 and best_gold < 0.015:
        return []
    rcx, rcy, rrad = _refine_circle_center(cx0, cy0, rad0)
    crops: List[Image.Image] = []
    for ux, uy in ((rcx, rcy), (rcx, max(0, rcy - 1))):
        for frac in (0.78, 0.86, 0.94):
            s = max(16, int(round(rrad * frac)))
            sq = rgb.crop((max(0, ux - s), max(0, uy - s), min(w, ux + s), min(h, uy + s)))
            crops.extend([sq, ImageOps.mirror(sq)])
    return crops


def scan_image(image_bytes: bytes, game_hint: str = "auto") -> Dict[str, Any]:
    t0 = time.perf_counter()
    idx = load_index()
    clip_vectors: np.ndarray = idx["clip_vectors"]
    clip_mean: np.ndarray = idx["clip_mean"]
    cnn_vectors: np.ndarray = idx["cnn_vectors"]
    cnn_mean: np.ndarray = idx["cnn_mean"]
    cv_vectors: np.ndarray = idx["cv_vectors"]
    cv_mean: np.ndarray = idx["cv_mean"]
    char_ids: List[str] = idx["char_ids"]
    game_ids: List[str] = idx["game_ids"]
    view_types: List[str] = idx.get("view_types") or ["full"] * len(char_ids)

    if len(char_ids) == 0 or cnn_vectors.shape[0] == 0:
        raise ValueError("Portrait index is empty. Run sync_data.py first.")

    img = Image.open(io.BytesIO(image_bytes))
    rgb = _trim_uniform_borders(_composite_rgba(img))
    w, h = rgb.size

    # Multi-scale + Salient Subject + Horizontal Flip + Build-Screenshot crops
    query_imgs: List[Image.Image] = [rgb, ImageOps.mirror(rgb)]
    salient = _detect_anime_face_crops(rgb)
    query_imgs.extend(salient)
    if salient:
        query_imgs.append(ImageOps.mirror(salient[0]))

    side = min(w, h)
    x0 = max(0, (w - side) // 2)
    query_imgs.append(rgb.crop((x0, 0, x0 + side, side)))
    if h >= w * 1.15:
        query_imgs.append(rgb.crop((int(w * 0.12), int(h * 0.03), int(w * 0.88), int(h * 0.58))))
        query_imgs.append(rgb.crop((int(w * 0.05), 0, int(w * 0.95), int(h * 0.72))))
    elif w >= h * 1.15:
        query_imgs.append(rgb.crop((0, 0, max(1, int(w * 0.44)), max(1, int(h * 0.95)))))
        query_imgs.append(rgb.crop((int(w * 0.04), 0, min(w, int(w * 0.50)), h)))
        query_imgs.append(rgb.crop((int(w * 0.28), 0, int(w * 0.72), max(1, int(h * 0.92)))))
        query_imgs.append(rgb.crop((int(w * 0.52), 0, w, max(1, int(h * 0.95)))))

    ocr_info = extract_build_ocr_info(rgb)
    ocr_matched_ids = set(ocr_info.get("matched_char_ids") or [])
    weapon_hint_ids = set(ocr_info.get("weapon_hint_ids") or [])
    detected_ui_game = ocr_info.get("detected_ui_game")
    screen_type = ocr_info.get("screen_type") or "stats_overview"

    valid_hint = game_hint.lower().strip() if game_hint else "auto"
    effective_game = valid_hint if valid_hint in {"wuwa", "gi", "zzz", "hsr"} else (detected_ui_game or "auto")
    if effective_game in {"wuwa", "gi", "zzz", "hsr"}:
        mask = [i for i, g in enumerate(game_ids) if g == effective_game]
        ocr_matched_ids = {cid for cid in ocr_matched_ids if cid.startswith(f"{effective_game}-")}
        weapon_hint_ids = {cid for cid in weapon_hint_ids if cid.startswith(f"{effective_game}-")}
    else:
        mask = list(range(len(char_ids)))

    if not mask:
        mask = list(range(len(char_ids)))

    q_clip = _center_queries(extract_clip_batch(query_imgs, batch_size=len(query_imgs)), clip_mean)
    q_cnn = _center_queries(extract_cnn_batch(query_imgs, batch_size=len(query_imgs)), cnn_mean)
    q_cv = _center_queries(np.vstack([extract_cv_vector(qi) for qi in query_imgs]), cv_mean)

    clip_sims = cosine_similarity(q_clip, clip_vectors[mask])
    cnn_sims = cosine_similarity(q_cnn, cnn_vectors[mask])
    cv_sims = cosine_similarity(q_cv, cv_vectors[mask])

    # 3-Model Semantic + Convolutional + Classical CV Ensemble (heavy CLIP semantic weight for unseen art styles)
    hybrid_sims = 0.72 * clip_sims + 0.20 * cnn_sims + 0.08 * cv_sims
    best_view_idx = hybrid_sims.argmax(axis=0)

    # Dedicated UI Avatar-Strip branch when scanning skill trees or UI screens with no text name match
    ui_avatar_scores: Dict[str, float] = {}
    if screen_type == "talent_tree" or (not ocr_matched_ids and ocr_info.get("has_build_text")):
        ui_crops = _find_active_ui_avatar_crops(rgb)
        if ui_crops:
            strict_icon_mask = [idx_m for idx_m in mask if view_types[idx_m] == "icon"]
            icon_mask = strict_icon_mask if len(strict_icon_mask) >= 15 else ([idx_m for idx_m in mask if view_types[idx_m] in ("icon", "head")] or mask)
            u_clip = _center_queries(extract_clip_batch(ui_crops, batch_size=len(ui_crops)), clip_mean)
            u_cnn = _center_queries(extract_cnn_batch(ui_crops, batch_size=len(ui_crops)), cnn_mean)
            u_cv = _center_queries(np.vstack([extract_cv_vector(ui_q) for ui_q in ui_crops]), cv_mean)
            s_mat = (
                0.65 * cosine_similarity(u_clip, clip_vectors[icon_mask])
                + 0.20 * cosine_similarity(u_cnn, cnn_vectors[icon_mask])
                + 0.15 * cosine_similarity(u_cv, cv_vectors[icon_mask])
            )
            topk = np.sort(s_mat, axis=0)[-min(3, s_mat.shape[0]):, :].mean(axis=0)
            u_sims = 0.45 * s_mat.max(axis=0) + 0.55 * topk
            for pos_u, val_u in enumerate(u_sims):
                cid_u = char_ids[icon_mask[pos_u]]
                fv = float(val_u)
                if cid_u not in ui_avatar_scores or fv > ui_avatar_scores[cid_u]:
                    ui_avatar_scores[cid_u] = fv

    char_best: Dict[str, Tuple[float, float, float]] = {}
    for pos in range(len(mask)):
        q_idx = int(best_view_idx[pos])
        h_val = float(hybrid_sims[q_idx, pos])
        c_val = float(clip_sims[q_idx, pos])
        v_val = float(cnn_sims[q_idx, pos])
        cid = char_ids[mask[pos]]
        if cid in ui_avatar_scores:
            if screen_type == "talent_tree":
                h_val = ui_avatar_scores[cid]
                c_val = max(c_val, ui_avatar_scores[cid])
            elif ui_avatar_scores[cid] > h_val:
                h_val = 0.55 * h_val + 0.45 * ui_avatar_scores[cid]
                c_val = max(c_val, ui_avatar_scores[cid])
        if cid in weapon_hint_ids:
            h_val = min(0.95, h_val + 0.07)
        if cid in ocr_matched_ids:
            h_val = min(0.999, max(h_val + 0.45, 0.96))
        if cid not in char_best or h_val > char_best[cid][0]:
            char_best[cid] = (h_val, c_val, v_val)

    ranked = sorted(char_best.items(), key=lambda kv: kv[1][0], reverse=True)[:5]

    top_5: List[Dict[str, Any]] = []
    for cid, (h_score, clip_score, cnn_score) in ranked:
        confidence = round(max(1.0, min(99.9, h_score * 100.0)), 1)
        char_obj = get_character(cid)
        if char_obj:
            top_5.append(
                {
                    "character": char_obj,
                    "game_id": char_obj["game_id"],
                    "confidence": confidence,
                    "raw_similarity": round(h_score, 4),
                    "clip_similarity": round(clip_score, 4),
                    "cnn_similarity": round(cnn_score, 4),
                }
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    best = top_5[0] if top_5 else None
    upgrade_advice = (
        generate_build_upgrade_advice(best["character"], ocr_info)
        if best and best.get("character")
        else ""
    )
    return {
        "detected_game": best["game_id"] if best else (valid_hint if valid_hint != "auto" else "wuwa"),
        "matched_character": best["character"] if best else None,
        "confidence": best["confidence"] if best else 0.0,
        "top_5_matches": top_5,
        "ocr_info": ocr_info,
        "upgrade_advice": upgrade_advice,
        "model_info": {
            "backbone": "CLIP ViT-B/32 (512-D) + MobileNetV2 (1280-D)",
            "image_processing": "OpenCV AnimeFace + CLAHE + Sobel HOG + Joint HSV + RapidOCR",
            "fusion": "0.55 CLIP ViT-B/32 + 0.30 MobileNetV2 + 0.15 OpenCV",
            "indexed_views": len(char_ids),
            "inference_ms": elapsed_ms,
        },
    }
