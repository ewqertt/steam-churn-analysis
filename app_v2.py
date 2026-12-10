import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import math
import time
import re
from datetime import datetime
from zoneinfo import ZoneInfo
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_curve, roc_auc_score, f1_score, accuracy_score

# ==========================================
# 1. 頁面設定與 Steam 深色展覽風 CSS
# ==========================================
st.set_page_config(
    page_title="Steam 遊戲體檢儀｜找出真正害玩家退坑的原因",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #1b2838 0%, #0e1117 45%, #0b0e14 100%);
    }
    .hero-banner {
        background: linear-gradient(100deg, rgba(23,26,33,0.97) 0%, rgba(36,64,88,0.90) 100%);
        border: 1px solid #2a475e;
        border-left: 6px solid #66c0f4;
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .hero-title {
        font-size: 28px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 6px;
        letter-spacing: 0.4px;
    }
    .hero-sub {
        font-size: 15px;
        color: #d6e4f0;
        line-height: 1.6;
    }
    .step-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-top: 14px;
    }
    .step-box {
        background: rgba(14, 17, 23, 0.65);
        border: 1px solid rgba(102, 192, 244, 0.25);
        border-radius: 10px;
        padding: 10px 14px;
    }
    .step-num { font-size: 12px; font-weight: 800; color: #66c0f4; margin-bottom: 3px; }
    .step-text { font-size: 13px; color: #e6edf3; line-height: 1.45; }
    .picker-header {
        background: rgba(23, 26, 33, 0.9);
        border: 1px solid #2a475e;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 14px;
    }
    .genre-pill {
        display: inline-block;
        background: rgba(78, 205, 196, 0.14);
        color: #4ecdc4;
        border: 1px solid rgba(78, 205, 196, 0.4);
        border-radius: 16px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 700;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .verdict-box {
        background: linear-gradient(90deg, rgba(255,75,75,0.16) 0%, rgba(23,26,33,0.95) 75%);
        border: 1px solid rgba(255,75,75,0.55);
        border-left: 6px solid #ff4b4b;
        border-radius: 12px;
        padding: 14px 20px;
        margin: 12px 0 18px 0;
    }
    .verdict-title { font-size: 18px; font-weight: 800; color: #ff8a8a; margin-bottom: 4px; }
    .verdict-body { font-size: 14.5px; color: #eef4fa; line-height: 1.6; }
    .kpi-card {
        background: linear-gradient(145deg, #171a21 0%, #1e2532 100%);
        border: 1px solid #2a3f5a;
        border-radius: 12px;
        padding: 16px 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.28);
    }
    .kpi-title { font-size: 13.5px; color: #c7d5e0; margin-bottom: 6px; font-weight: 700; }
    .kpi-value { font-size: 28px; font-weight: 800; margin-bottom: 4px; }
    .kpi-desc { font-size: 12px; color: #8fb8d6; }
    .review-card {
        background-color: #16202d;
        border: 1px solid #2a475e;
        border-left: 4px solid #ff4b4b;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
        line-height: 1.65;
        color: #e6edf3;
    }
    .review-meta { font-size: 12.5px; color: #66c0f4; font-weight: 700; margin-bottom: 6px; }
    .kw-highlight {
        background-color: rgba(255, 75, 75, 0.28);
        color: #ff8a8a;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: bold;
        border-bottom: 1px solid #ff4b4b;
    }
    .action-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        align-items: stretch;
    }
    .action-card {
        background: #171d29;
        border: 1px solid #2c3e50;
        border-radius: 12px;
        padding: 16px 18px;
        box-sizing: border-box;
        height: 100%;
    }
    .explain-strip {
        background: rgba(102, 192, 244, 0.08);
        border: 1px solid rgba(102, 192, 244, 0.28);
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 14px;
        font-size: 14px;
        color: #dce9f5;
        line-height: 1.6;
    }
    .chart-note {
        background: rgba(23, 29, 41, 0.85);
        border-left: 3px solid #66c0f4;
        border-radius: 6px;
        padding: 9px 13px;
        margin-top: -6px;
        margin-bottom: 16px;
        font-size: 13px;
        color: #c7d5e0;
        line-height: 1.55;
    }
    .dot-blue {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background-color: #66c0f4; margin-right: 7px;
    }
    .dot-red {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background-color: #ff4b4b; margin-right: 7px;
    }
    @media (max-width: 768px) {
        .step-grid, .action-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">Steam 遊戲體檢儀：找出「真正害玩家退坑」的致命傷</div>
    <div class="hero-sub">
        玩家給負評時，有些只是嘴上抱怨、隔天照樣玩；有些卻是<strong>罵完再也不開遊戲，甚至直接退款</strong>。<br>
        這套系統即時連線 Steam 官方 API 讀取真實玩家評論與後續遊玩紀錄，從海量留言中揪出<strong>最致命的退坑原因</strong>，並自動推薦<strong>同類型競品</strong>進行橫向比較。
    </div>
    <div class="step-grid">
        <div class="step-box">
            <div class="step-num">STEP 1｜即時抓評論＋看後續遊玩時數</div>
            <div class="step-text">比對「寫負評時」與「總遊玩時數」，分辨玩家是嘴上抱怨，還是真的退坑了。</div>
        </div>
        <div class="step-box">
            <div class="step-num">STEP 2｜分句拆解，不誤傷優點</div>
            <div class="step-text">把「畫面很美，但一直閃退」拆成子句分析，精準歸類五大痛點，不誤判好評。</div>
        </div>
        <div class="step-box">
            <div class="step-num">STEP 3｜算出 0～100 修復急迫度排行</div>
            <div class="step-text">結合負評母體統計檢定與機器學習驗證，給出「馬上修 / 近期修 / 慢慢調」決策建議。</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 2. 領域關鍵字詞典與同類型競品庫（純粹遊戲索引，不含任何模擬評論）
# ==========================================
ASPECT_KEYWORDS = {
    "效能與 Bug": ["閃退", "崩潰", "優化", "幀數", "fps", "黑屏", "卡死", "bug", "報錯", "顯卡", "掉幀", "當機", "著色器", "卡頓", "記憶體"],
    "網路連線": ["連線", "伺服器", "斷線", "延遲", "ping", "封包", "掉線", "土豆", "連不上", "匹配不到", "網路", "回溯"],
    "遊戲機制": ["玩法", "機制", "外掛", "作弊", "舉報", "手感", "地圖", "空氣牆", "匹配", "隊友", "通行證", "無聊", "引導", "視角", "尋路"],
    "數值平衡": ["平衡", "削弱", "增強", "超模", "傷害", "武器", "英雄", "角色", "數值", "強度", "破格", "難度", "判定"],
    "畫面美術": ["畫質", "畫面", "美術", "建模", "光影", "貼圖", "特效", "解像度", "解析度", "風格", "風景", "音樂"]
}

ASPECT_PLAIN_DESC = {
    "效能與 Bug": "閃退、黑屏、掉幀卡頓或遊戲當機",
    "網路連線": "伺服器斷線、高延遲跳 Ping 或連不上線",
    "遊戲機制": "外掛作弊、空氣牆、匹配失衡或玩法卡關",
    "數值平衡": "角色武器太強/太弱、後期難度失衡",
    "畫面美術": "畫質模糊、貼圖延遲載入或視覺表現"
}

POS_WORDS = ["神作", "優秀", "精緻", "流暢", "好玩", "推薦", "喜歡", "超美", "滿意", "不錯", "穩定", "良心", "歡樂", "震撼", "頂尖", "很棒", "很頂"]
NEG_WORDS = ["爛", "差", "垃圾", "失望", "噁心", "退費", "退款", "毀了", "無語", "勸退", "折磨", "坐牢", "沒救", "慢", "煩", "糟糕", "嚴重", "崩潰", "閃退", "失衡"]

CHINESE_GAME_MAP = {
    "黑神話": {"appid": "2358720", "name": "Black Myth: Wukong (黑神話：悟空)"},
    "悟空": {"appid": "2358720", "name": "Black Myth: Wukong (黑神話：悟空)"},
    "帕魯": {"appid": "1623730", "name": "Palworld (幻獸帕魯)"},
    "幻獸帕魯": {"appid": "1623730", "name": "Palworld (幻獸帕魯)"},
    "絕地求生": {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (絕地求生)"},
    "吃雞": {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (絕地求生)"},
    "艾爾登法環": {"appid": "1245620", "name": "ELDEN RING (艾爾登法環)"},
    "法環": {"appid": "1245620", "name": "ELDEN RING (艾爾登法環)"},
    "隻狼": {"appid": "814380", "name": "Sekiro: Shadows Die Twice (隻狼：暗影雙死)"},
    "賽博朋克": {"appid": "1091500", "name": "Cyberpunk 2077 (電馭叛客 2077)"},
    "電馭叛客": {"appid": "1091500", "name": "Cyberpunk 2077 (電馭叛客 2077)"},
    "巫師": {"appid": "292030", "name": "The Witcher 3: Wild Hunt (巫師 3)"},
    "魔物獵人": {"appid": "2246340", "name": "Monster Hunter Wilds (魔物獵人 荒野)"},
    "柏德之門": {"appid": "1086940", "name": "Baldur's Gate 3 (柏德之門 3)"},
    "cs2": {"appid": "730", "name": "Counter-Strike 2 (CS2)"},
    "apex": {"appid": "1172470", "name": "Apex Legends"},
    "虹彩六號": {"appid": "359550", "name": "Rainbow Six Siege (虹彩六號：圍攻行動)"},
    "絕地戰兵": {"appid": "553850", "name": "HELLDIVERS 2 (絕地戰兵 2)"},
    "瓦爾海姆": {"appid": "892970", "name": "Valheim (瓦爾海姆)"},
    "方舟": {"appid": "2399830", "name": "ARK: Survival Ascended (方舟：生存飛升)"},
    "rust": {"appid": "252490", "name": "Rust"},
    "星露谷": {"appid": "413150", "name": "Stardew Valley (星露谷物語)"},
    "文明": {"appid": "289070", "name": "Civilization VI (文明帝國 VI)"},
    "都市天際線": {"appid": "949230", "name": "Cities: Skylines II (都市：天際線 2)"},
    "地平線": {"appid": "1551360", "name": "Forza Horizon 5 (極限競速：地平線 5)"},
    "2k": {"appid": "2878980", "name": "NBA 2K25"},
    "fc": {"appid": "2669320", "name": "EA SPORTS FC 25"}
}

SAME_GENRE_CATALOG = [
    {"appid": "2358720", "name": "Black Myth: Wukong (黑神話：悟空)", "short": "黑神話：悟空", "category": "動作 RPG", "genres": ["動作", "角色扮演", "冒險", "Action", "RPG", "Adventure"]},
    {"appid": "1245620", "name": "ELDEN RING (艾爾登法環)", "short": "艾爾登法環", "category": "動作 RPG", "genres": ["動作", "角色扮演", "Action", "RPG"]},
    {"appid": "814380", "name": "Sekiro: Shadows Die Twice (隻狼：暗影雙死)", "short": "隻狼：暗影雙死", "category": "動作 RPG", "genres": ["動作", "冒險", "Action", "Adventure"]},
    {"appid": "2246340", "name": "Monster Hunter Wilds (魔物獵人 荒野)", "short": "魔物獵人 荒野", "category": "動作 RPG", "genres": ["動作", "角色扮演", "冒險", "Action", "RPG", "Adventure"]},
    {"appid": "1091500", "name": "Cyberpunk 2077 (電馭叛客 2077)", "short": "電馭叛客 2077", "category": "開放世界 RPG", "genres": ["角色扮演", "動作", "RPG", "Action"]},
    {"appid": "292030", "name": "The Witcher 3: Wild Hunt (巫師 3)", "short": "巫師 3：狂獵", "category": "開放世界 RPG", "genres": ["角色扮演", "RPG"]},
    {"appid": "1086940", "name": "Baldur's Gate 3 (柏德之門 3)", "short": "柏德之門 3", "category": "角色扮演 RPG", "genres": ["角色扮演", "策略", "冒險", "RPG", "Strategy", "Adventure"]},
    {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (絕地求生)", "short": "PUBG 絕地求生", "category": "多人射擊競技", "genres": ["動作", "冒險", "大型多人連線", "免費遊玩", "Action", "Massively Multiplayer", "Free To Play"]},
    {"appid": "1172470", "name": "Apex Legends", "short": "Apex Legends", "category": "多人射擊競技", "genres": ["動作", "冒險", "免費遊玩", "Action", "Free To Play"]},
    {"appid": "730", "name": "Counter-Strike 2 (CS2)", "short": "CS2", "category": "多人射擊競技", "genres": ["動作", "免費遊玩", "Action", "Free To Play"]},
    {"appid": "359550", "name": "Rainbow Six Siege (虹彩六號：圍攻行動)", "short": "虹彩六號：圍攻行動", "category": "多人射擊競技", "genres": ["動作", "Action"]},
    {"appid": "553850", "name": "HELLDIVERS 2 (絕地戰兵 2)", "short": "絕地戰兵 2", "category": "多人合作射擊", "genres": ["動作", "Action"]},
    {"appid": "1623730", "name": "Palworld (幻獸帕魯)", "short": "幻獸帕魯", "category": "開放世界生存", "genres": ["動作", "冒險", "獨立", "角色扮演", "搶先體驗", "Action", "Adventure", "Indie", "RPG"]},
    {"appid": "2399830", "name": "ARK: Survival Ascended (方舟：生存飛升)", "short": "方舟：生存飛升", "category": "開放世界生存", "genres": ["動作", "冒險", "獨立", "角色扮演", "大型多人連線", "Action", "Adventure", "Indie", "RPG"]},
    {"appid": "892970", "name": "Valheim (瓦爾海姆)", "short": "瓦爾海姆", "category": "開放世界生存", "genres": ["動作", "冒險", "獨立", "角色扮演", "Action", "Adventure", "Indie", "RPG"]},
    {"appid": "252490", "name": "Rust", "short": "Rust 腐蝕", "category": "多人開放世界生存", "genres": ["動作", "冒險", "獨立", "大型多人連線", "角色扮演", "Action", "Adventure", "Indie", "Massively Multiplayer"]},
    {"appid": "2878980", "name": "NBA 2K25", "short": "NBA 2K25", "category": "運動競技", "genres": ["運動", "模擬", "Sports", "Simulation"]},
    {"appid": "2669320", "name": "EA SPORTS FC 25", "short": "EA SPORTS FC 25", "category": "運動競技", "genres": ["運動", "模擬", "Sports", "Simulation"]},
    {"appid": "1551360", "name": "Forza Horizon 5 (極限競速：地平線 5)", "short": "極限競速：地平線 5", "category": "競速模擬", "genres": ["競速", "運動", "模擬", "動作", "Racing", "Sports", "Simulation"]},
    {"appid": "227300", "name": "Euro Truck Simulator 2 (歐洲卡車模擬 2)", "short": "歐洲卡車模擬 2", "category": "模擬經營", "genres": ["模擬", "獨立", "Simulation", "Indie"]},
    {"appid": "289070", "name": "Civilization VI (文明帝國 VI)", "short": "文明帝國 VI", "category": "策略模擬", "genres": ["策略", "Strategy"]},
    {"appid": "949230", "name": "Cities: Skylines II (都市：天際線 2)", "short": "都市：天際線 2", "category": "模擬經營", "genres": ["模擬", "策略", "Simulation", "Strategy"]},
    {"appid": "413150", "name": "Stardew Valley (星露谷物語)", "short": "星露谷物語", "category": "休閒模擬 RPG", "genres": ["獨立", "角色扮演", "模擬", "休閒", "Indie", "RPG", "Simulation", "Casual"]}
]

CURATED_PEER_MAP = {
    "2358720": ["1245620", "814380", "2246340"],
    "1245620": ["2358720", "814380", "2246340"],
    "814380":  ["2358720", "1245620", "2246340"],
    "2246340": ["2358720", "1245620", "814380"],
    "1091500": ["292030", "1245620", "1086940"],
    "578080":  ["1172470", "730", "359550"],
    "1172470": ["578080", "730", "359550"],
    "730":     ["578080", "1172470", "359550"],
    "359550":  ["730", "578080", "1172470"],
    "553850":  ["578080", "1172470", "359550"],
    "1623730": ["2399830", "892970", "252490"],
    "2399830": ["1623730", "892970", "252490"],
    "892970":  ["1623730", "2399830", "252490"],
    "252490":  ["1623730", "2399830", "892970"],
    "2878980": ["2669320", "1551360", "227300"],
    "2669320": ["2878980", "1551360", "227300"],
}

CATALOG_BY_ID = {g["appid"]: g for g in SAME_GENRE_CATALOG}

# ==========================================
# 3. 核心演算法、Steam API 即時抓取與統計檢定引擎
# ==========================================
def classify_lifecycle(hrs):
    if hrs <= 2.0:
        return "1. 黃金首兩小時棄坑 (≤2小時)"
    elif hrs <= 20.0:
        return "2. 玩沒幾天棄坑 (2~20小時)"
    return "3. 老玩家心寒 (>20小時)"

def calc_odds_ratio_ci_pvalue(a, b, c, d):
    ap, bp, cp, dp = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_val = (ap * dp) / (bp * cp)
    se_log_or = math.sqrt((1.0 / ap) + (1.0 / bp) + (1.0 / cp) + (1.0 / dp))
    ci_low = math.exp(math.log(or_val) - 1.96 * se_log_or)
    ci_high = math.exp(math.log(or_val) + 1.96 * se_log_or)

    n = a + b + c + d
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom <= 0 or n <= 0:
        return round(or_val, 2), round(ci_low, 2), round(ci_high, 2), 1.0
    chi2 = (n * ((a * d - b * c) ** 2)) / denom
    p_val = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return round(or_val, 2), round(ci_low, 2), round(ci_high, 2), p_val

def highlight_keywords(text, aspect_name):
    escaped = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    kws = ASPECT_KEYWORDS.get(aspect_name, []) + NEG_WORDS
    for kw in sorted(set(kws), key=len, reverse=True):
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        escaped = pattern.sub(lambda m: f'<span class="kw-highlight">{m.group(0)}</span>', escaped)
    return escaped

@st.cache_data(ttl=3600)
def get_game_details(appid):
    """取得 Steam 遊戲的最新封面圖、官方類型標籤與是否免費"""
    if not str(appid).isdigit():
        return {"header_image": None, "genres": [], "is_free": False}
    headers = {"User-Agent": "Mozilla/5.0"}
    header_url = None
    genres = []
    is_free = False
    try:
        res = requests.get(
            f"https://store.steampowered.com/api/appdetails?appids={appid}&l=tchinese",
            headers=headers, timeout=6
        )
        if res.status_code == 200:
            clean_txt = res.text.lstrip('\ufeff').strip()
            data = json.loads(clean_txt).get(str(appid), {})
            if data.get("success") and data.get("data"):
                info = data["data"]
                header_url = info.get("header_image")
                is_free = bool(info.get("is_free", False))
                genres = [g.get("description", "") for g in info.get("genres", []) if g.get("description")]
    except Exception:
        pass

    if not genres and str(appid) in CATALOG_BY_ID:
        genres = [g for g in CATALOG_BY_ID[str(appid)]["genres"] if re.search(r'[\u4e00-\u9fff]', g)]

    if not header_url:
        for url in [
            f"https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{appid}/header.jpg",
            f"https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg"
        ]:
            try:
                if requests.head(url, headers=headers, timeout=3).status_code == 200:
                    header_url = url
                    break
            except Exception:
                pass

    return {"header_image": header_url, "genres": genres, "is_free": is_free}

def get_game_header_url(appid):
    return get_game_details(appid).get("header_image")

def recommend_same_genre_games(appid, game_name="", top_k=3):
    aid = str(appid) if appid else ""
    details = get_game_details(aid) if aid.isdigit() else {"genres": []}
    target_genres = details.get("genres", [])

    if aid in CURATED_PEER_MAP:
        recs = [CATALOG_BY_ID[pid] for pid in CURATED_PEER_MAP[aid] if pid in CATALOG_BY_ID and pid != aid]
        return recs[:top_k], target_genres

    name_low = str(game_name).lower()
    inferred_genres = list(target_genres)
    if any(k in name_low for k in ["nba", "2k", "fc ", "fifa", "madden", "mlb", "wwe", "tennis"]):
        inferred_genres += ["運動", "模擬", "Sports", "Simulation"]
    elif any(k in name_low for k in ["forza", "f1", "need for speed", "racing", "rally", "競速"]):
        inferred_genres += ["競速", "運動", "Racing", "Sports"]
    elif any(k in name_low for k in ["call of duty", "battlefield", "valorant", "counter-strike", "shooter", "pubg", "apex"]):
        inferred_genres += ["動作", "大型多人連線", "免費遊玩", "Action", "Free To Play"]
    elif any(k in name_low for k in ["survival", "craft", "生存", "建造", "方舟", "帕魯"]):
        inferred_genres += ["冒險", "獨立", "角色扮演", "Adventure", "Indie", "RPG"]
    elif any(k in name_low for k in ["civilization", "total war", "age of empires", "cities", "策略", "模擬"]):
        inferred_genres += ["策略", "模擬", "Strategy", "Simulation"]

    target_set = set(g.lower() for g in inferred_genres if g)
    scored = []
    for item in SAME_GENRE_CATALOG:
        if item["appid"] == aid:
            continue
        item_set = set(g.lower() for g in item["genres"])
        overlap = len(target_set & item_set)
        bonus = 0
        for special in ["運動", "sports", "競速", "racing", "策略", "strategy", "模擬", "simulation", "免費遊玩", "free to play", "獨立", "indie"]:
            if special in target_set and special in item_set:
                bonus += 2
        scored.append((overlap + bonus, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored and scored[0][0] > 0:
        recs = [x[1] for x in scored[:top_k]]
    else:
        recs = [CATALOG_BY_ID["1245620"], CATALOG_BY_ID["814380"], CATALOG_BY_ID["2246340"]]
    return recs, (target_genres if target_genres else [g for g in inferred_genres if re.search(r'[\u4e00-\u9fff]', g)][:3])

@st.cache_data(ttl=600)
def smart_steam_search(term):
    if not term or not term.strip():
        return []
    term_clean = term.strip().lower()
    results, seen_ids = [], set()
    for zh_kw, info in CHINESE_GAME_MAP.items():
        if zh_kw in term_clean or term_clean in zh_kw:
            appid = info["appid"]
            if appid not in seen_ids:
                results.append({"appid": appid, "name": info["name"], "display": f"{info['name']} ({appid})"})
                seen_ids.add(appid)
    try:
        url = f"https://store.steampowered.com/api/storesearch/?term={term_clean}&l=zh-tw&cc=TW"
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if res.status_code == 200:
            clean_txt = res.text.lstrip('\ufeff').strip()
            for item in json.loads(clean_txt).get("items", []):
                appid, name = str(item.get("id")), str(item.get("name"))
                if appid not in seen_ids:
                    results.append({"appid": appid, "name": name, "display": f"{name} ({appid})"})
                    seen_ids.add(appid)
    except Exception:
        pass
    return results

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

# Steam 於 2026/10/22 停用舊的 store.steampowered.com/appreviews 端點，
# 改用官方 Web API：IUserReviewsService/GetAppReviews（不需金鑰，參數以 input_json 傳遞）
STEAM_REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
FILTER_RECENT = 1          # k_EUserReviewsAppReviewsFilter_Recent
REVIEW_TYPE_ALL = 0        # k_EUserReviewsReviewType_All
PURCHASE_TYPE_ALL = 1      # k_EUserReviewsPurchaseType_All
FETCH_TIME_BUDGET_SEC = 150  # 單一遊戲抓取的時間上限，避免畫面無限等待


def _steam_get_reviews_page(session, query, stats, deadline):
    """
    呼叫一次 GetAppReviews（含重試）。成功回傳 (資料 dict, 200)；失敗回傳 (None, 狀態碼或 None)。
    429 / 5xx / 逾時會依 Retry-After 或指數退避重試；其他 4xx 直接放棄。
    """
    last_code = None
    for attempt in range(4):
        if time.time() > deadline:
            stats["last_error"] = "超過抓取時間上限"
            return None, last_code
        stats["api_requests"] += 1
        try:
            resp = session.get(
                STEAM_REVIEWS_URL,
                params={"input_json": json.dumps(query, ensure_ascii=False)},
                timeout=20
            )
        except requests.exceptions.Timeout:
            stats["status_counts"]["Timeout"] = stats["status_counts"].get("Timeout", 0) + 1
            stats["last_error"] = "連線逾時"
            time.sleep(min(1.5 * (2 ** attempt), 12))
            continue
        except requests.exceptions.RequestException as e:
            name = type(e).__name__
            stats["status_counts"][name] = stats["status_counts"].get(name, 0) + 1
            stats["last_error"] = f"連線錯誤（{name}）"
            time.sleep(min(1.5 * (2 ** attempt), 12))
            continue

        last_code = resp.status_code
        stats["status_counts"][last_code] = stats["status_counts"].get(last_code, 0) + 1

        if last_code == 200:
            try:
                body = json.loads(resp.text.lstrip("\ufeff").strip())
            except ValueError:
                stats["last_error"] = "Steam 回應不是 JSON"
                time.sleep(min(1.5 * (2 ** attempt), 12))
                continue
            # 新版 Web API 會包在 {"response": {...}} 裡；沒有 success 欄位，以 HTTP 200 為準
            return (body.get("response", body) if isinstance(body, dict) else {}), 200

        if last_code == 429 or last_code >= 500:
            retry_after = resp.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 1.5 * (2 ** attempt)
            stats["last_error"] = f"HTTP {last_code}"
            time.sleep(min(wait, 15))
            continue

        # 400 / 403 / 404 等：重試也不會成功
        stats["last_error"] = f"HTTP {last_code}"
        return None, last_code

    return None, last_code


def _fetch_steam_raw_live(appid: str, target_count: int, min_days_ago: int = 14):
    """
    每次呼叫都直接向 Steam 官方 Web API 抓取最新真實評論（不使用 st.cache_data），
    排除近 N 天內未沉澱評論，並提取原生驗證欄位。
    回傳 (評論清單, 抓取紀錄 meta)。
    註：Steam 官方說明匿名請求的回應最多可能被 Steam 端快取 10 分鐘。
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": "SteamChurnAnalyzer/2.0 (academic data science project)",
        "Accept": "application/json",
    })
    reviews_dict = {}
    now_ts = time.time()
    cutoff_ts = int(now_ts - (min_days_ago * 86400))
    deadline = now_ts + FETCH_TIME_BUDGET_SEC
    stats = {"api_requests": 0, "api_ok_pages": 0, "status_counts": {}, "last_error": ""}
    use_date_filter = min_days_ago > 0
    stop_all = False

    # 先抓繁中與簡中；若不足 target_count 再以全語言補齊
    for lang in ["tchinese", "schinese", "all"]:
        if len(reviews_dict) >= target_count or stop_all:
            break
        cursor = "*"
        max_pages = (target_count // 100) + 8

        for _ in range(max_pages):
            if len(reviews_dict) >= target_count:
                break

            query = {
                "appid": int(appid),
                "filter": FILTER_RECENT,
                "languages": [lang],
                "review_type": REVIEW_TYPE_ALL,
                "purchase_type": PURCHASE_TYPE_ALL,
                "num_per_page": 100,
                "cursor": cursor,
            }
            if use_date_filter:
                # 直接請 Steam 排除「抓取前 N 天內」的評論，熱門遊戲不必翻過大量新評論
                query.update({
                    "date_range_start": cutoff_ts,
                    "date_range_end": int(now_ts) + 86400,
                    "date_range_exclude": True,
                })

            data, code = _steam_get_reviews_page(session, query, stats, deadline)

            if data is None and code == 400 and use_date_filter:
                # 若 Steam 不接受日期參數，改為不帶日期參數重抓（下方仍會在本地排除近 N 天評論）
                use_date_filter = False
                for k in ["date_range_start", "date_range_end", "date_range_exclude"]:
                    query.pop(k, None)
                data, code = _steam_get_reviews_page(session, query, stats, deadline)

            if data is None:
                # 連線／限流等錯誤與語言無關，停止抓取避免持續觸發限流
                stop_all = True
                break

            reviews = data.get("reviews") or []
            if not reviews:
                break  # 這個語言已經沒有更多評論，換下一個語言

            stats["api_ok_pages"] += 1
            for r in reviews:
                rid = str(r.get("recommendationid", ""))
                txt = str(r.get("review", "")).strip()
                ts_created = float(r.get("timestamp_created", 0) or 0)

                # 排除抓取日前 N 天內剛寫的評論，避免因觀察期不足導致 ΔT 誤判為流失（本地再檢查一次）
                if min_days_ago > 0 and ts_created > cutoff_ts:
                    continue

                if rid and rid not in reviews_dict and len(txt) >= 2:
                    author = r.get("author", {}) or {}
                    pt_forever = float(author.get("playtime_forever", 0) or 0)
                    pt_at_review = float(author.get("playtime_at_review", pt_forever) or 0)
                    pt_2weeks = float(author.get("playtime_last_two_weeks", 0) or 0)
                    last_played = float(author.get("last_played", 0) or 0)
                    post_mins = max(0.0, pt_forever - pt_at_review)
                    voted_up = bool(r.get("voted_up", False))
                    refunded = bool(r.get("refunded", False))

                    reviews_dict[rid] = {
                        "review_id": rid,
                        "text": txt,
                        "voted_up": voted_up,
                        "refunded": refunded,
                        "timestamp_created": ts_created,
                        "playtime_at_review_hrs": round(pt_at_review / 60.0, 1),
                        "playtime_2weeks_mins": pt_2weeks,
                        "days_since_last_played": round((now_ts - last_played) / 86400.0, 1) if last_played > 0 else np.nan,
                        "post_review_mins": post_mins,
                        "votes_up": int(r.get("votes_up", 0) or 0)
                    }
                    if len(reviews_dict) >= target_count:
                        break

            new_cursor = data.get("cursor")
            if not new_cursor or new_cursor == cursor:
                break
            cursor = new_cursor
            time.sleep(0.5)  # 匿名呼叫的限流較嚴，頁與頁之間稍微間隔

    meta = {
        "fetched_at": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "api_requests": stats["api_requests"],
        "api_ok_pages": stats["api_ok_pages"],
        "status_counts": {str(k): v for k, v in stats["status_counts"].items()},
        "last_error": stats["last_error"],
        "stopped_early": stop_all,
    }
    return list(reviews_dict.values()), meta


def describe_fetch_failure(meta):
    """把抓取紀錄轉成看得懂的失敗原因與建議"""
    counts = meta.get("status_counts", {}) or {}
    last_error = meta.get("last_error", "")
    if "429" in counts:
        return ("Steam 判定請求太頻繁（HTTP 429）。沒有金鑰的請求共用較低的頻率上限；"
                "部署在 Streamlit Cloud 時多個 App 共用同一組 IP，特別容易被限流。請等 3～5 分鐘再試，"
                "或在自己的電腦用 streamlit run 執行。")
    if "403" in counts:
        return "Steam 拒絕了這個連線（HTTP 403），常見於雲端主機的 IP 被擋。請改在自己的電腦執行，或稍後再試。"
    if "400" in counts:
        return "Steam 不接受這次的查詢參數（HTTP 400），請確認 AppID 是否正確。"
    if "404" in counts:
        return "找不到這個 AppID 的評論（HTTP 404），請確認 AppID 是否正確。"
    if any(k.startswith("5") for k in counts):
        return "Steam 伺服器暫時異常（HTTP 5xx），請稍後再試。"
    if last_error:
        return f"無法連上 Steam（{last_error}），請檢查網路後再試。"
    if meta.get("api_ok_pages", 0) == 0 and counts.get("200"):
        return "Steam 有正常回應，但符合條件的評論是 0 則。可以把「排除近 N 天內的評論」調小，或換一款評論較多的遊戲。"
    return "Steam 有回應，但沒有可用的評論。"


def fetch_steam_data(appid, target_count, churn_threshold_mins, min_days_ago=14, progress_bar=None, status_text=None):
    if progress_bar and status_text:
        progress_bar.progress(0.25)
        status_text.text(f"正在即時連線 Steam 官方 API 擷取最新真實評論（排除近 {min_days_ago} 天內未沉澱樣本）...")

    raw_list, meta = _fetch_steam_raw_live(str(appid), int(target_count), int(min_days_ago))

    if progress_bar and status_text:
        progress_bar.progress(0.85)
        status_text.text(f"已取得 {len(raw_list):,} 則真實評論，正在計算行為流失指標...")

    df = pd.DataFrame(raw_list)
    if df.empty:
        if progress_bar:
            progress_bar.empty()
        if status_text:
            status_text.empty()
        return pd.DataFrame(), "empty", meta

    df["is_churned"] = (~df["voted_up"].astype(bool)) & (df["post_review_mins"] <= churn_threshold_mins)
    df["timestamp_created"] = pd.to_numeric(df["timestamp_created"], errors="coerce")
    df = df.dropna(subset=["timestamp_created"])
    df["date"] = pd.to_datetime(df["timestamp_created"], unit="s", errors="coerce").dt.date
    df = df.dropna(subset=["date"]).head(target_count).reset_index(drop=True)

    if progress_bar and status_text:
        progress_bar.progress(1.0)

    meta["n_reviews"] = len(df)
    meta["review_date_min"] = str(df["date"].min())
    meta["review_date_max"] = str(df["date"].max())
    return df, "live", meta

def run_sentence_absa(df):
    results = []
    keyword_hits = {}
    for idx, row in df.iterrows():
        raw_text = str(row["text"])
        overall_neg = not bool(row["voted_up"])
        is_churned = bool(row["is_churned"])
        votes_up = max(0, int(row.get("votes_up", 0)))
        empathy_weight = 1.0 + np.log1p(votes_up)
        clauses = [c.strip().lower() for c in re.split(r'[，。！？；\n,.!?;]+', raw_text) if c.strip()]

        matched_aspects = {}
        for clause in clauses:
            has_pos = any(pw in clause for pw in POS_WORDS)
            has_neg = any(nw in clause for nw in NEG_WORDS)
            for aspect, keywords in ASPECT_KEYWORDS.items():
                hit_kws = [kw for kw in keywords if kw.lower() in clause]
                if hit_kws:
                    clause_is_neg = False if (has_pos and not has_neg) else (True if has_neg else overall_neg)
                    if clause_is_neg and is_churned:
                        for hk in hit_kws:
                            keyword_hits[hk] = keyword_hits.get(hk, 0) + 1
                    matched_aspects[aspect] = matched_aspects.get(aspect, False) or clause_is_neg

        for aspect, is_neg in matched_aspects.items():
            results.append({
                "review_idx": idx,
                "date": row["date"],
                "aspect": aspect,
                "is_neg": is_neg,
                "from_neg_review": overall_neg,   # 這則評論本身是不是負評（用來把 2×2 表限定在負評內）
                "is_churned_pain": is_neg and is_churned,
                "playtime_hrs": float(row["playtime_at_review_hrs"]),
                "lifecycle": classify_lifecycle(float(row["playtime_at_review_hrs"])),
                "votes_up": votes_up,
                "empathy_weight": empathy_weight,
                "text": raw_text.strip()
            })
    return pd.DataFrame(results), keyword_hits

def calculate_ppi(df_reviews, df_absa, prior_strength=10.0):
    if df_absa.empty:
        return pd.DataFrame()
    total_weighted = df_absa["empathy_weight"].sum()
    g_neg = df_absa["is_neg"].mean()
    # 流失相關指標只看「負評中的負面提及」，好評裡順口抱怨的句子不納入
    neg_pain_all = df_absa[df_absa["is_neg"] & df_absa["from_neg_review"]]
    g_churn = neg_pain_all["is_churned_pain"].mean() if not neg_pain_all.empty else 0.0

    # 【關鍵修正】2×2 列聯表僅在「負評母體」內比較（邊罵邊玩 vs. 罵完退坑），避免混入好評放大 OR
    neg_reviews = df_reviews[~df_reviews["voted_up"].astype(bool)]
    tot_neg_n = len(neg_reviews)
    tot_neg_churn = int(neg_reviews["is_churned"].sum())
    num_aspects = len(ASPECT_KEYWORDS)

    rows = []
    for asp in ASPECT_KEYWORDS.keys():
        sub = df_absa[df_absa["aspect"] == asp]
        if sub.empty:
            continue
        m_cnt = len(sub)
        n_cnt = int(sub["is_neg"].sum())                       # 所有評論中的負面提及（算平滑負評率用）
        sub_np = sub[sub["is_neg"] & sub["from_neg_review"]]   # 負評中負面提及此屬性者
        n_np = len(sub_np)
        c_cnt = int(sub_np["is_churned_pain"].sum())
        w_vol = sub["empathy_weight"].sum()

        # 僅在負評樣本內建立 2×2 表（四格加總 = 負評總數）
        a = c_cnt                                  # 負評中提到此痛點、且退坑
        b = max(0, n_np - c_cnt)                   # 負評中提到此痛點、沒退坑
        c = max(0, tot_neg_churn - a)              # 負評中沒提到此痛點、且退坑
        d = max(0, (tot_neg_n - n_np) - c)         # 負評中沒提到此痛點、沒退坑

        or_val, ci_low, ci_high, p_val = calc_odds_ratio_ci_pvalue(a, b, c, d)
        p_adj = min(1.0, p_val * num_aspects)  # Bonferroni 多重比較校正
        sig = (
            "< 0.001 ***" if p_adj < 0.001 else
            (f"{p_adj:.3f} **" if p_adj < 0.01 else
             (f"{p_adj:.3f} *" if p_adj < 0.05 else f"{p_adj:.3f} (ns)"))
        )

        raw_neg_rate = n_cnt / m_cnt if m_cnt > 0 else 0.0
        s_neg = (n_cnt + prior_strength * g_neg) / (m_cnt + prior_strength)
        s_churn = (c_cnt + prior_strength * g_churn) / (n_np + prior_strength)
        w_share = w_vol / total_weighted if total_weighted > 0 else 0.0
        med_pt = sub_np["playtime_hrs"].median() if n_np > 0 else 0.0

        rows.append({
            "痛點屬性": asp,
            "提及次數": m_cnt,
            "負面提及數": n_cnt,
            "負評內提及數": n_np,
            "原始負評率 (%)": round(raw_neg_rate * 100, 1),
            "平滑負評率 (%)": round(s_neg * 100, 1),
            "平滑流失轉化率 (%)": round(s_churn * 100, 1),
            "負評內勝算比 (OR)": f"{or_val}x",
            "OR 95% 信賴區間": f"[{ci_low}, {ci_high}]",
            "Bonferroni 校正 p": sig,
            "負評中位數時數 (hr)": round(med_pt, 1),
            "_or_num": or_val,
            "_ci_low": ci_low,
            "_ci_high": ci_high,
            "_p_adj": p_adj,
            "_raw": (w_share * 0.30) + (s_neg * 0.35) + (s_churn * 0.35)
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    max_s = res["_raw"].max()
    res["痛點衝擊指數 (PPI)"] = np.round((res["_raw"] / max_s) * 100, 1) if max_s > 0 else 0.0
    return res.sort_values("痛點衝擊指數 (PPI)", ascending=False).reset_index(drop=True)

def build_ml_dataset_neg_only(df_reviews, df_absa):
    """僅針對負評樣本訓練，預測負評玩家是否實質退坑，杜絕負評標籤洩漏"""
    neg_df = df_reviews[~df_reviews["voted_up"].astype(bool)].copy()
    feat = pd.DataFrame(index=neg_df.index)
    # 嚴格使用評論當下時數 playtime_at_review_hrs，絕不使用 playtime_forever
    feat["評論時遊玩時數 (對數)"] = np.log1p(neg_df["playtime_at_review_hrs"].clip(lower=0))
    feat["他人按讚共鳴 (對數)"] = np.log1p(neg_df["votes_up"].clip(lower=0))
    feat["評論字數長度"] = neg_df["text"].astype(str).str.len()

    neg_absa = df_absa[df_absa["is_neg"]] if not df_absa.empty else pd.DataFrame(columns=["review_idx", "aspect"])
    for asp in ASPECT_KEYWORDS.keys():
        hit_idxs = set(neg_absa[neg_absa["aspect"] == asp]["review_idx"].tolist())
        feat[f"遇到痛點：{asp}"] = [1.0 if i in hit_idxs else 0.0 for i in neg_df.index]

    y = neg_df["is_churned"].astype(int).values
    return feat.fillna(0.0), y

def run_sensitivity_kendall_w(df_reviews, prior_strength):
    thresholds = [15, 30, 60, 90, 120, 180]
    rank_matrix = []
    trend_records = []
    aspects_order = list(ASPECT_KEYWORDS.keys())

    for t in thresholds:
        tmp_df = df_reviews.copy()
        tmp_df["is_churned"] = (~tmp_df["voted_up"].astype(bool)) & (tmp_df["post_review_mins"] <= t)
        tmp_absa, _ = run_sentence_absa(tmp_df)
        tmp_ppi = calculate_ppi(tmp_df, tmp_absa, prior_strength=prior_strength)
        if tmp_ppi.empty:
            continue
        ppi_map = dict(zip(tmp_ppi["痛點屬性"], tmp_ppi["痛點衝擊指數 (PPI)"]))
        scores = [ppi_map.get(a, 0.0) for a in aspects_order]
        ranks = pd.Series(scores).rank(ascending=False, method="average").values
        rank_matrix.append(ranks)
        for a, sc, rk in zip(aspects_order, scores, ranks):
            trend_records.append({"門檻 ΔT (分鐘)": f"≤ {t}m", "痛點屬性": a, "PPI 分數": sc, "急迫度排名": rk})

    if len(rank_matrix) < 2:
        return pd.DataFrame(trend_records), 1.0
    mat = np.array(rank_matrix)
    m, k = mat.shape
    rank_sums = mat.sum(axis=0)
    mean_r = m * (k + 1) / 2.0
    s_val = np.sum((rank_sums - mean_r) ** 2)
    w_val = (12.0 * s_val) / (m ** 2 * (k ** 3 - k)) if k > 1 else 1.0
    return pd.DataFrame(trend_records), round(min(1.0, max(0.0, w_val)), 4)

def generate_markdown_brief(game_name, total_n, neg_ratio, churn_in_neg, early_churn_cnt, churn_mins, ppi_df):
    top1 = ppi_df.iloc[0]
    cols = ["痛點屬性", "提及次數", "負面提及數", "負評內提及數", "平滑負評率 (%)", "平滑流失轉化率 (%)", "負評內勝算比 (OR)", "OR 95% 信賴區間", "Bonferroni 校正 p", "負評中位數時數 (hr)", "痛點衝擊指數 (PPI)"]
    sub_tbl = ppi_df[cols]
    try:
        md_table = sub_tbl.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in sub_tbl.values]
        md_table = "\n".join([header, sep] + body)

    lines = [
        f"# Steam 遊戲體檢報告：{game_name}",
        "",
        "## 1. 核心指標摘要（100% Steam 官方 API 即時真實數據）",
        f"- **分析評論總數**：{total_n:,} 則",
        f"- **整體負評比例**：{neg_ratio:.1f}%",
        f"- **負評後實質流失比例 (評論後遊玩 ≤ {churn_mins} 分鐘)**：{churn_in_neg:.1f}%",
        f"- **首兩小時負評流失人數 (遊玩 ≤ 2.0 hr)**：{early_churn_cnt} 人",
        "",
        "## 2. 痛點修復急迫度與統計檢定表（負評母體內檢定）",
        md_table,
        "",
        "## 3. 優先修復建議",
        f"- **急迫度第一名**：【{top1['痛點屬性']}】（急迫度 {top1['痛點衝擊指數 (PPI)']} 分｜負評內勝算比 {top1['負評內勝算比 (OR)']}｜Bonferroni 校正 p {top1['Bonferroni 校正 p']}｜負評中位數遊玩時數 {top1['負評中位數時數 (hr)']} 小時）。"
    ]
    return "\n".join(lines)

# ==========================================
# 4. Session State 初始化與共用執行函式
# ==========================================
for key, default in [
    ("data_ready", False), ("df_reviews", None), ("source_type", ""),
    ("selected_name", ""), ("selected_appid", ""),
    ("pk_df", None), ("pk_name", ""), ("pk_appid", ""), ("pk_enabled", True),
    ("fetch_error", ""), ("pk_warning", ""),
    ("fetch_meta", None), ("pk_fetch_meta", None), ("fetch_params", None), ("last_request", None),
    ("refresh_requested", False)
]:
    if key not in st.session_state:
        st.session_state[key] = default

def load_game_pair(main_appid, main_name, pk_appid, pk_name, n_cnt, c_mins, min_days_ago=14, use_pk=True):
    """每次呼叫都重新向 Steam API 抓取最新評論（不讀任何快取或本地檔案）"""
    st.session_state["fetch_error"] = ""
    st.session_state["pk_warning"] = ""
    # 記住這次要求的遊戲組合，供「重新抓取最新資料」按鈕使用
    st.session_state["last_request"] = {
        "main_appid": main_appid, "main_name": main_name,
        "pk_appid": pk_appid, "pk_name": pk_name, "use_pk": use_pk
    }
    p_bar = st.progress(0)
    s_txt = st.empty()
    df_main, src_type, meta_main = fetch_steam_data(main_appid, n_cnt, c_mins, min_days_ago, p_bar, s_txt)
    p_bar.empty()
    s_txt.empty()

    if df_main.empty:
        st.session_state["fetch_error"] = (
            f"無法從 Steam 官方 API 取得 {main_name} ({main_appid}) 的評論資料"
            f"（共送出 {meta_main['api_requests']} 次請求，回應狀態：{meta_main.get('status_counts') or '無'}）。"
            f"{describe_fetch_failure(meta_main)}系統不會改用舊資料或假資料。"
        )
        st.session_state["data_ready"] = False
        return

    st.session_state["df_reviews"] = df_main
    st.session_state["source_type"] = src_type
    st.session_state["selected_name"] = main_name
    st.session_state["selected_appid"] = main_appid
    st.session_state["fetch_meta"] = meta_main
    st.session_state["fetch_params"] = {"n": int(n_cnt), "min_days_ago": int(min_days_ago)}
    st.session_state["pk_enabled"] = bool(use_pk and pk_appid)
    st.session_state["pk_fetch_meta"] = None

    if use_pk and pk_appid:
        time.sleep(1.0)  # 兩款遊戲之間稍作間隔，降低觸發 Steam 限流的機會
        df_comp, _, meta_pk = fetch_steam_data(pk_appid, n_cnt, c_mins, min_days_ago)
        if not df_comp.empty:
            st.session_state["pk_df"] = df_comp
            st.session_state["pk_name"] = pk_name
            st.session_state["pk_appid"] = pk_appid
            st.session_state["pk_fetch_meta"] = meta_pk
        else:
            st.session_state["pk_df"] = None
            st.session_state["pk_enabled"] = False
            st.session_state["pk_warning"] = (
                f"對照組 {pk_name} ({pk_appid}) 這次沒有從 Steam API 抓到評論，已暫時改為單款遊戲模式。"
                f"{describe_fetch_failure(meta_pk)}"
            )
    else:
        st.session_state["pk_df"] = None
        st.session_state["pk_name"] = ""
        st.session_state["pk_appid"] = ""
    st.session_state["data_ready"] = True

# ==========================================
# 5. 側邊欄：隨時切換遊戲 ＋ 進階參數調整
# ==========================================
with st.sidebar:
    st.header("操作面板")
    if st.session_state["data_ready"]:
        if st.button("回到首頁重新挑選遊戲", use_container_width=True):
            st.session_state["data_ready"] = False
            st.rerun()
        st.divider()

    st.subheader("快速切換／比較遊戲")
    sb_kw1 = st.text_input("主要遊戲", value="黑神話", key="sb_kw1")
    sb_games1 = smart_steam_search(sb_kw1)
    sb_appid1, sb_name1 = None, ""
    if sb_games1:
        sb_opts1 = {g["display"]: g for g in sb_games1}
        sb_ch1 = st.selectbox("選擇主遊戲", list(sb_opts1.keys()), key="sb_sel1")
        sb_appid1, sb_name1 = sb_opts1[sb_ch1]["appid"], sb_opts1[sb_ch1]["name"]
    elif sb_kw1.isdigit():
        sb_appid1, sb_name1 = sb_kw1, f"AppID {sb_kw1}"

    sb_pk_on = st.toggle("開啟雙遊戲 PK 比較", value=True, key="sb_pk_on")
    sb_appid2, sb_name2 = None, ""
    if sb_pk_on:
        sb_kw2 = st.text_input("對照組遊戲", value="艾爾登法環", key="sb_kw2")
        sb_games2 = smart_steam_search(sb_kw2)
        if sb_games2:
            sb_opts2 = {g["display"]: g for g in sb_games2}
            sb_ch2 = st.selectbox("選擇對照遊戲", list(sb_opts2.keys()), key="sb_sel2")
            sb_appid2, sb_name2 = sb_opts2[sb_ch2]["appid"], sb_opts2[sb_ch2]["name"]
        elif sb_kw2.isdigit():
            sb_appid2, sb_name2 = sb_kw2, f"AppID {sb_kw2}"

    sb_run = st.button("套用並開始體檢", type="primary", use_container_width=True, key="sb_run")

    st.divider()
    with st.expander("進階參數調整", expanded=False):
        target_count = st.slider("分析評論數量 (N)", 100, 1200, 400, 100)
        churn_mins = st.slider("判定「真的退坑」門檻 ΔT (分鐘)", 0, 180, 60, 15,
                               help="留負評後，如果後續新增遊玩時間不超過這個分鐘數，就判定為實質退坑")
        min_days_ago = st.slider("排除近 N 天內剛寫的評論 (防時間截斷)", 0, 60, 14, 7,
                                 help="排除剛發表還沒時間累積後續時數的新評論，避免 ΔT 誤判為流失")
        prior_c = st.slider("貝葉斯小樣本平滑強度 (C)", 0, 20, 10, 2,
                            help="防止冷門屬性因為樣本太少而衝到 100% 負評")

if sb_run and sb_appid1:
    load_game_pair(sb_appid1, sb_name1, sb_appid2, sb_name2, target_count, churn_mins, min_days_ago=min_days_ago, use_pk=sb_pk_on)

if st.session_state["fetch_error"]:
    st.error(st.session_state["fetch_error"])
if st.session_state["pk_warning"]:
    st.warning(st.session_state["pk_warning"])

# ==========================================
# 6. 首頁畫面：自由選擇遊戲 ＋ 同類型競品自動推薦
# ==========================================
if not st.session_state["data_ready"]:
    st.markdown("""
    <div class="picker-header">
        <div style="font-size:19px;font-weight:800;color:#ffffff;margin-bottom:4px;">第一步：選擇你想體檢與比較的 Steam 遊戲</div>
    </div>
    """, unsafe_allow_html=True)

    col_g1, col_vs, col_g2 = st.columns([1.2, 0.25, 1.2])

    with col_g1:
        st.markdown('<h4><span class="dot-blue"></span>遊戲 A（主要遊戲）</h4>', unsafe_allow_html=True)
        home_kw1 = st.text_input("輸入遊戲名稱或 AppID", value="黑神話", key="home_kw1")
        home_games1 = smart_steam_search(home_kw1)
        h_appid1, h_name1 = None, ""
        if home_games1:
            h_opts1 = {g["display"]: g for g in home_games1}
            h_ch1 = st.selectbox("選擇主要遊戲", list(h_opts1.keys()), key="home_sel1")
            h_appid1, h_name1 = h_opts1[h_ch1]["appid"], h_opts1[h_ch1]["name"]
        elif home_kw1.isdigit():
            h_appid1, h_name1 = home_kw1, f"AppID {home_kw1}"

        if h_appid1:
            g1_details = get_game_details(h_appid1)
            if g1_details["genres"]:
                pills_html = "".join([f'<span class="genre-pill">{g}</span>' for g in g1_details["genres"][:4]])
                st.markdown(pills_html, unsafe_allow_html=True)
            if g1_details["header_image"]:
                st.image(g1_details["header_image"], use_container_width=True)

    with col_vs:
        st.markdown("<div style='text-align:center;font-size:32px;font-weight:900;color:#66c0f4;margin-top:95px;'>VS</div>", unsafe_allow_html=True)

    with col_g2:
        st.markdown('<h4><span class="dot-red"></span>遊戲 B（同類型比較對象）</h4>', unsafe_allow_html=True)
        home_pk_on = st.checkbox("同時比較第二款遊戲（開啟雷達圖 PK）", value=True, key="home_pk_on")
        h_appid2, h_name2 = None, ""
        if home_pk_on:
            home_kw2 = st.text_input("輸入要比較的遊戲名稱或 AppID", value="艾爾登法環", key="home_kw2")
            home_games2 = smart_steam_search(home_kw2)
            if home_games2:
                h_opts2 = {g["display"]: g for g in home_games2}
                h_ch2 = st.selectbox("選擇比較遊戲", list(h_opts2.keys()), key="home_sel2")
                h_appid2, h_name2 = h_opts2[h_ch2]["appid"], h_opts2[h_ch2]["name"]
            elif home_kw2.isdigit():
                h_appid2, h_name2 = home_kw2, f"AppID {home_kw2}"

            if h_appid2:
                g2_details = get_game_details(h_appid2)
                if g2_details["genres"]:
                    pills_html2 = "".join([f'<span class="genre-pill">{g}</span>' for g in g2_details["genres"][:4]])
                    st.markdown(pills_html2, unsafe_allow_html=True)
                if g2_details["header_image"]:
                    st.image(g2_details["header_image"], use_container_width=True)
        else:
            st.info("目前已切換為「單款遊戲深度體檢」模式，若想進行雙遊戲比較，勾選上方選項即可。")

    st.write("")
    btn_label = f"即時抓取真實資料並比較：{h_name1} vs. {h_name2}" if (home_pk_on and h_appid2) else f"即時抓取真實資料並體檢：{h_name1}"
    if st.button(btn_label, type="primary", use_container_width=True, key="home_start_btn"):
        if h_appid1:
            load_game_pair(h_appid1, h_name1, h_appid2, h_name2, target_count, churn_mins, min_days_ago=min_days_ago, use_pk=home_pk_on)
            st.rerun()  # 成功或失敗都重新整理，讓錯誤訊息立即顯示
        else:
            st.warning("請先在左側輸入有效的 Steam 遊戲名稱或 AppID。")

    st.divider()
    recs, detected_genres = recommend_same_genre_games(h_appid1, h_name1, top_k=3)
    st.markdown(f"#### 為《{h_name1 or '目標遊戲'}》推薦的「同類型競品」一鍵比較")

    rec_cols = st.columns(3)
    for idx, peer in enumerate(recs):
        with rec_cols[idx]:
            short_a = CATALOG_BY_ID[str(h_appid1)]["short"] if str(h_appid1) in CATALOG_BY_ID else (h_name1[:16] if h_name1 else "遊戲 A")
            btn_text = f"{short_a} vs {peer['short']}\n（同屬：{peer['category']}）"
            if st.button(btn_text, use_container_width=True, key=f"rec_same_genre_{idx}_{peer['appid']}"):
                target_a_id = h_appid1 or "2358720"
                target_a_name = h_name1 or "Black Myth: Wukong (黑神話：悟空)"
                load_game_pair(target_a_id, target_a_name, peer["appid"], peer["name"], target_count, churn_mins, min_days_ago=min_days_ago, use_pk=True)
                st.rerun()  # 成功或失敗都重新整理，讓錯誤訊息立即顯示

    st.write("")
    with st.expander("查看其他熱門「同類型」示範組（生存／射擊／運動）", expanded=False):
        g_col1, g_col2, g_col3 = st.columns(3)
        if g_col1.button("幻獸帕魯 vs 方舟：生存飛升\n（同屬：開放世界生存建造）", use_container_width=True, key="preset_surv"):
            load_game_pair("1623730", "Palworld (幻獸帕魯)", "2399830", "ARK: Survival Ascended (方舟：生存飛升)", target_count, churn_mins, min_days_ago=min_days_ago, use_pk=True)
            st.rerun()  # 成功或失敗都重新整理，讓錯誤訊息立即顯示
        if g_col2.button("PUBG vs Apex Legends\n（同屬：免費制多人大逃殺射擊）", use_container_width=True, key="preset_fps"):
            load_game_pair("578080", "PUBG: BATTLEGROUNDS (絕地求生)", "1172470", "Apex Legends", target_count, churn_mins, min_days_ago=min_days_ago, use_pk=True)
            st.rerun()  # 成功或失敗都重新整理，讓錯誤訊息立即顯示
        if g_col3.button("NBA 2K25 vs EA SPORTS FC 25\n（同屬：年度運動競技模擬）", use_container_width=True, key="preset_sport"):
            load_game_pair("2878980", "NBA 2K25", "2669320", "EA SPORTS FC 25", target_count, churn_mins, min_days_ago=min_days_ago, use_pk=True)
            st.rerun()  # 成功或失敗都重新整理，讓錯誤訊息立即顯示

# ==========================================
# 7. 分析結果儀表板（4 大核心分頁）
# ==========================================
else:
    # 「重新抓取最新資料」：在任何計算之前，先依目前參數重新向 Steam API 抓取
    if st.session_state.get("refresh_requested"):
        st.session_state["refresh_requested"] = False
        req = st.session_state.get("last_request")
        if req:
            load_game_pair(req["main_appid"], req["main_name"], req["pk_appid"], req["pk_name"],
                           target_count, churn_mins, min_days_ago=min_days_ago, use_pk=req["use_pk"])
            st.rerun()

    df_reviews = st.session_state["df_reviews"].copy()
    df_reviews["is_churned"] = (~df_reviews["voted_up"].astype(bool)) & (df_reviews["post_review_mins"] <= churn_mins)

    selected_name = st.session_state["selected_name"]
    selected_appid = st.session_state["selected_appid"]
    game_meta = get_game_details(selected_appid)
    is_free_game = game_meta.get("is_free", False) or (str(selected_appid) in ["578080", "1172470", "730"])

    df_absa, kw_hits = run_sentence_absa(df_reviews)
    ppi_df = calculate_ppi(df_reviews, df_absa, prior_strength=float(prior_c))

    total_n = len(df_reviews)
    neg_df = df_reviews[~df_reviews["voted_up"].astype(bool)]
    neg_ratio = (len(neg_df) / total_n) * 100 if total_n > 0 else 0.0
    churn_in_neg = (neg_df["is_churned"].sum() / len(neg_df) * 100) if len(neg_df) > 0 else 0.0
    early_churn_cnt = len(neg_df[(neg_df["is_churned"]) & (neg_df["playtime_at_review_hrs"] <= 2.0)])
    refunded_api_cnt = int(df_reviews["refunded"].sum()) if "refunded" in df_reviews.columns else 0

    # 【關鍵修正】僅在負評樣本內訓練機器學習模型，消除負評標籤洩漏
    X_df, y_arr = build_ml_dataset_neg_only(df_reviews, df_absa)
    unique_classes, counts = np.unique(y_arr, return_counts=True)
    ml_ready = (len(unique_classes) == 2 and counts.min() >= 5 and len(X_df) >= 25)
    lr_pipe, rf_clf, dummy_clf, X_te, y_te = None, None, None, None, None
    cv_summary = {}

    if ml_ready:
        X_tr, X_te, y_tr, y_te = train_test_split(X_df, y_arr, test_size=0.25, random_state=42, stratify=y_arr)
        dummy_clf = DummyClassifier(strategy="most_frequent")
        lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))])
        rf_clf = RandomForestClassifier(n_estimators=120, max_depth=5, class_weight="balanced", random_state=42)

        dummy_clf.fit(X_tr, y_tr)
        lr_pipe.fit(X_tr, y_tr)
        rf_clf.fit(X_tr, y_tr)

        n_splits = min(5, int(counts.min()))
        if n_splits >= 3:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            rf_cv = cross_validate(rf_clf, X_df, y_arr, cv=skf, scoring=["roc_auc", "accuracy", "f1"])
            lr_cv = cross_validate(lr_pipe, X_df, y_arr, cv=skf, scoring=["roc_auc", "accuracy", "f1"])
            cv_summary = {
                "folds": n_splits,
                "rf_auc_mean": rf_cv["test_roc_auc"].mean(),
                "rf_auc_std": rf_cv["test_roc_auc"].std(),
                "rf_acc_mean": rf_cv["test_accuracy"].mean(),
                "rf_f1_mean": rf_cv["test_f1"].mean(),
                "lr_auc_mean": lr_cv["test_roc_auc"].mean(),
                "lr_auc_std": lr_cv["test_roc_auc"].std(),
            }

    col_img, col_info = st.columns([1.1, 2.9])
    with col_img:
        header_url = game_meta.get("header_image")
        if header_url:
            st.image(header_url, use_container_width=True)
        else:
            st.info(selected_name)

    with col_info:
        top_r1, top_r2 = st.columns([2.6, 1.0])
        with top_r1:
            st.subheader(f"目前主要遊戲：{selected_name}")
            f_meta = st.session_state.get("fetch_meta") or {}
            f_params = st.session_state.get("fetch_params") or {}
            if f_params and (f_params.get("n") != int(target_count) or f_params.get("min_days_ago") != int(min_days_ago)):
                st.warning("你已調整「評論數量」或「排除天數」，按右側「重新抓取最新資料」才會用新參數向 Steam 重新抓取。")
        with top_r2:
            st.button("重新抓取最新資料", type="primary", use_container_width=True,
                      on_click=lambda: st.session_state.update(refresh_requested=True))
            if st.button("重選／更換比較遊戲", use_container_width=True):
                st.session_state["data_ready"] = False
                st.rerun()

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button("下載真實評論資料 (.csv)", data=df_reviews.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"steam_real_data_{selected_appid}.csv", mime="text/csv", use_container_width=True)
        with dl2:
            if not ppi_df.empty:
                md_brief = generate_markdown_brief(selected_name, total_n, neg_ratio, churn_in_neg, early_churn_cnt, churn_mins, ppi_df)
                st.download_button("匯出體檢報告 (.md)", data=md_brief.encode("utf-8"),
                                   file_name=f"steam_report_{selected_appid}.md", mime="text/markdown", use_container_width=True)

    # 精簡版體檢結論
    if not ppi_df.empty:
        top1 = ppi_df.iloc[0]
        top1_name = top1["痛點屬性"]
        top1_plain = ASPECT_PLAIN_DESC.get(top1_name, "核心遊戲體驗問題")
        top1_or = float(top1["_or_num"])
        top1_p = float(top1["_p_adj"])
        if top1_or > 1.0 and top1_p < 0.05:
            # 勝算比 > 1 且校正後顯著，才稱為「退坑主因」
            v_title = f"體檢結論：頭號退坑主因【{top1_name}】"
            v_body = (f"玩家最常反映「<strong>{top1_plain}</strong>」，負評玩家遇到此問題後的退坑勝算為其他負評玩家的 "
                      f"<strong>{top1['負評內勝算比 (OR)']}</strong>（校正後 p = {top1_p:.3f}，急迫度 {top1['痛點衝擊指數 (PPI)']} / 100 分），"
                      f"建議列為最優先修復項目。")
        else:
            v_title = f"體檢結論：急迫度第一名【{top1_name}】"
            v_body = (f"玩家最常反映「<strong>{top1_plain}</strong>」（急迫度 {top1['痛點衝擊指數 (PPI)']} / 100 分），"
                      f"但在負評玩家中與退坑尚未達統計顯著關聯（勝算比 <strong>{top1['負評內勝算比 (OR)']}</strong>，校正後 p = {top1_p:.3f}）。"
                      f"此項分數高主要來自抱怨聲量與負評率，建議持續追蹤，並搭配分頁四判斷是否需要投入緊急人力。")
        st.markdown(f"""
        <div class="verdict-box">
            <div class="verdict-title">{v_title}</div>
            <div class="verdict-body">{v_body}</div>
        </div>
        """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">有效分析評論</div><div class="kpi-value" style="color:#66c0f4;">{total_n:,} 則</div><div class="kpi-desc">100% Steam API 真實樣本</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">整體不推薦比例</div><div class="kpi-value" style="color:#ffa15a;">{neg_ratio:.1f}%</div><div class="kpi-desc">共抓出 {len(neg_df):,} 則負面評論</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">負評後實質流失率</div><div class="kpi-value" style="color:#ff4b4b;">{churn_in_neg:.1f}%</div><div class="kpi-desc">負評後新增遊玩 ≤ {churn_mins} 分鐘</div></div>', unsafe_allow_html=True)
    with k4:
        k4_title = "首兩小時新手流失" if is_free_game else "2 小時內退款高風險"
        k4_desc = f"佔樣本 {early_churn_cnt/total_n*100:.1f}%（浪費獲客成本）" if is_free_game else f"API 標記已退款：{refunded_api_cnt} 人"
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">{k4_title}</div><div class="kpi-value" style="color:#4ecdc4;">{early_churn_cnt} 人</div><div class="kpi-desc">{k4_desc}</div></div>', unsafe_allow_html=True)

    st.write("")

    if df_absa.empty or ppi_df.empty:
        st.warning("目前樣本中未偵測到足夠的遊戲痛點關鍵字。")
    else:
        tab_labels = [
            "1. 一眼看懂：最該先修什麼",
            "2. 玩家什麼時候棄坑",
            "3. 同類型遊戲 PK",
            "4. 資料科學與統計驗證"
        ]
        tabs = st.tabs(tab_labels)

        # --- TAB 1: 一眼看懂 ---
        with tabs[0]:
            st.markdown("""
            <div class="explain-strip">
                <strong>閱讀指引：</strong> 左圖顯示哪個問題最容易逼走玩家（滿分 100 分）；右圖直接抓出退坑玩家最常抱怨的具體詞彙，下方附有給遊戲公司的修復順序建議與玩家真實留言。
            </div>
            """, unsafe_allow_html=True)

            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                fig_ppi = px.bar(
                    ppi_df.sort_values("痛點衝擊指數 (PPI)", ascending=True),
                    x="痛點衝擊指數 (PPI)", y="痛點屬性", orientation="h",
                    text="痛點衝擊指數 (PPI)", color="痛點衝擊指數 (PPI)",
                    color_continuous_scale=["#4ecdc4", "#ffa15a", "#ff4b4b"],
                    template="plotly_dark", title="修復急迫度排行榜（分數越高＝越害玩家退坑）"
                )
                fig_ppi.update_traces(textposition="outside")
                fig_ppi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                      coloraxis_showscale=False, xaxis_range=[0, 118],
                                      xaxis_title="痛點衝擊指數 (滿分 100)", yaxis_title="", height=360)
                st.plotly_chart(fig_ppi, use_container_width=True)

            with c_right:
                if kw_hits:
                    kw_df = pd.DataFrame(list(kw_hits.items()), columns=["玩家常罵關鍵字", "退坑評論命中次數"]).sort_values("退坑評論命中次數", ascending=True).tail(8)
                    fig_kw = px.bar(kw_df, x="退坑評論命中次數", y="玩家常罵關鍵字", orientation="h", text="退坑評論命中次數",
                                    template="plotly_dark", title="退坑玩家最常提到的 8 個關鍵字")
                    fig_kw.update_traces(marker_color="#66c0f4", textposition="outside")
                    fig_kw.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                         yaxis_title="", height=360)
                    st.plotly_chart(fig_kw, use_container_width=True)

            st.markdown("### 給遊戲公司的 3 階段修復建議")
            top1 = ppi_df.iloc[0]
            top2 = ppi_df.iloc[1] if len(ppi_df) > 1 else top1
            low_last = ppi_df.iloc[-1]

            # 卡片文字依實際數據判斷，不再固定寫死
            def _player_stage(med):
                if med <= 2.0:
                    return "新手玩家"
                if med <= 20.0:
                    return "前期玩家"
                return "老玩家"

            def _p0_text(row):
                med = float(row["負評中位數時數 (hr)"])
                if int(row["負評內提及數"]) == 0:
                    return "負評玩家中沒有人直接提到這個問題，分數主要來自好評中的抱怨，建議先持續觀察。"
                if med <= 2.0:
                    return (f"遇到這個問題的負評玩家，中位數只玩了 <strong>{med} 小時</strong>就寫負評，"
                            f"正落在 Steam 2 小時退款黃金期，建議研發團隊立刻優先搶修。")
                if med <= 20.0:
                    return (f"遇到這個問題的負評玩家，中位數玩了 <strong>{med} 小時</strong>就寫負評，"
                            f"屬於前期體驗流失，建議排入最近一次熱修。")
                return (f"抱怨這個問題的負評玩家中位數已玩 <strong>{med} 小時</strong>，多為老玩家；急迫度高主要來自抱怨聲量與負評率，"
                        f"建議搭配分頁四的勝算比確認是否真的導致退坑，再決定是否投入緊急人力。")

            def _p1_text(row):
                med = float(row["負評中位數時數 (hr)"])
                if int(row["負評內提及數"]) == 0:
                    return "負評玩家中沒有人直接提到這個問題，建議先持續觀察。"
                return (f"提到這個問題的負評玩家中，平滑後有 <strong>{row['平滑流失轉化率 (%)']}%</strong> 選擇退坑，"
                        f"主要影響中位數玩了約 <strong>{med} 小時</strong>的{_player_stage(med)}，建議在下個大改版前提出對策。")

            def _p2_text(row):
                med = float(row["負評中位數時數 (hr)"])
                if int(row["負評內提及數"]) == 0:
                    return "負評玩家中沒有人直接提到這個問題，排進平常例行更新觀察即可。"
                if med > 20.0:
                    return (f"抱怨這塊的負評玩家中位數已玩 <strong>{med} 小時</strong>，屬於邊罵邊玩的核心玩家，"
                            f"排進平常例行更新調整即可，不用跟緊急 Bug 搶人力。")
                return (f"抱怨這塊的負評玩家中位數玩了 <strong>{med} 小時</strong>，急迫度在五項中最低，"
                        f"排進平常例行更新調整即可。")

            st.markdown(f"""
            <div class="action-grid">
              <div class="action-card" style="border-top: 4px solid #ff4b4b;">
                <h4 style="color:#ff6b6b;">P0 第一優先：馬上緊急修復</h4>
                <p><strong>鎖定問題：{top1['痛點屬性']}</strong>（急迫度 {top1['痛點衝擊指數 (PPI)']} 分）</p>
                <p>{_p0_text(top1)}</p>
              </div>
              <div class="action-card" style="border-top: 4px solid #ffa15a;">
                <h4 style="color:#ffa15a;">P1 第二優先：近期版本改善</h4>
                <p><strong>鎖定問題：{top2['痛點屬性']}</strong>（急迫度 {top2['痛點衝擊指數 (PPI)']} 分）</p>
                <p>{_p1_text(top2)}</p>
              </div>
              <div class="action-card" style="border-top: 4px solid #4ecdc4;">
                <h4 style="color:#4ecdc4;">P2 第三優先：常態慢慢微調</h4>
                <p><strong>鎖定問題：{low_last['痛點屬性']}</strong>（急迫度 {low_last['痛點衝擊指數 (PPI)']} 分）</p>
                <p>{_p2_text(low_last)}</p>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.divider()
            st.markdown("### 退坑玩家真實原話（紅底為系統自動抓出的痛點詞）")
            sel_asp = st.selectbox("切換想看的問題分類：", ppi_df["痛點屬性"].tolist())
            sub_rev = (
                df_absa[(df_absa["aspect"] == sel_asp) & (df_absa["is_churned_pain"])]
                .sort_values("votes_up", ascending=False).drop_duplicates(subset=["text"]).head(4)
            )
            if sub_rev.empty:
                sub_rev = (
                    df_absa[(df_absa["aspect"] == sel_asp) & (df_absa["is_neg"])]
                    .sort_values("votes_up", ascending=False).drop_duplicates(subset=["text"]).head(4)
                )
            for _, r_row in sub_rev.iterrows():
                hl_text = highlight_keywords(r_row["text"][:320], sel_asp)
                st.markdown(f"""
                <div class="review-card">
                    <div class="review-meta">{r_row['aspect']} ｜ 當時玩了：{r_row['playtime_hrs']} 小時 ｜ 階段：{r_row['lifecycle']} ｜ {r_row['votes_up']} 位玩家按讚認同</div>
                    <div>{hl_text}</div>
                </div>""", unsafe_allow_html=True)

        # --- TAB 2: 玩家什麼時候棄坑？ ---
        with tabs[1]:
            st.markdown("""
            <div class="explain-strip">
                <strong>為什麼要看遊玩時數？</strong> 遊玩未滿 2 小時是玩家決定是否退費或首日棄坑的黃金關鍵期。<br>
                透過這兩張圖，遊戲公司可以一眼看出：哪些問題會害玩家<strong>剛進場就流失（紅色）</strong>，哪些問題則是<strong>讓老玩家慢慢心寒（綠色）</strong>。
            </div>
            """, unsafe_allow_html=True)

            churned_absa = df_absa[df_absa["is_churned_pain"]].copy()
            e1, e2 = st.columns(2)
            with e1:
                if not churned_absa.empty:
                    lc_group = churned_absa.groupby(["aspect", "lifecycle"]).size().reset_index(name="退坑玩家人數")
                    lc_group = lc_group.rename(columns={"aspect": "問題分類", "lifecycle": "退坑階段"})
                    fig_lc = px.bar(
                        lc_group, x="問題分類", y="退坑玩家人數", color="退坑階段", barmode="stack",
                        color_discrete_map={
                            "1. 黃金首兩小時棄坑 (≤2小時)": "#ff4b4b",
                            "2. 玩沒幾天棄坑 (2~20小時)": "#ffa15a",
                            "3. 老玩家心寒 (>20小時)": "#4ecdc4"
                        },
                        template="plotly_dark", title="每個問題分別害「哪個時期的玩家」退坑"
                    )
                    fig_lc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=370)
                    st.plotly_chart(fig_lc, use_container_width=True)

            with e2:
                neg_absa_eda = df_absa[df_absa["is_neg"]].copy()
                if not neg_absa_eda.empty:
                    neg_absa_eda = neg_absa_eda.rename(columns={"aspect": "問題分類", "playtime_hrs": "寫負評時玩了幾小時"})
                    fig_box = px.box(
                        neg_absa_eda, x="寫負評時玩了幾小時", y="問題分類", color="問題分類",
                        log_x=True, template="plotly_dark",
                        title="負評玩家都玩了多久才受不了（紅虛線＝2 小時黃金體驗門檻）"
                    )
                    fig_box.add_vline(x=2.0, line_dash="dash", line_color="#ff4b4b",
                                      annotation_text="2小時黃金體驗紅線", annotation_position="top right")
                    fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                          yaxis_title="", height=370)
                    st.plotly_chart(fig_box, use_container_width=True)

            daily_df = df_reviews.groupby("date").agg(
                每日負評總數=("voted_up", lambda s: (~s).sum()),
                每日真的退坑人數=("is_churned", "sum")
            ).reset_index().sort_values("date")

            if len(daily_df) > 1:
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=daily_df["date"].astype(str), y=daily_df["每日負評總數"], mode="lines+markers", name="當天負評總數", line=dict(color="#ffa15a", width=3)))
                fig_ts.add_trace(go.Scatter(x=daily_df["date"].astype(str), y=daily_df["每日真的退坑人數"], mode="lines+markers", name="罵完真的退坑人數", line=dict(color="#ff4b4b", width=3)))
                fig_ts.update_layout(
                    template="plotly_dark", title="每天的負評數 vs. 真的退坑人數變化趨勢（可觀察哪天改版出包）",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", hovermode="x unified", height=330
                )
                st.plotly_chart(fig_ts, use_container_width=True)

        # --- TAB 3: 同類型遊戲大 PK ---
        with tabs[2]:
            st.markdown("""
            <div class="explain-strip">
                <strong>同類型競品對比：</strong> 將兩款同類型遊戲的五大弱點疊在同一張雷達圖上；越靠外圈的地方代表那方面的相對痛點指數越高，能直接看出競爭對手的強項與弱項。
            </div>
            """, unsafe_allow_html=True)

            if st.session_state["pk_enabled"] and st.session_state["pk_df"] is not None:
                df_pk = st.session_state["pk_df"].copy()
                df_pk["is_churned"] = (~df_pk["voted_up"].astype(bool)) & (df_pk["post_review_mins"] <= churn_mins)
                pk_name = st.session_state["pk_name"]
                pk_appid = st.session_state["pk_appid"]

                absa_pk, _ = run_sentence_absa(df_pk)
                ppi_pk = calculate_ppi(df_pk, absa_pk, prior_strength=float(prior_c))

                p_img1, p_img2 = st.columns(2)
                with p_img1:
                    h1 = get_game_header_url(selected_appid)
                    if h1:
                        st.image(h1, caption=f"[藍線] 主要遊戲：{selected_name}", use_container_width=True)
                    else:
                        st.info(f"[藍線] {selected_name}")
                with p_img2:
                    h2 = get_game_header_url(pk_appid)
                    if h2:
                        st.image(h2, caption=f"[紅線] 對照組競品：{pk_name}", use_container_width=True)
                    else:
                        st.info(f"[紅線] {pk_name}")

                all_asps = list(ASPECT_KEYWORDS.keys())
                s1_map = dict(zip(ppi_df["痛點屬性"], ppi_df["痛點衝擊指數 (PPI)"]))
                s2_map = dict(zip(ppi_pk["痛點屬性"], ppi_pk["痛點衝擊指數 (PPI)"]))
                v1 = [s1_map.get(a, 0) for a in all_asps]
                v2 = [s2_map.get(a, 0) for a in all_asps]

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(r=v1 + [v1[0]], theta=all_asps + [all_asps[0]], fill="toself", name=selected_name, line_color="#66c0f4"))
                fig_radar.add_trace(go.Scatterpolar(r=v2 + [v2[0]], theta=all_asps + [all_asps[0]], fill="toself", name=pk_name, line_color="#ff4b4b"))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    template="plotly_dark", title="同類型競品五大痛點雷達圖對決（越靠外圈越嚴重）",
                    paper_bgcolor="rgba(0,0,0,0)", height=500
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("目前為單款遊戲體檢模式。請點擊上方「重選／更換比較遊戲」或在左側開啟「開啟雙遊戲 PK 比較」選擇同類型對手即可對決。")

        # --- TAB 4: 資料科學與統計驗證 ---
        with tabs[3]:
            st.markdown(f"""
            <div class="explain-strip">
                <strong>嚴謹統計與建模驗證：</strong> 本頁僅針對<strong>負評玩家母體（N = {len(neg_df)}）</strong>進行勝算比（OR）與監督式學習預測，排除好評混入造成的偏誤，並與多數類基準線（Baseline）及分層 K 折交叉驗證進行對照。
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 1. 負評母體統計推論：哪個痛點最容易讓負評玩家徹底退坑？")
            s1, s2 = st.columns(2)
            with s1:
                f_df = ppi_df.sort_values("_or_num", ascending=True).copy()
                fig_forest = go.Figure()
                fig_forest.add_trace(go.Scatter(
                    x=f_df["_or_num"], y=f_df["痛點屬性"], mode="markers",
                    marker=dict(size=12, color=["#ff4b4b" if v > 1.0 else "#4ecdc4" for v in f_df["_or_num"]]),
                    error_x=dict(
                        type="data", symmetric=False,
                        array=(f_df["_ci_high"] - f_df["_or_num"]).clip(lower=0),
                        arrayminus=(f_df["_or_num"] - f_df["_ci_low"]).clip(lower=0),
                        color="#c7d5e0", thickness=2
                    ),
                    hovertemplate="<b>%{y}</b><br>負評內 OR: %{x:.2f}x<extra></extra>"
                ))
                fig_forest.add_vline(x=1.0, line_dash="dash", line_color="#ffa15a",
                                     annotation_text="基準線 OR = 1.0", annotation_position="bottom right")
                fig_forest.update_layout(
                    xaxis_type="log", template="plotly_dark",
                    title="負評母體流失勝算比 (OR) 95% CI 森林圖",
                    xaxis_title="Odds Ratio (>1 代表在負評中顯著增加流失風險)", yaxis_title="",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340
                )
                st.plotly_chart(fig_forest, use_container_width=True)
                st.markdown("""
                <div class="chart-note">
                    <strong>怎麼看這張圖：</strong> 對照組嚴格限定為「其他負評玩家」。<strong>紅點越靠右邊且誤差線未跨過 1.0</strong>，代表遇到該痛點的玩家比一般抱怨玩家更容易徹底退坑；綠點小於 1.0 則多為高黏著老玩家的深度抱怨。
                </div>
                """, unsafe_allow_html=True)

            with s2:
                melt_b = ppi_df.melt(id_vars="痛點屬性", value_vars=["原始負評率 (%)", "平滑負評率 (%)"], var_name="估計方法", value_name="負評率 (%)")
                fig_bayes = px.bar(melt_b, x="痛點屬性", y="負評率 (%)", color="估計方法", barmode="group",
                                   color_discrete_map={"原始負評率 (%)": "#6c7a89", "平滑負評率 (%)": "#66c0f4"},
                                   template="plotly_dark", title=f"貝葉斯平滑校正前後對照 (先驗強度 C = {prior_c})")
                fig_bayes.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                        xaxis_title="", margin=dict(b=60), height=340)
                st.plotly_chart(fig_bayes, use_container_width=True)
                st.markdown("""
                <div class="chart-note">
                    <strong>怎麼看這張圖：</strong> 若某個分類只有極少數人提到，直接算負評率會衝到 100% 造成失真。<strong>藍色柱子</strong>是經過貝葉斯平滑修正後的數值，可避免小樣本誤判，讓各項目公平比較。
                </div>
                """, unsafe_allow_html=True)

            show_cols = ["痛點屬性", "提及次數", "負面提及數", "負評內提及數", "平滑負評率 (%)", "平滑流失轉化率 (%)", "負評內勝算比 (OR)", "OR 95% 信賴區間", "Bonferroni 校正 p", "負評中位數時數 (hr)", "痛點衝擊指數 (PPI)"]
            st.dataframe(ppi_df[show_cols], use_container_width=True, hide_index=True)
            st.markdown("""
            <div class="chart-note">
                <strong>怎麼看這張表：</strong>每一列是一種痛點。「負評內提及數」是負評中抱怨這個問題的人數；<strong>勝算比大於 1</strong> 代表抱怨它的負評玩家比其他負評玩家更容易退坑，但要<strong>信賴區間沒跨過 1、校正後 p 帶有 *</strong> 才算統計顯著（ns＝不顯著）；最右欄 PPI 是綜合聲量、負評率與流失率的修復急迫度分數。
            </div>
            """, unsafe_allow_html=True)

            st.divider()
            st.markdown("#### 2. 負評母體機器學習驗證（含多數類 Baseline 與交叉驗證）")
            if ml_ready:
                dummy_pred = dummy_clf.predict(X_te)
                lr_prob = lr_pipe.predict_proba(X_te)[:, 1]
                rf_prob = rf_clf.predict_proba(X_te)[:, 1]
                rf_pred = rf_clf.predict(X_te)

                base_acc = accuracy_score(y_te, dummy_pred)
                lr_auc = roc_auc_score(y_te, lr_prob)
                rf_auc = roc_auc_score(y_te, rf_prob)
                rf_acc = accuracy_score(y_te, rf_pred)
                rf_f1 = f1_score(y_te, rf_pred, zero_division=0)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("多數類基準線 (Baseline)", f"{base_acc*100:.1f}%")
                m2.metric("Random Forest AUC", f"{rf_auc:.3f}")
                m3.metric("Logistic Reg AUC", f"{lr_auc:.3f}")
                m4.metric("RF 測試集準確率", f"{rf_acc*100:.1f}%", delta=f"{(rf_acc-base_acc)*100:+.1f}% vs 基準")
                m5.metric("RF 流失預測 F1", f"{rf_f1:.3f}")

                if cv_summary:
                    st.caption(
                        f"📊 **{cv_summary['folds']}-Fold 分層交叉驗證（負評樣本 N = {len(X_df)}）**："
                        f"Random Forest 平均 AUC = **{cv_summary['rf_auc_mean']:.3f} ± {cv_summary['rf_auc_std']:.3f}**、"
                        f"平均準確率 = **{cv_summary['rf_acc_mean']*100:.1f}%**、平均 F1 = **{cv_summary['rf_f1_mean']:.3f}**；"
                        f"Logistic Regression 平均 AUC = **{cv_summary['lr_auc_mean']:.3f} ± {cv_summary['lr_auc_std']:.3f}**。"
                    )

                ml_c1, ml_c2 = st.columns([1.0, 1.2])
                with ml_c1:
                    fpr_lr, tpr_lr, _ = roc_curve(y_te, lr_prob)
                    fpr_rf, tpr_rf, _ = roc_curve(y_te, rf_prob)
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr_rf, y=tpr_rf, mode="lines", name=f"Random Forest (AUC={rf_auc:.3f})", line=dict(color="#66c0f4", width=3)))
                    fig_roc.add_trace(go.Scatter(x=fpr_lr, y=tpr_lr, mode="lines", name=f"Logistic Reg (AUC={lr_auc:.3f})", line=dict(color="#4ecdc4", width=2.5)))
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="隨機基準線 (0.50)", line=dict(color="#8f98a0", dash="dash")))
                    fig_roc.update_layout(template="plotly_dark", title="負評退坑預測 ROC-AUC 曲線",
                                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340)
                    st.plotly_chart(fig_roc, use_container_width=True)
                    st.markdown("""
                    <div class="chart-note">
                        <strong>怎麼看這張圖：</strong> 僅在負評玩家中預測誰會真正退坑。藍／綠線越往左上角拱起、AUC 越接近 1.0，代表結合痛點特徵與評論時數的預測力越顯著優於隨機猜測與多數類基準線。
                    </div>
                    """, unsafe_allow_html=True)

                with ml_c2:
                    importances = rf_clf.feature_importances_
                    imp_df = pd.DataFrame({
                        "特徵變數": X_df.columns,
                        "特徵重要度 (Gini Importance)": np.round(importances, 3)
                    }).sort_values("特徵重要度 (Gini Importance)", ascending=True)
                    fig_imp = px.bar(
                        imp_df, x="特徵重要度 (Gini Importance)", y="特徵變數", orientation="h",
                        template="plotly_dark", title="Random Forest 特徵重要度排行（Gini Importance）"
                    )
                    fig_imp.update_traces(marker_color="#66c0f4")
                    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                          yaxis_title="", height=340)
                    st.plotly_chart(fig_imp, use_container_width=True)
                    st.markdown("""
                    <div class="chart-note">
                        <strong>怎麼看這張圖：</strong> 顯示 Random Forest 在區分「邊罵邊玩」與「罵完退坑」時最依賴哪些特徵（嚴格使用評論當下時數 <code>playtime_at_review</code>，避免任何未來資訊洩漏）。
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("目前負評樣本數或類別分布不足以進行分層交叉驗證，請調高抓取評論數量 (N) 再試。")

            st.divider()
            st.markdown("#### 3. 關聯與穩定度檢驗：痛點會一起爆發嗎？換條件排名會跑掉嗎？")
            v1, v2 = st.columns([1.0, 1.2])
            with v1:
                neg_only_co = df_absa[df_absa["is_neg"]]
                if not neg_only_co.empty:
                    piv_co = pd.crosstab(neg_only_co["review_idx"], neg_only_co["aspect"]).clip(upper=1)
                    co_mat = piv_co.T.dot(piv_co)
                    fig_heat = px.imshow(
                        co_mat, text_auto=True, color_continuous_scale="Blues",
                        template="plotly_dark", title="負面痛點共現矩陣 (Co-occurrence)"
                    )
                    fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=340)
                    st.plotly_chart(fig_heat, use_container_width=True)
                    st.markdown("""
                    <div class="chart-note">
                        <strong>怎麼看這張圖：</strong> 顯示玩家最常在同一則負評裡「同時抱怨哪兩件事」。<strong>格子顏色越深、數字越大</strong>，代表這兩個問題越常連鎖爆發，工程團隊可考慮一併排查。
                    </div>
                    """, unsafe_allow_html=True)

            with v2:
                sens_df, kendall_w = run_sensitivity_kendall_w(df_reviews, prior_strength=float(prior_c))
                if not sens_df.empty:
                    fig_sens = px.line(
                        sens_df, x="門檻 ΔT (分鐘)", y="PPI 分數", color="痛點屬性", markers=True,
                        template="plotly_dark",
                        title=f"敏感度檢定：不同 ΔT 門檻下排名穩健性 (Kendall's W = {kendall_w})"
                    )
                    fig_sens.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340)
                    st.plotly_chart(fig_sens, use_container_width=True)
                    st.markdown("""
                    <div class="chart-note">
                        <strong>怎麼看這張圖：</strong> 測試把「判定退坑的時間門檻」從 15 分鐘拉寬到 180 分鐘時，五大痛點的順序會不會亂跳。<strong>線條越平穩不交叉、W 值越接近 1.0</strong>，代表系統的修復順序非常穩定可靠。
                    </div>
                    """, unsafe_allow_html=True)
