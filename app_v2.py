import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import math
import time
import re
import random
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score, f1_score, accuracy_score

# ==========================================
# 1. é é¢è¨­å®šèˆ‡ Steam æ·±è‰²å±•è¦½é¢¨ CSS S
# ==========================================
st.set_page_config(
    page_title="Steam éŠæˆ²é«”æª¢å„€ï½œæ‰¾å‡ºçœŸæ­£å®³çŽ©å®¶é€€å‘çš„åŽŸå› ", ,
    page_icon="ðŸŽ®",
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
    @media (max-width: 768px) {
        .step-grid {
            grid-template-columns: 1fr;
        }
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
        padding: 16px 20px;
        margin: 12px 0 18px 0;
    }
    .verdict-title { font-size: 18px; font-weight: 800; color: #ff8a8a; margin-bottom: 6px; }
    .verdict-body { font-size: 14.5px; color: #eef4fa; line-height: 1.65; }
    .kpi-card {
        background: linear-gradient(145deg, #171a21 0%, #1e2532 100%);
        border: 1px solid #2a3f5a;
        border-radius: 12px;
        padding: 16px 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.28);
        height: 100%;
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
    .action-card {
        background: #171d29;
        border: 1px solid #2c3e50;
        border-radius: 12px;
        padding: 16px 18px;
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
    .dot-blue {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background-color: #66c0f4; margin-right: 7px;
    }
    .dot-red {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background-color: #ff4b4b; margin-right: 7px;
    }
    /* Tab æ¨™ç±¤å„ªåŒ– */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(23, 26, 33, 0.85);
        border: 1px solid #2a475e;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] {
        background-color: #244058 !important;
        border-bottom: 3px solid #66c0f4 !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">ðŸŽ® Steam éŠæˆ²é«”æª¢å„€ï¼šæ‰¾å‡ºã€ŒçœŸæ­£å®³çŽ©å®¶é€€å‘ã€çš„è‡´å‘½å‚·</div> v>
    <div class="hero-sub">
        çŽ©å®¶çµ¦è² è©•æ™‚ï¼Œæœ‰äº›åªæ˜¯å˜´ä¸ŠæŠ±æ€¨ã€éš”å¤©ç…§æ¨£çŽ©ï¼›æœ‰äº›º›å»æ˜¯<strong>ç½µå®Œå†ä¹Ÿä¸é–é–‹éŠæˆ²ï¼Œç”šè‡³ç›´æŽ¥é€€æ¬¾</strong>ã€‚<br> >
        é€™å¥—ç³»çµ±æœƒè‡ªå‹•è®€å–çŽ©å®¶è©•è«––èˆ‡å¾ŒçºŒéŠçŽ©ç´€éŒ„ï¼Œå¹«é––‹ç™¼åœ˜éšŠå¾žæµ·é‡ç•™è¨€ä¸­æªå‡º<strong>æœ€è‡´å‘½çš„é€€å‘åŽŸå› </strong>ng>ï¼Œä¸¦è‡ªå‹•æŽ¨è–¦<strong>åŒé¡žåž‹ç«¶å“</strong>é€²è¡Œæ©«å‘æ¯”è¼ƒã€‚ €‚
    </div>
    <div class="step-grid">
        <div class="step-box">
            <div class="step-num">STEP 1ï½œæŠ“è©•è«–ï¼‹çœ‹å¾ŒçºŒéŠçŽ©æ™‚æ•¸</div> 
            <div class="step-text">æ¯”å°ã€Œå¯«è² è©•æ™‚ã€èˆ‡ã€Œç¸½éŠçŽ©æ™‚æ•¸ã€ï¼Œåˆ†è¾¨†è¾¨çŽ©å®¶æ˜¯å˜´ä¸ŠæŠ±æ€¨ï¼Œé‚„æ˜¯çœŸçš„é€€å‘äº†ã€‚</div> 
        </div>
        <div class="step-box">
            <div class="step-num">STEP 2ï½œåˆ†å¥æ‹†è§£ï¼Œä¸èª¤å‚·å„ªé»ž</div> >
            <div class="step-text">æŠŠã€Œç•«é¢å¾ˆç¾Žï¼Œä½†ä¸€ç›´é––ƒé€€ã€æ‹†æˆå­å¥åˆ†æžï¼Œç²¾æº–²¾æº–æ­¸é¡žäº”å¤§ç—›é»žï¼Œä¸èª¤åˆ¤å¥½è©•ã€‚</div> 
        </div>
        <div class="step-box">
            <div class="step-num">STEP 3ï½œç®—å‡º 0ï½ž100 ä¿®å¾©æ€¥è¿«åº¦æŽ’è¡Œ</div>
            <div class="step-text">çµåˆçµ±è¨ˆæª¢å®šèˆ‡æ©Ÿå™¨å­¸ç¿’ï¼Œç›´æŽ¥çµ¦å‡ºã€Œé¦¬ä¬ä¸Šä¿® / è¿‘æœŸä¿® / æ…¢æ…¢èª¿ã€æ±ºç­–å»ºè­°ã€‚</div> 
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 2. é ˜åŸŸé—œéµå­—è©žå…¸ã€åŒé¡žåž‹ç«¶å“åº«èˆ‡åŸºæº–æ¨£æœ¬æ±  æ± 
# ==========================================
ASPECT_KEYWORDS = {
    "æ•ˆèƒ½èˆ‡ Bug": ["é–ƒé€€", "å´©æ½°", "å„ªåŒ–", "å¹€æ•¸", "fps", "é»‘å±",  "å¡æ­»", "bug", "å ±éŒ¯", "é¡¯å¡", "æŽ‰å¹€", "ç•¶æ©Ÿ", "è‘—è‰²å™¨", "å¡é “", ", "è¨˜æ†¶é«”"],
    "ç¶²è·¯é€£ç·š": ["é€£ç·š", "ä¼ºæœå™¨", "æ–·ç·š", "å»¶é²", "ping", , "å°åŒ…", "æŽ‰ç·š", "åœŸè±†", "é€£ä¸ä¸Š", "åŒ¹é…ä¸åˆ°", "ç¶²è·¯", ¯", "å›žæº¯"],
    "éŠæˆ²æ©Ÿåˆ¶": ["çŽ©æ³•", "æ©Ÿåˆ¶", "å¤–æŽ›", "ä½œå¼Š", "èˆ‰å ±",  "æ‰‹æ„Ÿ", "åœ°åœ–", "ç©ºæ°£ç‰†", "åŒ¹é…", "éšŠå‹", "é€šè¡Œè­‰", "ç„¡èŠ", ", "å¼•å°Ž", "è¦–è§’", "å°‹è·¯"],
    "æ•¸å€¼å¹³è¡¡": ["å¹³è¡¡", "å‰Šå¼±", "å¢žå¼·", "è¶…æ¨¡", "å‚·å®³", "æ­¦å™¨", "è‹±é›„", "è§’è‰²", "æ•¸å€¼", "å¼·åº¦", "ç ´æ ¼", "é›£åº¦", "åˆ¤å®š"],
    "ç•«é¢ç¾Žè¡“": ["ç•«è³ª", "ç•«é¢", "ç¾Žè¡“", "å»ºæ¨¡", "å…‰å½±", , "è²¼åœ–", "ç‰¹æ•ˆ", "è§£åƒåº¦", "è§£æžåº¦", "é¢¨æ ¼", "é¢¨æ™¯", "éŸ³æ¨‚"] ]
}

ASPECT_PLAIN_DESC = {
    "æ•ˆèƒ½èˆ‡ Bug": "é–ƒé€€ã€é»‘å±ã€æŽ‰å¹€å¡é “æˆ–éŠæˆ²ç•¶æ©Ÿ", ©Ÿ",
    "ç¶²è·¯é€£ç·š": "ä¼ºæœå™¨æ–·ç·šã€é«˜å»¶é²è·³ Ping æˆ–é€£ä¸ä¸Šç·š", š",
    "éŠæˆ²æ©Ÿåˆ¶": "å¤–æŽ›ä½œå¼Šã€ç©ºæ°£ç‰†ã€åŒ¹é…å¤±è¡¡æˆ–¡æˆ–çŽ©æ³•å¡é—œ", 
    "æ•¸å€¼å¹³è¡¡": "è§’è‰²æ­¦å™¨å¤ªå¼·/å¤ªå¼±ã€å¾ŒæœŸé›£åº¦å¤±è¡¡", 
    "ç•«é¢ç¾Žè¡“": "ç•«è³ªæ¨¡ç³Šã€è²¼åœ–å»¶é²è¼‰å…¥æˆ–è¦–è¦ºè¡¨ç¾" ¾" 
}

POS_WORDS = ["ç¥žä½œ", "å„ªç§€", "ç²¾ç·»", "æµæš¢", "å¥½çŽ©", "æŽ¨è–¦", "å––œæ­¡", "è¶…ç¾Ž", "æ»¿æ„", "ä¸éŒ¯", "ç©©å®š", "è‰¯å¿ƒ", "æ­¡æ¨‚", "éœ‡æ’¼", , "é ‚å°–", "å¾ˆæ£’", "å¾ˆé ‚"]
NEG_WORDS = ["çˆ›", "å·®", "åžƒåœ¾", "å¤±æœ›", "å™å¿ƒ", "é€€è²»", "é€€æ¬¾",  "æ¯€äº†", "ç„¡èªž", "å‹¸é€€", "æŠ˜ç£¨", "åç‰¢", "æ²’æ•‘", "æ…¢", "ç…©", , "ç³Ÿç³•", "åš´é‡", "å´©æ½°", "é–ƒé€€", "å¤±è¡¡"] 

CHINESE_GAME_MAP = {
    "é»‘ç¥žè©±": {"appid": "2358720", "name": "Black Myth: Wukong (é»‘ç¥žè©±ï¼šæ‚Ÿç©º)"},
    "æ‚Ÿç©º": {"appid": "2358720", "name": "Black Myth: Wukong (é»‘ç¥žè©±ï¼šæ‚Ÿç©º)"},
    "å¸•é­¯": {"appid": "1623730", "name": "Palworld (å¹»ç¸å¸•é­¯)"}, 
    "å¹»ç¸å¸•é­¯": {"appid": "1623730", "name": "Palworld (å¹»ç¸å¸•é­¯)"}, ,
    "çµ•åœ°æ±‚ç”Ÿ": {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (çµ•åœ°æ±‚ç”Ÿ)"},
    "åƒé›ž": {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (çµ•åœ°æ±‚ç”Ÿ)"}, 
    "è‰¾çˆ¾ç™»æ³•ç’°": {"appid": "1245620", "name": "ELDEN RING (è‰¾çˆ¾ç™»æ³•ç’°)"},
    "æ³•ç’°": {"appid": "1245620", "name": "ELDEN RING (è‰¾çˆ¾ç™»æ³•ç’°)"},
    "éš»ç‹¼": {"appid": "814380", "name": "Sekiro: Shadows Die Twice (éš»ç‹¼ï¼šæš—å½±é›™æ­»)"},
    "è³½åšæœ‹å…‹": {"appid": "1091500", "name": "Cyberpunk 2077 (é›»é¦­å›å®¢ ¢ 2077)"},
    "é›»é¦­å›å®¢": {"appid": "1091500", "name": "Cyberpunk 2077 (é›»é¦­å›å®¢ ¢ 2077)"},
    "å·«å¸«": {"appid": "292030", "name": "The Witcher 3: Wild Hunt (å·«å¸« 3)"},
    "é­”ç‰©çµäºº": {"appid": "2246340", "name": "Monster Hunter Wilds  (é­”ç‰©çµäºº è’é‡Ž)"}, ,
    "æŸå¾·ä¹‹é–€": {"appid": "1086940", "name": "Baldur's Gate 3 (æŸå¾·ä¹‹é–é–€ 3)"},
    "cs2": {"appid": "730", "name": "Counter-Strike 2 (CS2)"},
    "apex": {"appid": "1172470", "name": "Apex Legends"},
    "è™¹å½©å…­è™Ÿ": {"appid": "359550", "name": "Rainbow Six Siege (è™¹å½©å…­è™Ÿï¼šåœæ”»è¡Œå‹•)"}, 
    "çµ•åœ°æˆ°å…µ": {"appid": "553850", "name": "HELLDIVERS 2 (çµ•åœ°æˆ°å…µ 2)"},
    "ç“¦çˆ¾æµ·å§†": {"appid": "892970", "name": "Valheim (ç“¦çˆ¾æµ·å§†)"},
    "æ–¹èˆŸ": {"appid": "2399830", "name": "ARK: Survival Ascended (æ–¹èˆŸï¼šç”Ÿå­˜é£›å‡)"}, 
    "rust": {"appid": "252490", "name": "Rust"},
    "æ˜Ÿéœ²è°·": {"appid": "413150", "name": "Stardew Valley (æ˜Ÿéœ²è°·ç‰©èªž)"},
    "æ–‡æ˜Ž": {"appid": "289070", "name": "Civilization VI (æ–‡æ˜Žå¸åœ‹ VI)"}, 
    "éƒ½å¸‚å¤©éš›ç·š": {"appid": "949230", "name": "Cities: Skylines II (éƒ½å¸‚ï¼šå¤©éš›ç·š 2)"},
    "åœ°å¹³ç·š": {"appid": "1551360", "name": "Forza Horizon 5 (æ¥µé™ç«¶é€Ÿï¼šåœ°å¹³ç·š 5)"}, 
    "2k": {"appid": "2878980", "name": "NBA 2K25"},
    "fc": {"appid": "2669320", "name": "EA SPORTS FC 25"}
}

SAME_GENRE_CATALOG = [
    {"appid": "2358720", "name": "Black Myth: Wukong (é»‘ç¥žè©±ï¼šæ‚Ÿç©º)", "short": "é»‘ç¥žè©±ï¼šæ‚Ÿç©º", "category": "å‹•ä½œ RPG", "genres": ["å‹•ä½œ", "è§’è‰²æ‰®æ¼”", "å†’éšª", "Action", "RPG", "Adventure"]},
    {"appid": "1245620", "name": "ELDEN RING (è‰¾çˆ¾ç™»æ³•ç’°)", "short": "è‰¾çˆ¾ç™»æ³•ç’°", "category": "å‹•ä½œ RPG", "genres": ["å‹•ä½œ", "è§’è‰²æ‰®æ¼”", "Action", "RPG"]},
    {"appid": "814380", "name": "Sekiro: Shadows Die Twice (éš»ç‹¼ï¼šæš—å½±é›™æ­»)", "short": "éš»ç‹¼ï¼šæš—å½±é›™æ­»", "category": "å‹•ä½œ RPG", "genres": ["å‹•ä½œ", "å†’éšª", "Action", "Adventure"]},
    {"appid": "2246340", "name": "Monster Hunter Wilds (é­”ç‰©çµäºº è’é‡Ž)", , "short": "é­”ç‰©çµäºº è’é‡Ž", "category": "å‹•ä½œ RPG", "genres": ["å‹•ä½œ", , "è§’è‰²æ‰®æ¼”", "å†’éšª", "Action", "RPG", "Adventure"]},
    {"appid": "1091500", "name": "Cyberpunk 2077 (é›»é¦­å›å®¢ 2077)", "short":  "é›»é¦­å›å®¢ 2077", "category": "é–‹æ”¾ä¸–ç•Œ RPG", "genres":  ["è§’è‰²æ‰®æ¼”", "å‹•ä½œ", "RPG", "Action"]},
    {"appid": "292030", "name": "The Witcher 3: Wild Hunt (å·«å¸« 3)", "short": "å·«å¸« 3ï¼šç‹‚çµ", "category": "é–‹æ”¾ä¸–ç•Œ RPG", "genres":  ["è§’è‰²æ‰®æ¼”", "RPG"]},
    {"appid": "1086940", "name": "Baldur's Gate 3 (æŸå¾·ä¹‹é–€ 3)", "short":  "æŸå¾·ä¹‹é–€ 3", "category": "è§’è‰²æ‰®æ¼” RPG", "genres": ["è§’è‰²æ‰®æ¼”",  "ç­–ç•¥", "å†’éšª", "RPG", "Strategy", "Adventure"]},
    {"appid": "578080", "name": "PUBG: BATTLEGROUNDS (çµ•åœ°æ±‚ç”Ÿ)", "short": "PUBG çµ•åœ°æ±‚ç”Ÿ", "category": "å¤šäººå°„æ“Šç«¶æŠ€", "genres": ["å‹•ä½œ", "å†’éšª", "å¤§åž‹å¤šäººé€£ç·š", "å…è²»éŠçŽ©", "Action", "Massively y Multiplayer", "Free To Play"]},
    {"appid": "1172470", "name": "Apex Legends", "short": "Apex Legends", "category": "å¤šäººå°„æ“Šç«¶æŠ€", "genres": ["å‹•ä½œ", "å†’éšª", "å…è²»éŠçŽ©", "Action", , "Free To Play"]},
    {"appid": "730", "name": "Counter-Strike 2 (CS2)", "short": "CS2", "category": "å¤šäººå°„æ“Šç«¶æŠ€", "genres": ["å‹•ä½œ", "å…è²»éŠçŽ©", "Action", "Free To o Play"]},
    {"appid": "359550", "name": "Rainbow Six Siege (è™¹å½©å…­è™Ÿï¼šåœæ”»è¡Œå‹•)", "short": "è™¹å½©å…­è™Ÿï¼šåœæ”»è¡Œå‹•", , "category": "å¤šäººå°„æ“Šç«¶æŠ€", "genres": ["å‹•ä½œ", "Action"]},
    {"appid": "553850", "name": "HELLDIVERS 2 (çµ•åœ°æˆ°å…µ 2)", "short": "çµ•åœ°æˆ°å…µ 2", "category": "å¤šäººåˆä½œå°„æ“Š", "genres": ["å‹•ä½œ",  "Action"]},
    {"appid": "1623730", "name": "Palworld (å¹»ç¸å¸•é­¯)", "short":  "å¹»ç¸å¸•é­¯", "category": "é–‹æ”¾ä¸–ç•Œç”Ÿå­˜", "genres": ["å‹•ä½œ",  "å†’éšª", "ç¨ç«‹", "è§’è‰²æ‰®æ¼”", "æ¶å…ˆé«”é©—", "Action", "Adventure", , "Indie", "RPG"]},
    {"appid": "2399830", "name": "ARK: Survival Ascended (æ–¹èˆŸï¼šç”Ÿå­˜é£›å‡)",  "short": "æ–¹èˆŸï¼šç”Ÿå­˜é£›å‡", "category": "é–‹æ”¾ä¸–ç•Œç”Ÿå­˜", "genres":  ["å‹•ä½œ", "å†’éšª", "ç¨ç«‹", "è§’è‰²æ‰®æ¼”", "å¤§åž‹å¤šäººé€£ç·š",  "Action", "Adventure", "Indie", "RPG"]},
    {"appid": "892970", "name": "Valheim (ç“¦çˆ¾æµ·å§†)", "short": "ç“¦çˆ¾æµ·å§†", "category": "é–‹æ”¾ä¸–ç•Œç”Ÿå­˜", "genres": ["å‹•ä½œ", "å†’éšª", "ç¨ç«‹", "è§’è‰²æ‰®æ¼”", "Action", "Adventure", "Indie", "RPG"]}, 
    {"appid": "252490", "name": "Rust", "short": "Rust è…è•", "category": : "å¤šäººé–‹æ”¾ä¸–ç•Œç”Ÿå­˜", "genres": ["å‹•ä½œ", "å†’éšª", "ç¨ç«‹",  "å¤§åž‹å¤šäººé€£ç·š", "è§’è‰²æ‰®æ¼”", "Action", "Adventure", "Indie", "Massively Multiplayer"]},
    {"appid": "2878980", "name": "NBA 2K25", "short": "NBA 2K25", "category": "é‹å‹•ç«¶æŠ€", "genres": ["é‹å‹•", "æ¨¡æ“¬", "Sports", "Simulation"]}, ,
    {"appid": "2669320", "name": "EA SPORTS FC 25", "short": "EA SPORTS FC 25", "category": "é‹å‹•ç«¶æŠ€", "genres": ["é‹å‹•", "æ¨¡æ“¬", "Sports", , "Simulation"]},
    {"appid": "1551360", "name": "Forza Horizon 5 (æ¥µé™ç«¶é€Ÿï¼šåœ°å¹³ç·š 5)",  "short": "æ¥µé™ç«¶é€Ÿï¼šåœ°å¹³ç·š 5", "category": "ç«¶é€Ÿæ¨¡æ“¬", "genres":  ["ç«¶é€Ÿ", "é‹å‹•", "æ¨¡æ“¬", "å‹•ä½œ", "Racing", "Sports", "Simulation"]}, 
    {"appid": "227300", "name": "Euro Truck Simulator 2 (æ­æ´²å¡è»Šæ¨¡æ“¬ 2)", , "short": "æ­æ´²å¡è»Šæ¨¡æ“¬ 2", "category": "æ¨¡æ“¬ç¶“ç‡Ÿ", "genres": : ["æ¨¡æ“¬", "ç¨ç«‹", "Simulation", "Indie"]}, 
    {"appid": "289070", "name": "Civilization VI (æ–‡æ˜Žå¸åœ‹ VI)", "short": "æ––‡æ˜Žå¸åœ‹ VI", "category": "ç­–ç•¥æ¨¡æ“¬", "genres": ["ç­–ç•¥", "Strategy"]}, 
    {"appid": "949230", "name": "Cities: Skylines II (éƒ½å¸‚ï¼šå¤©éš›ç·š 2)", "short": "éƒ½å¸‚ï¼šå¤©éš›ç·š 2", "category": "æ¨¡æ“¬ç¶“ç‡Ÿ", "genres": ["æ¨¡æ“¬", "ç­–ç•¥", "Simulation", "Strategy"]},
    {"appid": "413150", "name": "Stardew Valley (æ˜Ÿéœ²è°·ç‰©èªž)", "short": "æ˜Ÿéœ²è°·ç‰©èªž", "category": "ä¼‘é–’æ¨¡æ“¬ RPG", "genres": ["ç¨ç«‹",  "è§’è‰²æ‰®æ¼”", "æ¨¡æ“¬", "ä¼‘é–’", "Indie", "RPG", "Simulation", "Casual"]}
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

GAME_SNAPSHOT_POOLS = {
    "2358720": [
        ("ç¬¬ä¸‰ç« æµ®å± ç•ŒæŽ‰å¹€è¶…ç´šåš´é‡ï¼Œ4070é¡¯å¡é–é–‹ä¸­ç•«è³ªé‚„æ˜¯ç‹‚é–ƒé€€ï¼Œè‘—è‰²å™¨ç·¨è­¯å´©æ½°ä¸‰æ¬¡ç›´æŽ¥é€€è²»", False, 1.5, 0.0, 48),
        ("å‰›è²·é€²åŽ»ç·¨è­¯è‘—è‰²å™¨å°±ä¸€ç›´é»‘å±é–ƒé€€ï¼Œè²¼åœ––è¼‰å…¥ä¹Ÿå‡ºå•é¡Œï¼Œæ ¹æœ¬é€²ä¸åŽ»éŠæˆ²å·²ç”³è«‹é€€æ¬¾", False, 0.8, 8, 0.0, 62),
        ("æ‰“å®Œäº¢é‡‘é¾ç›´æŽ¥é»‘å±é–ƒé€€å­˜æª”å·®é»žå£žæŽ‰ï¼Œå„ªåŒ–Œ–æ²’åšå¥½ä¹‹å‰ä¸å»ºè­°å…¥æ‰‹", False, 8.4, 0.0, 19), ),
        ("ç•«é¢ç¾Žè¡“å¾ˆé ‚ï¼Œä½†æ°´ç°¾æ´žå¹€æ•¸æš´è·Œåˆ°20å¹€é‚„ç•¶æ©Ÿå…©æ¬¡¡ï¼Œå®Œå…¨å½±éŸ¿æˆ°é¬¥é«”é©—ç›´æŽ¥é—œéŠæˆ²", False, 1.9, 5.0, 34), 
        ("é›–ç„¶å¶çˆ¾æŽ‰å¹€å°å¡é “ä½†èª¿ä½Žé™°å½±å¾Œå‹‰å¼·èƒ½çŽ©ï¼Œå¸Œæœ›å®˜æ–˜æ–¹ç›¡å¿«å‡ºå„ªåŒ–è£œä¸", False, 16.0, 480.0, 7), 
        ("ç©ºæ°£ç‰†å¤šåˆ°é›¢è­œï¼åœ°åœ–æ²’æœ‰å°åœ°åœ–œ–å¼•å°Žå¾ˆå®¹æ˜“è¿·è·¯ï¼ŒæŽ¢ç´¢æ©Ÿåˆ¶è¨­è¨ˆå¾—å¾ˆæŠ˜ç£¨äºº", False, 12.5, 10.0, 85),
        ("æ¨¡çµ„å¡æ­»åœ¨çŸ³é ­ç¸«è£¡å…©æ¬¡ï¼ŒåŠ ä¸Šè¦–è§’éŽ––å®šbugï¼Œæ©Ÿåˆ¶ç´°ç¯€å¾ˆç²—ç³™å‹¸é€€", False, 6.2, 20.0, 14),
        ("å¾ŒæœŸæ•¸å€¼å¹³è¡¡æœ‰é»žå¤±æŽ§ï¼Œéƒ¨åˆ†æ³•è¡“å‰Šå¼±å¾Œå®¹éŒ¯çŽ‡å¤ªä½Žï¼ŒçŽ©åˆ°å¾Œé¢è®Šæˆç´”åç‰¢", False, 31.5, 30.0, 27), 7),
        ("æŸäº›Bosså‚·å®³æ•¸å€¼è¨­è¨ˆä¸åˆç†ï¼Œä½†å¤šæ­»å¹¾æ¬¡èƒŒæ¿é‚„æ˜¯æ‰“éŽä‰“éŽäº†ï¼Œå¸Œæœ›å¾ŒçºŒèª¿æ•´å¹³è¡¡", False, 28.0, 650.0, 9), 
        ("éƒ¨åˆ†å ´æ™¯è²¼åœ–å¶çˆ¾å»¶é²è¼‰å…¥ï¼Œä½†æ•´é«”ç•«é¢ç¾Žè¡“é‚„æ˜¯å¾ˆé ‚ï¼Œç¹¼çºŒæŽ¨é€²åº¦åº¦", False, 19.5, 900.0, 4),
        ("ç¾Žè¡“é¢¨æ ¼èˆ‡æˆ°é¬¥æ‰“æ“Šæ„Ÿç¥žä½œç­‰ç´šï¼Œé›–ç„¶å¶çˆ¾æœ‰å°bugä½†æ•´é«”éžå¸¸éœ‡æ’¼æŽ¨è–¦", True, 45.2, 600.0, 31), ),
        ("ç•«è³ªç²¾ç·»åˆ°åƒåœ¨çœ‹é›»å½±ï¼ŒBossæˆ°æ¼”å‡ºè¶…ç¾Žï¼Œé€™åƒ¹æ ¼å®Œåå…¨è‰¯å¿ƒä¹‹ä½œ", True, 52.0, 840.0, 40)
    ],
    "1245620": [
        ("DLCå¹½å½±æ¨¹æ•¸å€¼å¹³è¡¡å®Œå…¨å¤±æŽ§ï¼ŒçŽ‹çš„å‚·å®³ç ´æ ¼å…©åˆ€ç§’äººï¼ŒçŽ©åˆ°å¾Œé¢è®Šæˆç´”åç‰¢ç›´æŽ¥æ£„å‘", False, 95.0, 0.0, 88), 88),
        ("å¾ŒæœŸBossé›£åº¦æ›²ç·šå¤ªé›¢è­œï¼Œæ­¦å™¨å‰Šå¼±å¤ªå¤šå°Žè‡´æµæ´¾æ²’èè¾¦æ³•çŽ©ï¼Œæ•¸å€¼è¨­è¨ˆå¾ˆè®“äººå¤±æœ›", False, 120.0, 10.0, 65),
        ("æ‰“å¤§çŽ‹æ™‚è¦–è§’éŽ–å®šä¸€ç›´äº‚é£„ï¼Œåœ°åœ–å¼•å°Žä¹Ÿä¸å¤ æ¸…æ¥šï¼ŒæŽ¢ç´¢æ©Ÿåˆ¶æœ‰æ™‚å¾ˆæŠ˜ç£¨", False, 42.0, 15.0,  44),
        ("é–‹æ”¾ä¸–ç•Œå ´æ™¯ä¸€é–‹å…‰è¿½å¹€æ•¸å°±æŽ‰åˆ°30å¹€ï¼Œå¶çˆ¾é‚„æœƒå¡é “é–ƒé€€ï¼Œå„ªåŒ–Œ–é‚„æ˜¯ä¸å¤ å¥½", False, 1.8, 0.0, 37), 
        ("é€£ç·šåˆä½œæ‰¾æœ‹å‹å¬å–¬å–šå¸¸å¸¸æ–·ç·šé€£ä¸ä¸Šä¼ºæœå™¨ï¼Œå¤šäººæ©Ÿåˆ¶çœŸçš„è©²æ”¹é€²", False, , 64.0, 25.0, 29),
        ("éƒ¨åˆ†æ³•è¡“è¢«å‰Šå¼±å¾Œæ‰“èµ·ä¾†æ¯”è¼ƒè¾›è‹¦ï¼Œä½†ç†Ÿæ‚‰ç¯€å¥å¾Œéé‚„æ˜¯æ¯å¤©ç¹¼çºŒæŽ¨åœ–", False, 150.0, 520.0, 14), 
        ("é›–ç„¶å¶çˆ¾å¡é “ä½†é–‹æ”¾ä¸–¸–ç•Œç¾Žè¡“é¢¨æ™¯è·ŸæŽ¢ç´¢æ„Ÿä¾ç„¶ç¥žä½œç­‰ç´šï¼Œéžå¸¸æŽ¨è–¦", True, , 180.0, 900.0, 52),
        ("ç¾Žè¡“å…‰å½±èˆ‡åœ°åœ–è¨­è¨ˆé ‚å°–ï¼Œæˆ°é¬¥æ‰‹æ„Ÿæµæš¢å¥½çŽ©ï¼Œå€¼å¾—ä¸€çŽ©å†çŽ©", True, 210.0, 1100.0, 41) )
    ],
    "578080": [
        ("å¹€æ•¸å„ªåŒ–é‚„æ˜¯ä¸€æ¨£ç³Ÿç³•ï¼Œç…™éœ§å½ˆä¸€ä¸ŸFPSç›´æŽ¥æŽ‰åˆ°30ï¼Œé¡¯å¡é¢¨æ‰‡ç‹‚‚è½‰ç›´æŽ¥é—œéŠæˆ²é€€å‘", False, 1.7, 0.0, 42), ,
        ("æ¯æ¬¡æ”¹ç‰ˆæ›´æ–°å®Œå°±å¿…é––ƒé€€å ±éŒ¯ï¼Œè¨˜æ†¶é«”å ç”¨é«˜åˆ°é›¢è­œï¼Œå„ªåŒ–è¶Šåšè¶Šå›žåŽ»", False, , 14.3, 0.0, 35),
        ("è½åœ°å»ºç¯‰ç‰©è²¼åœ––é‚„æ²’è¼‰å…¥å®Œæˆå°±å¡æ­»ç•¶æ©Ÿï¼Œç•«é¢æ•ˆèƒ½è¡¨ç¾çœŸçš„å‹¸é€€", €", False, 1.9, 0.0, 28),
        ("äºžæœå¤–æŽ›æ»¿å¤©é£›ï¼Œæ¯å ´æ±ºè³½åœˆéƒ½æœ‰é€è¦–éŽ–éŽ–é ­ï¼Œèˆ‰å ±ç³»çµ±æ ¹æœ¬è£é£¾ç”¨ï¼Œå¾¹åº•é€€å‘", False, 420.0, 0.0, , 112),
        ("åŒ¹é…æ©Ÿåˆ¶å®Œå…¨å¤±è¡¡åŠ ä¸Šä¼ºæœå™¨å»¶é²è¶…é«˜ï¼Œæ–Œæ–°æ‰‹å‰›çŽ©å°±è¢«ç‚¸é­šé‚„æ–·ç·šï¼Œé«”é©—æ¥µå·®", False, 9.5, 10.0, 49),
        ("æ›´æ–°å¾Œä¼ºæœå™¨å»¶é²è¶…é«˜ï¼Œå°åŒ…éºå¤±çŽ‡ä¸€ç›´è·³ç´…å­—ï¼Œé–‹é¡çž¬é–çž¬é–“ç›´æŽ¥æ–·ç·šæŽ‰ç·š", False, 185.0, 12.0, 54),
        ("ä¼ºæœå™¨æ™šä¸Šå°––å³°æ™‚æ®µå¶çˆ¾æœƒè·³pingï¼Œåªèƒ½æ›æ—¥æœç¹¼çºŒè·Ÿæœ‹å‹æŽ’", False, 310.0, 0.0, 540.0, 11),
        ("æ­¦å™¨æ•¸å€¼å¹³è¡¡è¶Šæ”¹è¶Šçˆ›ï¼ŒæŸå¹¾æŠŠè¡é‹’æ§å‚·å®³è¶…æ¨¡ï¼Œä½†ä½†ç¿’æ…£å¾Œé‚„æ˜¯æ¯å¤©ä¸Šç·šæ‰“å…©æŠŠ", False, 510.5, 420.0, 18), 
        ("è·Ÿæœ‹å‹å››æŽ’åƒé›žé‚„æ˜¯å¾ˆæ­¡æ¨‚ï¼Œåœ°åœ–œ–æ©Ÿåˆ¶è±å¯Œï¼Œåªæ˜¯å¶çˆ¾æœƒé‡åˆ°å¤–æŽ›", True, 650.0, 960.0, 22), 2),
        ("æ§æ¢°æ‰‹æ„Ÿè·Ÿæˆ°è¡“é…åˆä¾ç„¶æ˜¯å°„æ“ŠéŠæˆ²é ‚å°– ‚å°–ï¼Œè€çŽ©å®¶é‚„æ˜¯å¾ˆæŽ¨è–¦", True, 820.0, 1200.0, 19) 
    ],
    "1172470": [
        ("ä¼ºæœå™¨æ ¹æœ¬åœŸè±†åšçš„ï¼Œæ¯å…©å ´å°±å°åŒ…éºå¤±æŽ‰ç·šæ–·ç·šï¼Œå»ï¼Œå»¶é²é«˜åˆ°æ²’è¾¦æ³•å°æ§ç›´æŽ¥é€€å‘", False, 240.0, 0.0, 96), 6),
        ("é…å°åŒ¹é…æ©Ÿåˆ¶æ¥µåº¦å¤±è¡¡ï¼Œå–Œå–®æŽ’ä¸€ç›´æŽ’åˆ°é ‚çµä¸‰æŽ’è»ŠéšŠï¼Œæ‰“èµ·ä¾†ç´”åç‰¢å‹¸é€€", False, e, 110.0, 5.0, 82),
        ("äºžæœå¤––æŽ›è·Ÿè…³æœ¬ä½œå¼ŠæŠ“ä¸å®Œï¼Œèˆ‰å ±ç³»çµ±å®Œå…¨æ²’åæ‡‰ï¼Œå¾¹åº•å°é€™é€™éŠæˆ²å¤±æœ›", False, 350.0, 0.0, 105), ,
        ("æ–°è³½å­£è‹±é›„æ•¸å€¼å¹³è¡¡åšå£žäº†ï¼ŒæŸè§’è‰²æŠ€èƒ½è¶…æ¨¡ç ´å£žé«”é©—©—ï¼Œå¸Œæœ›å¿«é»žå‰Šå¼±", False, 190.0, 420.0, 31),
        ("æ”¹ç‰ˆé€šè¡Œè­‰æ©Ÿåˆ¶è¶Šä¾†è¶Šå‘ï¼ŒåŠ ä¸Šå¶çˆ¾ä¼ºæœå™¨è·³pingï¼Œå…ˆå…ˆé€€å‘è§€æœ›", False, 85.0, 10.0, 48), 
        ("æ›´æ–°å¾Œé€²éŠæˆ²å¶çˆ¾å ±éŒ¯é–ƒé€€ï¼Œé‚„å¥½é‡é–é–‹èƒ½é€£å›žåŽ»ç¹¼çºŒæ‰“", False, 130.0, 480.0, 12), 
        ("ç§»å‹•æ‰‹æ„Ÿè·Ÿåœ˜éšŠæ§æˆ°ç¯€å¥é‚„æ˜¯å°„æ“ŠéŠæˆ²è£¡æœ€å¥½çŽ©çš„ï¼Œè·Œè·Ÿæœ‹å‹é–‹é»‘å¾ˆæ­¡æ¨‚æŽ¨è–¦", True, 410.0, 860.0, 39), 
        ("è§’è‰²æŠ€èƒ½æ­é…æ©Ÿåˆ¶å„ªç§€ï¼Œç•«é¢ç‰¹æ•ˆæµæš¢ï¼Œè€çŽ©å®¶ä¾èˆŠæŽ¨èˆŠæŽ¨è–¦", True, 520.0, 950.0, 27)
    ],
    "1623730": [
        ("è¨˜æ†¶é«”æ´©æ¼å•é¡Œåš´é‡ï¼ŒçŽ©å…©å°æ™‚FPSå°±æš´è·Œå¿…é ˆé‡é–é‡é–‹éŠæˆ²ï¼Œå„ªåŒ–å¤ªå·®é€€å‘äº†", False, 1.9, 0.0, 43), ),
        ("æ“šé»žå¸•é­¯ä¸€å¤šå¹€æ•¸ç›´æŽ¥æŽ‰åˆ°å€‹ä½æ•¸ï¼Œé‚„é »ç¹é–é–ƒé€€å›žæ¡Œé¢ï¼Œæš«æ™‚ä¸çŽ©äº†", False, 15.4, 0.0, 31), ,
        ("å®˜æ–¹ä¼ºæœå™¨å¡é “åˆ°æ²’è¾¦æ³•çŽ©ï¼Œæ¯ååˆ†é˜æ–·ç·šå›žæº¯ä¸€æ¬¡ï¼Œè“‹å¥½çš‹å¥½çš„åŸºåœ°ç›´æŽ¥æ¶ˆå¤±", False, 28.0, 0.0, 76),
        ("é€£ç·šå»¶é²åš´é‡ä¸”é »ç¹æŽ‰ç·šï¼ŒåŠ ä¸Šå¸•é­¯å¡æ­»bugï¼Œè·Ÿæœ‹å‹é€£‹é€£æ©Ÿé«”é©—æ¥µå·®ç›´æŽ¥é€€å‘", False, 11.2, 5.0, 51), ,
        ("å¸•é­¯åœ¨åŸºåœ°ç¶“å¸¸å¡æ­»åœ¨å±‹é ‚ä¸åƒé£¯ï¼ŒAIå°‹è·¯æ©Ÿåˆ¶bugå¤ªå¤ªå¤šï¼Œæš«æ™‚å…ˆæ”¾è‘—ç­‰æ›´æ–°", False, 42.5, 35.0, 21),
        ("å¾ŒæœŸæŠ“å¯µæ•¸å€¼å¹³è¡¡æœ‰é»žå–®èª¿ï¼Œä½†è·Ÿæœ‹å‹é€£ç·šè“‹åŸºåœ°é‚„æ˜¯çŽ©äº†å¾ˆä¹…", False, 55.0, 600.0,  8),
        ("çŽ©æ³•èžåˆæŠ“å¯µè·Ÿç”Ÿå­˜å»ºé€ éžå¸¸ä¸Šé ­ï¼Œç•«é¢é¢¨æ ¼å¯æ„›åˆå¥½çˆå¥½çŽ©ï¼Œéžå¸¸æŽ¨è–¦", True, 68.0, 780.0, 35) )
    ]
}

DEFAULT_SNAPSHOT_POOL = [
    ("æ›´æ–°å¾Œä¸€ç›´é–ƒé€€å›žæ¡Œé¢ï¼Œå‰›è²·ä¸åˆ°å…©å°æ™‚ç›´æŽ¥ç”³è«‹é€€æ¬¾", False, 1.2, 0.0, 0, 62),
    ("å„ªåŒ–å¤ªå·®äº†ï¼Œä¸€é€²å ´å°±ç˜‹ç‹‚é–ƒé€€ï¼Œæ ¹æœ¬æ²’è¾¦æ³•æ­£å¸¸éŠçŽ©", False, 1.6, 0.0, 48), 
    ("ä¼ºæœå™¨æ¥µåº¦ä¸ç©©å®šï¼Œæ‰“åˆ°ä¸€åŠçªç„¶æ–·ç·šï¼Œé€™å“è³ªä»¤äººå¤äººå¤±æœ›", False, 12.4, 5.0, 51),
    ("é–‹ä¸­ç­‰è¨­å®šé‚„æ˜¯ç‹‚æŽ‰å¹€ï¼Œå¹€æ•¸æš´è·Œè¶…åš´é‡ï¼Œå¸Œæœ›å¿«é»žä¿®®å„ªåŒ–", False, 3.5, 0.0, 35),
    ("å°æˆ°ç’°å¢ƒå¤––æŽ›å¤ªå¤šäº†ï¼Œèˆ‰å ±ç³»çµ±æ ¹æœ¬æ²’ç”¨ï¼Œå¾¹åº•å‹¸é€€", False, 58.0, 15.0, 74),
    ("æ™šä¸Šå°–å³°æ™‚æ®µå»¶é²è¶…é«˜ï¼Œä¸€ç›´è·³pingæ ¹æœ¬é€£ä¸ä¸Šä¼ºæœå™¨", False, 18.0, 0, 10.0, 33),
    ("é€²éŠæˆ²é»‘å±å¡æ­»å…©æ¬¡ï¼Œé€£æ•™å­¸é—œéƒ½éŽä¸åŽ»ç›´æŽ¥é€€è²»", ²»", False, 0.8, 0.0, 44),
    ("åŒ¹é…æ©Ÿåˆ¶å®Œå…¨å¤±è¡¡ï¼Œæ––°æ‰‹ä¸€ç›´æŽ’åˆ°è€æ‰‹ï¼Œé«”é©—å¾ˆå·®", False, 9.5, 10.0, 29), 
    ("è‘—è‰²å™¨ç·¨è­¯ç•°å¸¸ï¼Œé¡¯å¡é¢¨æ‰‡ç‹‚è½‰é‚„ç•¶æ©Ÿä¸€æ¬¡ï¼Œå¤ªæŠ˜ç££¨äº†", False, 2.2, 0.0, 26),
    ("æ­¦å™¨èˆ‡è§’è‰²æ•¸å€¼å¹³è¡¡ç³Ÿç³•ï¼Œæ–°è§’å¼·åº¦ç ´æ ¼ï¼Œå¸Œæœ›ä¸‹ç‰ˆå‰Šå¼±", False, 41.0, 360.0, 16),
    ("çŽ©æ³•å¾ŒæœŸé‡è¤‡åº¦ç•¥é«˜æœ‰é»žç„¡èŠï¼Œå¶çˆ¾ä¸Šç·šè§£æ¯æ—¥ä»»å‹™é‚‹™é‚„å¯ä»¥", False, 27.5, 420.0, 9), 
    ("éƒ¨åˆ†å ´æ™¯è²¼åœ–è¼‰å…¥åæ…¢ï¼Œä½†æ•´é«”ç¾Žè¡“é¢¨æ ¼é‚„æ˜¯å¾ˆæœ‰æ°´æº–", False, 19.0, 480.0, , 6),
    ("ç•«é¢ç¾Žè¡“èˆ‡å…‰å½±å»ºæ¨¡éžå¸¸ç²¾ç·»ï¼Œå…§å®¹è±å¯Œå¾ˆå€¼å¾—æŽ¨è–¦", ", True, 55.0, 540.0, 24),
    ("è·Ÿæœ‹å‹é€£ç·šéžå¸¸æ­¡æ¨‚ï¼Œæ•´é«”æ‰‹æ„Ÿæµæš¢å¥½çŽ©ï¼Œçµ¦å€‹å¥½è©•", ", True, 48.0, 720.0, 21)
]

# ==========================================
# 3. æ ¸å¿ƒæ¼”ç®—æ³•ã€Steam éŠæˆ²é¡žåž‹åµæ¸¬èˆ‡åŒé¡žæŽ¨è–¦ è–¦
# ==========================================
def classify_lifecycle(hrs):
    if hrs <= 2.0:
        return "1. å‰›è²·å°±é€€å‘ (â‰¤2å°æ™‚é€€æ¬¾æœŸ)" "
    elif hrs <= 20.0:
        return "2. çŽ©æ²’å¹¾å¤©æ£„å‘ (2~20å°æ™‚)" "
    return "3. è€çŽ©å®¶å¿ƒå¯’ (>20å°æ™‚)" "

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
    # æŽ’åºä¸¦è½‰ç¾©ï¼Œé¿å…é‡è¤‡åµŒå¥—æ›¿æ› HTML span æ¨™ç±¤ ™ç±¤
    unique_kws = sorted(set(kws), key=len, reverse=True)
    if not unique_kws:
        return escaped
    combined_pattern = re.compile("|".join(re.escape(kw) for kw in unique_kws), re.IGNORECASE)
    return combined_pattern.sub(lambda m: f'<span class="kw-highlight">{m.group(0)}</span>', escaped)

@st.cache_data(ttl=3600)
def get_game_details(appid):
    """å–å¾— Steam éŠæˆ²çš„æœ€æ–°å°é¢åœ–èˆ‡å®˜æ–¹éŠæˆ²é¡žåž‹æ¨™ç±¤""" ¤"""
    if not str(appid).isdigit():
        return {"header_image": None, "genres": []}
    headers = {"User-Agent": "Mozilla/5.0"}
    header_url = None
    genres = []
    try:
        res = requests.get(
            f"https://store.steampowered.com/api/appdetails?appids={appid}&l=tchinese",
            headers=headers, timeout=5
        )
        if res.status_code == 200:
            clean_txt = res.text.lstrip('\ufeff').strip()
            data = json.loads(clean_txt).get(str(appid), {})
            if data.get("success") and data.get("data"):
                info = data["data"]
                header_url = info.get("header_image")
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

    return {"header_image": header_url, "genres": genres}

def get_game_header_url(appid):
    return get_game_details(appid).get("header_image")

def recommend_same_genre_games(appid, game_name="", top_k=3):
    """ä¾æ“šç›®æ¨™éŠæˆ²çš„ Steam é¡žåž‹æ¨™ç±¤ï¼Œè‡ªå‹•æŽ¨è–è–¦æœ€ç›¸è¿‘çš„åŒé¡žåž‹ç«¶å“""" "
    aid = str(appid) if appid else ""
    details = get_game_details(aid) if aid.isdigit() else {"genres": []}
    target_genres = details.get("genres", [])

    if aid in CURATED_PEER_MAP:
        recs = [CATALOG_BY_ID[pid] for pid in CURATED_PEER_MAP[aid] if pid in CATALOG_BY_ID and pid != aid]
        return recs[:top_k], target_genres

    name_low = str(game_name).lower()
    inferred_genres = list(target_genres)
    if any(k in name_low for k in ["nba", "2k", "fc ", "fifa", "madden", "mlb", "wwe", "tennis"]):
        inferred_genres += ["é‹å‹•", "æ¨¡æ“¬", "Sports", "Simulation"] 
    elif any(k in name_low for k in ["forza", "f1", "need for speed", "racing", "rally", "ç«¶é€Ÿ"]):
        inferred_genres += ["ç«¶é€Ÿ", "é‹å‹•", "Racing", "Sports"] 
    elif any(k in name_low for k in ["call of duty", "battlefield", "valorant", "counter-strike", "shooter", "pubg", "apex"]):
        inferred_genres += ["å‹•ä½œ", "å¤§åž‹å¤šäººé€£ç·š", "å…è²»éŠçŽ©", , "Action", "Free To Play"]
    elif any(k in name_low for k in ["survival", "craft", "ç”Ÿå­˜", "å»ºé€ ", "æ–¹èˆŸ", "å¸•é­¯"]):
        inferred_genres += ["å†’éšª", "ç¨ç«‹", "è§’è‰²æ‰®æ¼”", "Adventure",  "Indie", "RPG"]
    elif any(k in name_low for k in ["civilization", "total war", "age of empires", "cities", "ç­–ç•¥", "æ¨¡æ“¬"]):
        inferred_genres += ["ç­–ç•¥", "æ¨¡æ“¬", "Strategy", "Simulation"]

    target_set = set(g.lower() for g in inferred_genres if g)
    scored = []
    for item in SAME_GENRE_CATALOG:
        if item["appid"] == aid:
            continue
        item_set = set(g.lower() for g in item["genres"])
        overlap = len(target_set & item_set)
        bonus = 0
        for special in ["é‹å‹•", "sports", "ç«¶é€Ÿ", "racing", "ç­–ç•¥",  "strategy", "æ¨¡æ“¬", "simulation", "å…è²»éŠçŽ©", "free to play", "ç¨ç«‹", ", "indie"]:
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
        url = f"https://store.steampowered.com/api/storesearch/?term={requests.utils.quote(term_clean)}&l=zh-tw&cc=TW"
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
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

def fetch_steam_data(appid, target_count, churn_threshold_mins, progress_bar=None, status_text=None):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}
    reviews_dict = {}
    for lang in ["tchinese", "schinese"]:
        if len(reviews_dict) >= target_count:
            break
        cursor, retry_fail = "*", 0
        while len(reviews_dict) < target_count:
            params = {
                "json": 1, "filter": "recent", "language": lang,
                "review_type": "all", "purchase_type": "all",
                "num_per_page": 100, "cursor": cursor
            }
            success, reviews, res_obj = False, [], {}
            for _ in range(2):
                try:
                    resp = requests.get(f"https://store.steampowered.com/appreviews/{appid}", params=params, headers=headers, timeout=5)
                    if resp.status_code == 200:
                        clean_body = resp.text.lstrip('\ufeff').strip()
                        if clean_body.startswith("{"):
                            res_obj = json.loads(clean_body)
                            reviews = res_obj.get("reviews", [])
                            success = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not success or not reviews:
                retry_fail += 1
                if retry_fail >= 1:
                    break
                continue
            for r in reviews:
                rid = str(r.get("recommendationid"))
                if rid not in reviews_dict:
                    author = r.get("author", {})
                    pt_forever = float(author.get("playtime_forever", 0))
                    pt_at_review = float(author.get("playtime_at_review", pt_forever))
                    post_mins = max(0.0, pt_forever - pt_at_review)
                    voted_up = bool(r.get("voted_up", False))
                    reviews_dict[rid] = {
                        "review_id": rid,
                        "text": str(r.get("review", "")),
                        "voted_up": voted_up,
                        "timestamp_created": r.get("timestamp_created"),
                        "playtime_at_review_hrs": round(pt_at_review / 60.0, 1),
                        "post_review_mins": post_mins,
                        "votes_up": int(r.get("votes_up", 0)),
                        "is_churned": (not voted_up) and (post_mins <= churn_threshold_mins)
                    }
            new_cursor = res_obj.get("cursor")
            if not new_cursor or new_cursor == cursor:
                break
            cursor = new_cursor
            if progress_bar and status_text:
                curr = min(len(reviews_dict), target_count)
                progress_bar.progress(curr / target_count)
                status_text.text(f"æ­£åœ¨æ”¶é›† Steam çŽ©å®¶è©•è«–èˆ‡éŠçŽ©æ™‚æ•¸... ({curr:,} / {target_count:,} å‰‡)") 
            time.sleep(0.25)

    df = pd.DataFrame(list(reviews_dict.values()))
    source_type = "live"

    if df.empty:
        source_type = "cached_benchmark"
        rng = random.Random(int(appid) if str(appid).isdigit() else 42)
        pool = GAME_SNAPSHOT_POOLS.get(str(appid), DEFAULT_SNAPSHOT_POOL)
        dates = pd.date_range(end=pd.Timestamp.today(), periods=14)
        demo_rows = []
        weights = [max(3.0, (len(pool) - idx) ** 1.15) for idx in range(len(pool))]
        if len(weights) >= 2:
            weights[-2], weights[-1] = 16.0, 14.0

        for i in range(target_count):
            txt, is_up, b_hrs, b_post, b_votes = rng.choices(pool, weights=weights, k=1)[0]
            j_hrs = max(0.3, round(b_hrs * rng.lognormvariate(0, 0.55), 1))
            j_votes = max(0, int(b_votes * rng.lognormvariate(0, 0.7) + rng.randint(0, 5)))
            if not is_up:
                if b_post <= churn_threshold_mins:
                    if rng.random() < 0.18:
                        j_post = round(rng.uniform(churn_threshold_mins + 30, 540.0), 1)
                    else:
                        j_post = max(0.0, round(b_post * rng.uniform(0.3, 1.8) + rng.uniform(0, 15), 1))
                else:
                    if rng.random() < 0.22:
                        j_post = 0.0 if churn_threshold_mins <= 0 else round(rng.uniform(0.0, churn_threshold_mins * 0.8), 1)
                    else:
                        j_post = max(0.0, round(b_post * rng.uniform(0.5, 1.6), 1))
            else:
                j_post = max(0.0, round(b_post * rng.uniform(0.5, 1.5), 1))

            d = rng.choice(dates)
            demo_rows.append({
                "review_id": f"snap_{appid}_{i}",
                "text": txt,
                "voted_up": is_up,
                "timestamp_created": int(d.timestamp()),
                "playtime_at_review_hrs": j_hrs,
                "post_review_mins": j_post,
                "votes_up": j_votes,
                "is_churned": (not is_up) and (j_post <= churn_threshold_mins)
            })
        df = pd.DataFrame(demo_rows)

    df["timestamp_created"] = pd.to_numeric(df["timestamp_created"], errors="coerce")
    df = df.dropna(subset=["timestamp_created"])
    df["date"] = pd.to_datetime(df["timestamp_created"], unit="s", errors="coerce").dt.date
    df = df.dropna(subset=["date"]).head(target_count).reset_index(drop=True)
    return df, source_type

def run_sentence_absa(df):
    results = []
    keyword_hits = {}
    for idx, row in df.iterrows():
        raw_text = str(row["text"])
        overall_neg = not bool(row["voted_up"])
        is_churned = bool(row["is_churned"])
        votes_up = max(0, int(row.get("votes_up", 0)))
        empathy_weight = 1.0 + np.log1p(votes_up)
        clauses = [c.strip().lower() for c in re.split(r'[ï¼Œã€‚ï¼ï¼Ÿï¼›\n,.!?;]+', raw_text) if c.strip()] 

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
    neg_only = df_absa[df_absa["is_neg"]]
    g_churn = neg_only["is_churned_pain"].mean() if not neg_only.empty else 0.0

    tot_n = len(df_reviews)
    tot_churn = int(df_reviews["is_churned"].sum())

    rows = []
    for asp in ASPECT_KEYWORDS.keys():
        sub = df_absa[df_absa["aspect"] == asp]
        if sub.empty:
            continue
        m_cnt = len(sub)
        n_cnt = int(sub["is_neg"].sum())
        c_cnt = int(sub["is_churned_pain"].sum())
        w_vol = sub["empathy_weight"].sum()

        a, b = c_cnt, max(0, n_cnt - c_cnt)
        c = max(0, tot_churn - a)
        d = max(0, (tot_n - n_cnt) - c)
        or_val, ci_low, ci_high, p_val = calc_odds_ratio_ci_pvalue(a, b, c, d)
        sig = f"{p_val:.3f} ***" if p_val < 0.001 else (f"{p_val:.3f} **" if p_val < 0.01 else (f"{p_val:.3f} *" if p_val < 0.05 else f"{p_val:.3f} (ns)"))

        raw_neg_rate = n_cnt / m_cnt if m_cnt > 0 else 0.0
        s_neg = (n_cnt + prior_strength * g_neg) / (m_cnt + prior_strength)
        s_churn = (c_cnt + prior_strength * g_churn) / (n_cnt + prior_strength)
        w_share = w_vol / total_weighted if total_weighted > 0 else 0.0
        med_pt = sub[sub["is_neg"]]["playtime_hrs"].median() if n_cnt > 0 else 0.0

        rows.append({
            "ç—›é»žå±¬æ€§": asp,
            "æåŠæ¬¡æ•¸": m_cnt, t,
            "è² é¢æåŠæ•¸": n_cnt, nt,
            "åŽŸå§‹è² è©•çŽ‡ (%)": round(raw_neg_rate * 100, 1),
            "å¹³æ»‘è² è©•çŽ‡ (%)": round(s_neg * 100, 1),
            "å¹³æ»‘æµå¤±è½‰åŒ–çŽ‡ (%)": round(s_churn * 100, 1), 
            "æµå¤±å‹ç®—æ¯” (OR)": f"{or_val}x", ,
            "OR 95% ä¿¡è³´å€é–“": f"[{ci_low}, {ci_high}]", 
            "å¡æ–¹æª¢å®š p-value": sig, 
            "è² è©•ä¸­ä½æ•¸æ™‚æ•¸ (hr)": round(med_pt, 1),
            "_or_num": or_val,
            "_ci_low": ci_low,
            "_ci_high": ci_high,
            "_raw": (w_share * 0.30) + (s_neg * 0.35) + (s_churn * 0.35)
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    max_s = res["_raw"].max()
    res["ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"] = np.round((res["_raw"] / max_s) * 100, 1) if  max_s > 0 else 0.0
    return res.sort_values("ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)",  ascending=False).reset_index(drop=True)

def build_ml_dataset(df_reviews, df_absa):
    feat = pd.DataFrame(index=df_reviews.index)
    feat["éŠçŽ©æ™‚æ•¸ (å°æ•¸)"] = = np.log1p(df_reviews["playtime_at_review_hrs"].clip(lower=0))
    feat["ä»–äººæŒ‰è®šå…±é³´ (å°æ•¸)"] =  np.log1p(df_reviews["votes_up"].clip(lower=0))
    feat["è©•è«–å­—æ•¸é•·åº¦"] = df_reviews["text"].astype(str).str.len()

    neg_absa = df_absa[df_absa["is_neg"]] if not df_absa.empty else pd.DataFrame(columns=["review_idx", "aspect"])
    for asp in ASPECT_KEYWORDS.keys():
        hit_idxs = set(neg_absa[neg_absa["aspect"] == asp]["review_idx"].tolist())
        feat[f"é‡åˆ°ç—›é»žï¼š{asp}"] = [1.0 if i in hit_idxs else 0.0 for i in  df_reviews.index]

    y = df_reviews["is_churned"].astype(int).values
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
        ppi_map = dict(zip(tmp_ppi["ç—›é»žå±¬æ€§"], tmp_ppi["ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"])) 
        scores = [ppi_map.get(a, 0.0) for a in aspects_order]
        ranks = pd.Series(scores).rank(ascending=False, method="average").values
        rank_matrix.append(ranks)
        for a, sc, rk in zip(aspects_order, scores, ranks):
            trend_records.append({"é–€æª» Î”T (åˆ†é˜)": f"â‰¤ {t}m",  "ç—›é»žå±¬æ€§": a, "PPI åˆ†æ•¸": sc, "æ€¥è¿«åº¦æŽ’å": rk}) )

    if len(rank_matrix) < 2:
        return pd.DataFrame(trend_records), 1.0
    mat = np.array(rank_matrix)
    m, k = mat.shape
    rank_sums = mat.sum(axis=0)
    mean_r = m * (k + 1) / 2.0
    s_val = np.sum((rank_sums - mean_r) ** 2)
    w_val = (12.0 * s_val) / (m ** 2 * (k ** 3 - k)) if k > 1 else 1.0
    return pd.DataFrame(trend_records), round(min(1.0, max(0.0, w_val)), 4)

def generate_markdown_brief(game_name, total_n, neg_ratio, churn_in_neg, refund_cnt, churn_mins, ppi_df):
    top1 = ppi_df.iloc[0]
    cols = ["ç—›é»žå±¬æ€§", "æåŠæ¬¡æ•¸", "è² é¢æåŠæ•¸", "å¹³æ»‘è² è©•çŽ‡ è©•çŽ‡ (%)", "å¹³æ»‘æµå¤±è½‰åŒ–çŽ‡ (%)", "æµå¤±å‹ç®—æ¯” (OR)", "å¡æ–¡æ–¹æª¢å®š p-value", "ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"] ]
    sub_tbl = ppi_df[cols]
    try:
        md_table = sub_tbl.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in sub_tbl.values]
        md_table = "\n".join([header, sep] + body)

    lines = [
        f"# Steam éŠæˆ²é«”æª¢å ±å‘Šï¼š{game_name}", 
        "",
        "## 1. æ ¸å¿ƒæŒ‡æ¨™æ‘˜è¦", 
        f"- **åˆ†æžè©•è«–ç¸½æ•¸**ï¼š{total_n:,} å‰‡", 
        f"- **æ•´é«”è² è©•æ¯”ä¾‹**ï¼š{neg_ratio:.1f}%",
        f"- **ç½µå®ŒçœŸçš„é€€å‘æ¯”ä¾‹ (è©•è«–å¾ŒéŠçŽ© â‰¤ {churn_mins} } åˆ†é˜)**ï¼š{churn_in_neg:.1f}%", 
        f"- **2 å°æ™‚å…§é€€æ¬¾é«˜é¢¨éšªäººæ•¸**ï¼š{refund_cnt} äºº", 
        "",
        "## 2. ç—›é»žä¿®å¾©æ€¥è¿«åº¦èˆ‡çµ±è¨ˆæª¢å®šè¡¨",
        md_table,
        "",
        "## 3. å„ªå…ˆä¿®å¾©å»ºè­°",
        f"- **ç¬¬ä¸€å„ªå…ˆï¼ˆç·Šæ€¥ç†±ä¿®ï¼‰**ï¼šã€{top1['ç—›é»žå±¬æ€§']}ã€‘ï¼ˆæ€¥¥è¿«åº¦ {top1['ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)']} åˆ†ï½œé€€å‘é¢¨éšªå€æ•¸ •¸ {top1['æµå¤±å‹ç®—æ¯” (OR)']}ï½œä¸­ä½æ•¸éŠçŽ©æ™‚æ•¸ æ•¸ {top1['è² è©•ä¸­ä½æ•¸æ™‚æ•¸ (hr)']} å°æ™‚ï¼‰ã€‚" "
    ]
    return "\n".join(lines)

# ==========================================
# 4. Session State åˆå§‹åŒ–èˆ‡å…±ç”¨åŸ·è¡Œå‡½å¼  
# ==========================================
for key, default in [
    ("data_ready", False), ("df_reviews", None), ("source_type", ""),
    ("selected_name", ""), ("selected_appid", ""),
    ("pk_df", None), ("pk_name", ""), ("pk_appid", ""), ("pk_enabled", True),
    ("last_uploaded_name", "")
]:
    if key not in st.session_state:
        st.session_state[key] = default

def load_game_pair(main_appid, main_name, pk_appid, pk_name, n_cnt, c_mins, use_pk=True):
    p_bar = st.progress(0)
    s_txt = st.empty()
    df_main, src_type = fetch_steam_data(main_appid, n_cnt, c_mins, p_bar, s_txt)
    p_bar.empty()
    s_txt.empty()
    st.session_state["df_reviews"] = df_main
    st.session_state["source_type"] = src_type
    st.session_state["selected_name"] = main_name
    st.session_state["selected_appid"] = main_appid
    st.session_state["pk_enabled"] = bool(use_pk and pk_appid)
    if use_pk and pk_appid:
        df_comp, _ = fetch_steam_data(pk_appid, n_cnt, c_mins)
        st.session_state["pk_df"] = df_comp
        st.session_state["pk_name"] = pk_name
        st.session_state["pk_appid"] = pk_appid
    else:
        st.session_state["pk_df"] = None
        st.session_state["pk_name"] = ""
        st.session_state["pk_appid"] = ""
    st.session_state["data_ready"] = True

# ==========================================
# 5. å´é‚Šæ¬„ï¼šéš¨æ™‚åˆ‡æ›éŠæˆ² ï¼‹ é€²éšŽè³‡æ–™ç§‘å­¸åƒæ•¸ æ•¸
# ==========================================
with st.sidebar:
    st.header("ðŸŽ›ï¸ æ“ä½œé¢æ¿") ¿")
    if st.session_state["data_ready"]:
        if st.button("ðŸ  å›žåˆ°é¦–é é‡æ–°æŒ‘é¸éŠæˆ²", ˆ²", use_container_width=True):
            st.session_state["data_ready"] = False
            st.rerun()
        st.divider()

    st.subheader("ðŸ” å¿«é€Ÿåˆ‡æ›ï¼æ¯”è¼ƒéŠæˆ²") ²")
    sb_kw1 = st.text_input("ä¸»é«”æª¢éŠæˆ²", value="é»‘ç¥žè©±", key="sb_kw1") 
    sb_games1 = smart_steam_search(sb_kw1)
    sb_appid1, sb_name1 = None, ""
    if sb_games1:
        sb_opts1 = {g["display"]: g for g in sb_games1}
        sb_ch1 = st.selectbox("é¸æ“‡ä¸»éŠæˆ²", list(sb_opts1.keys()), , key="sb_sel1")
        sb_appid1, sb_name1 = sb_opts1[sb_ch1]["appid"], sb_opts1[sb_ch1]["name"]
    elif sb_kw1.strip().isdigit():
        sb_appid1, sb_name1 = sb_kw1.strip(), f"AppID {sb_kw1.strip()}"

    sb_pk_on = st.toggle("âš”ï¸ é–‹å•Ÿé›™éŠæˆ² PK æ¯”è¼ƒ", value=True, , key="sb_pk_on")
    sb_appid2, sb_name2 = None, ""
    if sb_pk_on:
        sb_kw2 = st.text_input("å°ç…§çµ„éŠæˆ²", value="è‰¾çˆ¾ç™»æ³•ç’°", , key="sb_kw2")
        sb_games2 = smart_steam_search(sb_kw2)
        if sb_games2:
            sb_opts2 = {g["display"]: g for g in sb_games2}
            sb_ch2 = st.selectbox("é¸æ“‡å°ç…§éŠæˆ²", list(sb_opts2.keys()), ), key="sb_sel2")
            sb_appid2, sb_name2 = sb_opts2[sb_ch2]["appid"], sb_opts2[sb_ch2]["name"]
        elif sb_kw2.strip().isdigit():
            sb_appid2, sb_name2 = sb_kw2.strip(), f"AppID {sb_kw2.strip()}"

    sb_run = st.button("ðŸš€ å¥—ç”¨ä¸¦é–‹å§‹é«”æª¢", type="primary", use_container_width=True, key="sb_run")

    st.divider()
    with st.expander("âš™ï¸ é€²éšŽåƒæ•¸èª¿æ•´", expanded=False): :
        target_count = st.slider("åˆ†æžè©•è«–æ•¸é‡ (N)", 100, 1200, 400, 100) )
        churn_mins = st.slider("åˆ¤å®šã€ŒçœŸçš„é€€å‘ã€é–€æª» Î”T (åˆ†é˜)", 0, 0, 180, 60, 15,
                               help="ç•™è² è©•å¾Œï¼Œå¦‚æžœå¾ŒçºŒæ–°å¢žéŠçŽ©æ™‚é–“ä¸è¶…éŽé€™å€‹åˆ†é˜æ•¸ï¼Œå°±åˆ¤å®šç‚ºå¯¦è³ªé€€å‘") ‘") 
        prior_c = st.slider("è²è‘‰æ–¯å°æ¨£æœ¬å¹³æ»‘å¼·åº¦ (C)", 0, 20, 10, 2, ,
                            help="é˜²æ­¢å†·é–€å±¬æ€§å› ç‚ºæ¨£æœ¬å¤ªå°‘è€Œè¡åˆ° 100% è² è©•") 
        uploaded_csv = st.file_uploader("ä¸Šå‚³æœ¬åœ°è©•è«– CSV æª”", type=["csv"])

if uploaded_csv is not None:
    try:
        df_up = pd.read_csv(uploaded_csv)
        required_cols = {"text", "voted_up"}
        if not required_cols.issubset(set(df_up.columns)):
            st.sidebar.error("CSV æª”æ¡ˆå¿…é ˆåŒ…å« 'text' èˆ‡ 'voted_up'  æ¬„ä½ï¼") )
        else:
            if "votes_up" not in df_up.columns:
                df_up["votes_up"] = 0
            if "playtime_at_review_hrs" not in df_up.columns:
                df_up["playtime_at_review_hrs"] = 5.0
            if "post_review_mins" not in df_up.columns:
                df_up["post_review_mins"] = 0.0
            if "date" not in df_up.columns:
                df_up["date"] = pd.Timestamp.today().date()
            else:
                df_up["date"] = pd.to_datetime(df_up["date"], errors="coerce").dt.date.fillna(pd.Timestamp.today().date())

            st.session_state["df_reviews"] = df_up
            st.session_state["source_type"] = "uploaded_csv"
            st.session_state["selected_name"] = f"è‡ªè¨‚è³‡æ–™é›† ({uploaded_csv.name})"
            st.session_state["selected_appid"] = "custom"
            st.session_state["pk_enabled"] = False
            st.session_state["data_ready"] = True
    except Exception as e:
        st.sidebar.error(f"è®€å– CSV å¤±æ•—ï¼š{e}") 

if sb_run:
    if sb_appid1:
        load_game_pair(sb_appid1, sb_name1, sb_appid2, sb_name2, target_count, churn_mins, use_pk=sb_pk_on)
    else:
        st.sidebar.warning("è«‹å…ˆè¼¸å…¥æœ‰æ•ˆçš„ Steam éŠæˆ²åç¨±æˆ–æ•¸å­— ­— AppIDï¼") 

# ==========================================
# 6. é¦–é ç•«é¢ï¼šè‡ªç”±é¸æ“‡éŠæˆ² ï¼‹ åŒé¡žåž‹ç«¶å“è‡ªå‹•æŽ¨è–¦ Ž¨è–¦
# ==========================================
if not st.session_state["data_ready"]:
    st.markdown("""
    <div class="picker-header">
        <div style="font-size:19px;font-weight:800;color:#ffffff;margin-bottom:4px;">ðŸŽ¯ ç¬¬ä¸€æ­¥ï¼šé¸æ“‡ä½ æƒ³é«”æª¢èˆ‡æ¯”è¼ƒçš„ Steam éŠæˆ²</div> >
        <div style="font-size:13.5px;color:#b8cde0;">å…ˆåœ¨å·¦å´é¸å‡ºã€ŒéŠæˆ² ˆ² Aã€ï¼Œç³»çµ±æœƒè‡ªå‹•åµæ¸¬å®ƒçš„ Steam éŠæˆ²é¡žåž‹ï¼Œä¸¦åœ¨ä¸‹æ–‹æ–¹æŽ¨è–¦<strong>åŒé¡žåž‹çš„ç«¶å“éŠæˆ²</strong>è®“ä½ ä¸€éµæ¯”è¼ƒã€‚</div> iv>
    </div>
    """, unsafe_allow_html=True)

    col_g1, col_vs, col_g2 = st.columns([1.2, 0.25, 1.2])

    with col_g1:
        st.markdown('<h4><span class="dot-blue"></span>éŠæˆ²  Aï¼ˆä¸»è¦é«”æª¢å°è±¡ï¼‰</h4>', unsafe_allow_html=True) )
        home_kw1 = st.text_input("è¼¸å…¥éŠæˆ²åç¨±æˆ– AppID", ", value="é»‘ç¥žè©±", key="home_kw1")
        home_games1 = smart_steam_search(home_kw1)
        h_appid1, h_name1 = None, ""
        if home_games1:
            h_opts1 = {g["display"]: g for g in home_games1}
            h_ch1 = st.selectbox("é¸æ“‡ä¸»è¦éŠæˆ²", list(h_opts1.keys()), ), key="home_sel1")
            h_appid1, h_name1 = h_opts1[h_ch1]["appid"], h_opts1[h_ch1]["name"]
        elif home_kw1.strip().isdigit():
            h_appid1, h_name1 = home_kw1.strip(), f"AppID {home_kw1.strip()}"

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
        st.markdown('<h4><span class="dot-red"></span>éŠæˆ²  Bï¼ˆåŒé¡žåž‹æ¯”è¼ƒå°è±¡ï¼‰</h4>', unsafe_allow_html=True) )
        home_pk_on = st.checkbox("âš”ï¸ åŒæ™‚æ¯”è¼ƒç¬¬äºŒæ¬¾éŠæˆ²ï¼ˆé–ˆé–‹å•Ÿé›·é”åœ– PKï¼‰", value=True, key="home_pk_on") 
        h_appid2, h_name2 = None, ""
        if home_pk_on:
            home_kw2 = st.text_input("è¼¸å…¥è¦æ¯”è¼ƒçš„éŠæˆ²åç¨±æˆ– AppID", D", value="è‰¾çˆ¾ç™»æ³•ç’°", key="home_kw2")
            home_games2 = smart_steam_search(home_kw2)
            if home_games2:
                h_opts2 = {g["display"]: g for g in home_games2}
                h_ch2 = st.selectbox("é¸æ“‡æ¯”è¼ƒéŠæˆ²", list(h_opts2.keys()), , key="home_sel2")
                h_appid2, h_name2 = h_opts2[h_ch2]["appid"], h_opts2[h_ch2]["name"]
            elif home_kw2.strip().isdigit():
                h_appid2, h_name2 = home_kw2.strip(), f"AppID {home_kw2.strip()}"

            if h_appid2:
                g2_details = get_game_details(h_appid2)
                if g2_details["genres"]:
                    pills_html2 = "".join([f'<span class="genre-pill">{g}</span>' for g in g2_details["genres"][:4]])
                    st.markdown(pills_html2, unsafe_allow_html=True)
                if g2_details["header_image"]:
                    st.image(g2_details["header_image"], use_container_width=True)
        else:
            st.info("ç›®å‰å·²åˆ‡æ›ç‚ºã€Œå–å–®æ¬¾éŠæˆ²æ·±åº¦é«”æª¢ã€æ¨¡å¼ï¼Œè‹¥æƒ³é€²è¡Œé›™éŠæˆ²æ¯”è¼ƒï¼Œå‹¾é¸ä¸Š¸ä¸Šæ–¹é¸é …å³å¯ã€‚") ")

    st.write("")
    btn_label = f"ðŸš€ é–‹å§‹é«”æª¢ä¸¦æ¯”è¼ƒï¼š{h_name1} vs. {h_name2}" if (home_pk_on and h_appid2) else f"ðŸš€ é–‹å§‹é«”æª¢ï¼š{h_name1}"
    if st.button(btn_label, type="primary", use_container_width=True, key="home_start_btn"):
        if h_appid1:
            load_game_pair(h_appid1, h_name1, h_appid2, h_name2, target_count, churn_mins, use_pk=home_pk_on)
            st.rerun()
        else:
            st.warning("è«‹å…ˆåœ¨å·¦å´è¼¸å…¥æœ‰æ•ˆçš„ Steam éŠæˆ²åç¨±æˆ– æˆ– AppIDã€‚")

    st.divider()
    recs, detected_genres = recommend_same_genre_games(h_appid1, h_name1, top_k=3)
    genre_label = " / ".join(detected_genres[:3]) if detected_genres else "åŒé¡žåž‹ç†±é–€" 
    st.markdown(f"#### ðŸ”¥ ç‚ºã€Š{h_name1 or 'ç›®æ¨™éŠæˆ²'}ã€‹æŽ¨è––¦çš„ã€ŒåŒé¡žåž‹ç«¶å“ã€ä¸€éµæ¯”è¼ƒ") ƒ")
    st.caption(f"ç³»çµ±å·²è‡ªå‹•æ¯”å° Steam å®˜æ––¹éŠæˆ²é¡žåž‹ï¼ˆ**{genre_label}**ï¼‰ï¼Œé»žæ“Šä¸‹æ––¹ä»»ä¸€æ¬¾åŒé¡žå°æ‰‹å³å¯ç›´æŽ¥é€²å…¥é›™éŠæˆ²é›·é”åœ–å°æ¯”ï¼š") ”ï¼š")

    rec_cols = st.columns(3)
    for idx, peer in enumerate(recs):
        with rec_cols[idx]:
            short_a = CATALOG_BY_ID[str(h_appid1)]["short"] if str(h_appid1) in CATALOG_BY_ID else (h_name1[:16] if h_name1 else "éŠæˆ² A") 
            btn_text = f"âš”ï¸ {short_a} vs  {peer['short']}\nï¼ˆåŒå±¬ï¼š{peer['category']}ï¼‰" 
            if st.button(btn_text, use_container_width=True, key=f"rec_same_genre_{idx}_{peer['appid']}"):
                target_a_id = h_appid1 or "2358720"
                target_a_name = h_name1 or "Black Myth: Wukong (é»‘ç¥žè©±ï¼šæ‚Ÿç©º)"
                load_game_pair(target_a_id, target_a_name, peer["appid"], peer["name"], target_count, churn_mins, use_pk=True)
                st.rerun()

    st.write("")
    with st.expander("ðŸ† æŸ¥çœ‹å…¶ä»–ç†±é––€ã€ŒåŒé¡žåž‹ã€å±•è¦½ç¤ºç¯„çµ„ï¼ˆå°„æ“Šï¼ç”Ÿå­˜ï¼é‹å‹•ï¼‰", ¼‰", expanded=False):
        g_col1, g_col2, g_col3 = st.columns(3)
        if g_col1.button("ðŸ”« PUBG vs Apex Legends\nï¼ˆåŒå±¬ï¼šå¤šäººå¤§é€ƒæ®ºå°„æ“Šï¼‰", use_container_width=True,  key="preset_fps"):
            load_game_pair("578080", "PUBG: BATTLEGROUNDS (çµ•åœ°æ±‚ç”Ÿ)", "1172470", "Apex Legends", target_count, churn_mins, use_pk=True)
            st.rerun()
        if g_col2.button("ðŸ¦– å¹»ç¸å¸•é­¯ vs æ––¹èˆŸï¼šç”Ÿå­˜é£›å‡\nï¼ˆåŒå±¬ï¼šé–‹æ”¾ä¸–ç•Œç”Ÿå­˜å»ºé€ ï¼‰", , use_container_width=True, key="preset_surv"):
            load_game_pair("1623730", "Palworld (å¹»ç¸å¸•é­¯)", "2399830", "ARK:  Survival Ascended (æ–¹èˆŸï¼šç”Ÿå­˜é£›å‡)", target_count, churn_mins,  use_pk=True)
            st.rerun()
        if g_col3.button("âš½ NBA 2K25 vs EA SPORTS FC 25\nï¼ˆåŒå±¬ï¼šå¹´åº¦é‹å‹•ç«¶æŠ€æ¨¡æ“¬ï¼‰", use_container_width=True, , key="preset_sport"):
            load_game_pair("2878980", "NBA 2K25", "2669320", "EA SPORTS FC 25", target_count, churn_mins, use_pk=True)
            st.rerun()

# ==========================================
# 7. åˆ†æžçµæžœå„€è¡¨æ¿ï¼ˆ4 å¤§æ ¸å¿ƒåˆ†é ï¼‰ ï¼‰
# ==========================================
else:
    df_reviews = st.session_state["df_reviews"].copy()
    df_reviews["is_churned"] = (~df_reviews["voted_up"].astype(bool)) & (df_reviews["post_review_mins"] <= churn_mins)

    selected_name = st.session_state["selected_name"]
    selected_appid = st.session_state["selected_appid"]
    source_type = st.session_state["source_type"]

    df_absa, kw_hits = run_sentence_absa(df_reviews)
    ppi_df = calculate_ppi(df_reviews, df_absa, prior_strength=float(prior_c))

    total_n = len(df_reviews)
    neg_df = df_reviews[~df_reviews["voted_up"].astype(bool)]
    neg_ratio = (len(neg_df) / total_n) * 100 if total_n > 0 else 0.0
    churn_in_neg = (neg_df["is_churned"].sum() / len(neg_df) * 100) if len(neg_df) > 0 else 0.0
    refund_cnt = len(neg_df[(neg_df["is_churned"]) & (neg_df["playtime_at_review_hrs"] <= 2.0)])

    X_df, y_arr = build_ml_dataset(df_reviews, df_absa)
    unique_classes, counts = np.unique(y_arr, return_counts=True)
    ml_ready = (len(unique_classes) == 2 and counts.min() >= 5 and len(X_df) >= 30)
    lr_pipe, rf_clf, X_te, y_te = None, None, None, None
    if ml_ready:
        X_tr, X_te, y_tr, y_te = train_test_split(X_df, y_arr, test_size=0.25, random_state=42, stratify=y_arr)
        lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))])
        rf_clf = RandomForestClassifier(n_estimators=120, max_depth=5, class_weight="balanced", random_state=42)
        lr_pipe.fit(X_tr, y_tr)
        rf_clf.fit(X_tr, y_tr)

    col_img, col_info = st.columns([1.1, 2.9])
    with col_img:
        header_url = get_game_header_url(selected_appid)
        if header_url:
            st.image(header_url, use_container_width=True)
        else:
            st.info(selected_name)

    with col_info:
        top_r1, top_r2 = st.columns([2.6, 1.0])
        with top_r1:
            st.subheader(f"ðŸ“Š ç›®å‰é«”æª¢éŠæˆ²ï¼š{selected_name}") )
        with top_r2:
            if st.button("ðŸ”„ é‡é¸ï¼æ›´æ›æ¯”è¼ƒéŠæˆ²", ˆ²", use_container_width=True):
                st.session_state["data_ready"] = False
                st.rerun()

        if source_type == "live":
            st.success("âœ… è³‡æ–™ä¾†æºï¼šå·²é€£ç·š Steam å®˜æ––¹å•†åº—ï¼Œå³æ™‚æŠ“å–æœ€æ–°ç¹ï¼ç°¡é«”ä¸­æ–‡è©•è«–å®Œæˆåˆ†æž") æž") 
        elif source_type == "uploaded_csv":
            st.success("âœ… è³‡æ–™ä¾†æºï¼šä½¿ç”¨æœ¬åœ°ä¸Šå‚³çš„è©•è«––è³‡æ–™é›†å®Œæˆåˆ†æž") )
        else:
            st.info("â„¹ï¸ è³‡æ––™ä¾†æºï¼šå·²è‡ªå‹•è¼‰å…¥è©²éŠæˆ²é›¢ç·šæ­·å²åŸºæº–è³‡æ–™é›†ï¼ˆOffline ne Benchmark Snapshotï¼‰ç¢ºä¿å±•è¦½ä¸æ–·ç·š") )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button("ðŸ“¥ ä¸‹è¼‰åŽŸå§‹è©•è«–è³‡æ–™ (.csv)", data=df_reviews.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"steam_data_{selected_appid}.csv", mime="text/csv", use_container_width=True)
        with dl2:
            if not ppi_df.empty:
                md_brief = generate_markdown_brief(selected_name, total_n, neg_ratio, churn_in_neg, refund_cnt, churn_mins, ppi_df)
                st.download_button("ðŸ“„ åŒ¯å‡ºé«”æª¢å ±å‘Š (.md)", data=md_brief.encode("utf-8"),
                                   file_name=f"steam_report_{selected_appid}.md", mime="text/markdown", use_container_width=True)

    if not ppi_df.empty:
        top1 = ppi_df.iloc[0]
        top1_name = top1["ç—›é»žå±¬æ€§"]
        top1_plain = ASPECT_PLAIN_DESC.get(top1_name, "æ ¸å¿ƒéŠæˆ²é«”é©—å•é¡Œ") )
        st.markdown(f"""
        <div class="verdict-box">
            <div class="verdict-title">ðŸš¨ 3 ç§’é«”æª¢çµè«––ï¼šæœ€å®³ã€Š{selected_name}ã€‹çŽ©å®¶é€€å‘çš„é ­è™Ÿæ®ºæ‰‹æ˜¯ã€{top1_name}ã}ã€‘</div>
            <div class="verdict-body">
â€¢ <strong>æ ¸å¿ƒç½æƒ…</strong>ï¼šå¤§é‡çŽ©å®¶åæ˜ ã€Œ<strong>{top1_plain}</strostrong>ã€ï¼Œç³»çµ±ç®—å‡ºå®ƒçš„ä¿®å¾©æ€¥è¿«åº¦é«˜é” ” <strong>{top1['ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)']} / 100  åˆ†</strong>ï¼ˆé€€å‘é¢¨éšªæ˜¯ä¸€èˆ¬çŽ©å®¶çš„ <strong>{top1['æµå¤±å‹ç®—æ¯” ¯” (OR)']}</strong>ï¼‰ã€‚<br>
â€¢ <strong>ç‡Ÿæ”¶è­¦è¨Š</strong>ï¼šæ¯ 10  ä½çµ¦è² è©•çš„çŽ©å®¶è£¡ï¼Œå°±æœ‰ <strong>{churn_in_neg/10:.1f}  ä½</strong>ç½µå®Œå¾Œå¹¾ä¹Žæ²’å†é–‹éŽéŠæˆ²ï¼Œå…¶ä¸­ <strong>{refund_cnt} nt} ä½</strong>æ›´æ˜¯åœ¨å‰›è²· 2 å°æ™‚å…§å°±è¸©åˆ° Steam m ç„¡æ¢ä»¶é€€æ¬¾ç´…ç·šã€‚ 
            </div>
        </div>
        """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">æœ‰æ•ˆåˆ†æžè©•è«–</div><div class="kpi-value"  style="color:#66c0f4;">{total_n:,} å‰‡</div><div class="kpi-desc">å·²è‡ªå‹•éŽæ¿¾é‡è¤‡èˆ‡äº‚ç¢¼</div></div>', , unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">æ•´é«”ä¸æŽ¨è–¦æ¯”ä¾‹</div><div class="kpi-value"  style="color:#ffa15a;">{neg_ratio:.1f}%</div><div class="kpi-desc">å…±æŠ“å‡º {len(neg_df):,} å‰‡è² é¢è©•è«–</div></div>', unsafe_allow_html=True) 
    with k3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">ç½µå®ŒçœŸçš„é€€å‘æ¯”ä¾‹</div><div class="kpi-value"  style="color:#ff4b4b;">{churn_in_neg:.1f}%</div><div class="kpi-desc">ç•™è² è©•å¾Œå¹¾ä¹Žæ²’å†é–‹éŽéŠæˆ²</div></div>', ', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">2 å°æ™‚å…§é€€æ¬¾é«˜é¢¨éšª</div><div class="kpi-value"  style="color:#4ecdc4;">{refund_cnt} äºº</div><div class="kpi-desc">å‰›è²·å°±é€€å‘ï¼Œç›´æŽ¥æå¤±ç‡Ÿæ”¶</div></div>', ', unsafe_allow_html=True)

    st.write("")

    if df_absa.empty or ppi_df.empty:
        st.warning("ç›®å‰æ¨£æœ¬ä¸­æœªåµæ¸¬åˆ°è¶³å¤ çš„éŠæˆ²ç—›é»žé—œéµå­—ï¼Œå»¼Œå»ºè­°èª¿é«˜ã€Œåˆ†æžè©•è«–æ•¸é‡ (N)ã€æˆ–æ›´æ›å…¶ä»–éŠæˆ²ã€‚") €‚")
    else:
        tab_labels = [
            "1ï¸âƒ£ ä¸€çœ¼çœ‹æ‡‚ï¼šæœ€è©²å…ˆä¿®ä»€éº¼", 
            "2ï¸âƒ£ çŽ©å®¶ä»€éº¼æ™‚å€™æ£„å‘", ,
            "3ï¸âƒ£ åŒé¡žåž‹éŠæˆ² PK", ",
            "4ï¸âƒ£ è³‡æ–™ç§‘å­¸èˆ‡çµ±è¨ˆé©—è­‰" 
        ]
        tabs = st.tabs(tab_labels)

        # --- TAB 1: ä¸€çœ¼çœ‹æ‡‚ ---
        with tabs[0]:
            st.markdown("""
            <div class="explain-strip">
                <strong>ðŸ’¡ é–±è®€æŒ‡å¼•ï¼š</strong> å·¦åœ–é¡¯ç¤ºå“ªå€‹å•é¡Œæœ€å®¹æ˜“é€¼èµ°çŽ©å®¶ï¼ˆæ»¿åˆ† 100 åˆ†ï¼‰ï¼›å³åœ–œ–ç›´æŽ¥æŠ“å‡ºé€€å‘çŽ©å®¶æœ€å¸¸æŠ±æ€¨çš„å…·é«”è©žå½™ï¼Œä¸‹æ––¹é™„æœ‰çµ¦éŠæˆ²å…¬å¸çš„ä¿®å¾©é †åºå»ºè­°èˆ‡çŽ©å®¶çœŸå¯¦ç•™è¨€ã€‚ €‚
            </div>
            """, unsafe_allow_html=True)

            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                fig_ppi = px.bar(
                    ppi_df.sort_values("ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)",  ascending=True),
                    x="ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)", y="ç—›é»žå±¬æ€§",  orientation="h",
                    text="ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)",  color="ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)", 
                    color_continuous_scale=["#4ecdc4", "#ffa15a", "#ff4b4b"],
                    template="plotly_dark", title="ä¿®å¾©æ€¥è¿«åº¦æŽ’è¡Œæ¦œï¼ˆåˆ†æ•¸è¶Šé«˜ï¼è¶Šå®³çŽ©å®¶é€€å‘ï¼‰" "
                )
                fig_ppi.update_traces(textposition="outside")
                fig_ppi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                      coloraxis_showscale=False, xaxis_range=[0, 118],
                                      xaxis_title="ç—›é»žè¡æ“ŠæŒ‡æ•¸ (æ»¿åˆ†  100)", yaxis_title="", height=360)
                st.plotly_chart(fig_ppi, use_container_width=True)

            with c_right:
                if kw_hits:
                    kw_df = pd.DataFrame(list(kw_hits.items()), columns=["çŽ©å®¶å¸¸ç½µé—œéµå­—", "é€€å‘è©•è«–«–å‘½ä¸­æ¬¡æ•¸"]).sort_values("é€€å‘è©•è«–å‘½ä¸­æ¬¡æ•¸",  ascending=True).tail(8)
                    max_kw = kw_df["é€€å‘è©•è«–å‘½ä¸­æ¬¡æ•¸"].max() 
                    fig_kw = px.bar(kw_df, x="é€€å‘è©•è«–å‘½ä¸­æ¬¡æ•¸",  y="çŽ©å®¶å¸¸ç½µé—œéµå­—", orientation="h", text="é€€å‘è©•è«–«–å‘½ä¸­æ¬¡æ•¸",
                                    template="plotly_dark", title="é€€å‘çŽ©å®¶æœ€å¸¸æåˆ°çš„ 8 å€‹é—œéµå­—") —")
                    fig_kw.update_traces(marker_color="#66c0f4", textposition="outside")
                    fig_kw.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                         xaxis_range=[0, max_kw * 1.18 if max_kw > 0 else 10],
                                         yaxis_title="", height=360)
                    st.plotly_chart(fig_kw, use_container_width=True)
                else:
                    st.info("ç›®å‰æ¨£æœ¬ä¸­å°šç„¡é«˜é »è² é¢é€€å‘é—œéµå­—çµ±è¨ˆã€‚") ")

            st.markdown("### ðŸ› ï¸ çµ¦éŠæˆ²å…¬å¸çš„ 3 éšŽæ®µä¿®å¾©å»ºè­°") ")
            top1 = ppi_df.iloc[0]
            top2 = ppi_df.iloc[1] if len(ppi_df) > 1 else top1
            low_last = ppi_df.iloc[-1]

            st.markdown(f"""
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; align-items: stretch;">
              <div class="action-card" style="border-top: 4px solid #ff4b4b; box-sizing: border-box;">
                <h4 style="color:#ff6b6b;">ðŸ”´ P0 ç¬¬ä¸€å„ªå…ˆï¼šé¦¬ä¸Šç·Šæ€¥ä¿®å¾©</h4>
                <p><strong>éŽ–å®šå•é¡Œï¼š{top1['ç—›é»žå±¬æ€§']}</strong>ï¼ˆæ€¥è¿«åº¦  {top1['ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)']} åˆ†ï¼‰</p> 
                <p>é‡åˆ°é€™å€‹å•é¡Œçš„çŽ©å®¶ï¼Œä¸­ä½æ•¸åªçŽ©äº† äº† <strong>{top1['è² è©•ä¸­ä½æ•¸æ™‚æ•¸ (hr)']}  å°æ™‚</strong>å°±å¯«è² è©•ï¼Œæœ€å®¹æ˜“å¼•ç™¼å‰›è²·å°±é€€æ¬¾çš„é›ªå´©æ••ˆæ‡‰ï¼Œå»ºè­°ç ”ç™¼åœ˜éšŠç«‹åˆ»å„ªå…ˆæ¶ä¿®ã€‚</p> 
              </div>
              <div class="action-card" style="border-top: 4px solid #ffa15a; box-sizing: border-box;">
                <h4 style="color:#ffa15a;">ðŸŸ  P1 ç¬¬äºŒå„ªå…ˆï¼šè¿‘æœŸç‰ˆæœ¬æ”¹å–„</h4>
                <p><strong>éŽ–å®šå•é¡Œï¼š{top2['ç—›é»žå±¬æ€§']}</strong>ï¼ˆæ€¥è¿«åº¦  {top2['ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)']} åˆ†ï¼‰</p> 
                <p>é€™å€‹å•é¡Œæœƒè®“ <strong>{top2['å¹³æ»‘æµå¤±è½‰åŒ–çŽ‡ ‡ (%)']}%</strong> çš„è² è©•çŽ©å®¶é¸æ“‡é€€å‘ï¼Œä¸»è¦å‚·å®³çŽ©äº†ç´„ ´„ <strong>{top2['è² è©•ä¸­ä½æ•¸æ™‚æ•¸ (hr)']}  å°æ™‚</strong>çš„ä¸­æœŸçŽ©å®¶ï¼Œå»ºè­°åœ¨ä¸‹å€‹å¤§æ”¹ç‰ˆå‰æå‡ºå°ç­–°ç­–ã€‚</p> 
              </div>
              <div class="action-card" style="border-top: 4px solid #4ecdc4; box-sizing: border-box;">
                <h4 style="color:#4ecdc4;">ðŸŸ¢ P2 ç¬¬ä¸‰å„ªå…ˆï¼šå¸¸æ…‹æ…¢æ…¢å¾®èª¿</h4>
                <p><strong>éŽ–å®šå•é¡Œï¼š{low_last['ç—›é»žå±¬æ€§']}</strong>ï¼ˆæ€¥è¿«åº¦  {low_last['ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)']} åˆ†ï¼‰</p> 
                <p>æŠ±æ€¨é€™å¡Šçš„çŽ©å®¶é€šå¸¸å·²çŽ©è¶…éŽ  <strong>{low_last['è² è©•ä¸­ä½æ•¸æ™‚æ•¸ (hr)']} å°æ™‚</strong>ï¼Œå±¬æ–æ–¼é‚Šç½µé‚ŠçŽ©çš„æ ¸å¿ƒéµç²‰ï¼ŒæŽ’é€²å¹³å¸¸ä¾‹è¡Œæ›´æ––°èª¿æ•´å³å¯ï¼Œä¸ç”¨è·Ÿç·Šæ€¥ Bug æ¶äººåŠ›ã€‚</p> /p>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.divider()
            st.markdown("### ðŸ’¬ é€€å‘çŽ©å®¶çœŸå¯¦åŽŸè©±ï¼ˆç´…åº•ç‚ºç³»çµ±è‡ªå‹•æŠ“å‡ºçš„ç—›é»žè©žï¼‰‰")
            sel_asp = st.selectbox("åˆ‡æ›æƒ³çœ‹çš„å•é¡Œåˆ†é¡žï¼š", , ppi_df["ç—›é»žå±¬æ€§"].tolist())
            sub_rev = (
                df_absa[(df_absa["aspect"] == sel_asp) & (df_absa["is_churned_pain"])]
                .sort_values("votes_up", ascending=False).drop_duplicates(subset=["text"]).head(4)
            )
            if sub_rev.empty:
                sub_rev = (
                    df_absa[(df_absa["aspect"] == sel_asp) & (df_absa["is_neg"])]
                    .sort_values("votes_up", ascending=False).drop_duplicates(subset=["text"]).head(4)
                )
            if sub_rev.empty:
                st.info("æ­¤åˆ†é¡žç›®å‰æ²’æœ‰è² é¢ç•™è¨€ç¯„ä¾‹ã€‚") )
            else:
                for _, r_row in sub_rev.iterrows():
                    hl_text = highlight_keywords(r_row["text"][:320], sel_asp)
                    st.markdown(f"""
                    <div class="review-card">
                        <div class="review-meta">{r_row['aspect']} ï½œ ç•¶æ™‚çŽ©äº†ï¼š{r_row['playtime_hrs']} å°æ™‚ ï½œ  éšŽæ®µï¼š{r_row['lifecycle']} ï½œ ðŸ‘ {r_row['votes_up']}  ä½çŽ©å®¶æŒ‰è®šèªåŒ</div> v>
                        <div>{hl_text}</div>
                    </div>""", unsafe_allow_html=True)

        # --- TAB 2: çŽ©å®¶ä»€éº¼æ™‚å€™æ£„å‘ï¼Ÿ --- 
        with tabs[1]:
            st.markdown("""
            <div class="explain-strip">
                <strong>â±ï¸ ç‚ºä»€éº¼è¦çœ‹éŠçŽ©æ™‚æ•¸ï¼Ÿ</strong> Steam eam è¦å®šã€Œè³¼è²· 14 å¤©å…§ä¸”éŠçŽ©æœªæ»¿ 2 2 å°æ™‚ã€å¯ç„¡æ¢ä»¶é€€æ¬¾ã€‚<br> br>
                é€éŽé€™å…©å¼µåœ–œ–ï¼ŒéŠæˆ²å…¬å¸å¯ä»¥ä¸€çœ¼çœ‹å‡ºï¼šå“ªäº›å•é¡Œæœƒå®³çŽ©å®¶<strong>å‰›è²‰›è²·å°±é€€æ¬¾ï¼ˆç´…è‰²ï¼‰</strong>ï¼Œå“ªäº›å•é¡Œå‰‡æ˜¯<strong>è®“è€çŽ©å©å®¶æ…¢æ…¢å¿ƒå¯’ï¼ˆç¶ è‰²ï¼‰</strong>ã€‚
            </div>
            """, unsafe_allow_html=True)

            churned_absa = df_absa[df_absa["is_churned_pain"]].copy()
            e1, e2 = st.columns(2)
            with e1:
                if not churned_absa.empty:
                    lc_group = churned_absa.groupby(["aspect", "lifecycle"]).size().reset_index(name="é€€å‘çŽ©å®¶äººæ•¸") 
                    lc_group = lc_group.rename(columns={"aspect": "å•é¡Œåˆ†é¡ž",  "lifecycle": "é€€å‘éšŽæ®µ"}) 
                    fig_lc = px.bar(
                        lc_group, x="å•é¡Œåˆ†é¡ž", y="é€€å‘çŽ©å®¶äººæ•¸", , color="é€€å‘éšŽæ®µ", barmode="stack", 
                        color_discrete_map={
                            "1. å‰›è²·å°±é€€å‘ (â‰¤2å°æ™‚é€€æ¬¾æœŸ)": : "#ff4b4b",
                            "2. çŽ©æ²’å¹¾å¤©æ£„å‘ (2~20å°æ™‚)": "#ffa15a", ,
                            "3. è€çŽ©å®¶å¿ƒå¯’ (>20å°æ™‚)": "#4ecdc4" "
                        },
                        template="plotly_dark", title="æ¯å€‹å•é¡Œåˆ†åˆ¥å®³ã€Œå“ªå€‹æ™‚æœŸçš„çŽ©å®¶ã€é€€å‘" ‘" 
                    )
                    fig_lc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=370)
                    st.plotly_chart(fig_lc, use_container_width=True)
                else:
                    st.info("ç›®å‰æ¨£æœ¬ä¸­æœªåµæ¸¬åˆ°æ˜Žç¢ºçš„å¯¦è³ªé€€å‘åˆ†å±¤è³‡æ–™ã€‚") ")

            with e2:
                neg_absa_eda = df_absa[df_absa["is_neg"]].copy()
                # éŽæ¿¾æŽ‰éŠçŽ©æ™‚æ•¸ç‚º 0 çš„ç•°å¸¸å€¼ï¼Œé¿å… log_x g_x è»¸ç„¡æ³•ç¹ªè£½æˆ–å ±éŒ¯
                neg_absa_eda = neg_absa_eda[neg_absa_eda["playtime_hrs"] > 0]
                if not neg_absa_eda.empty:
                    neg_absa_eda = neg_absa_eda.rename(columns={"aspect": "å•é¡Œåˆ†é¡ž", "playtime_hrs": "å¯«è² è©•æ™‚çŽ©äº†å¹¾å°æ™‚"}) )
                    fig_box = px.box(
                        neg_absa_eda, x="å¯«è² è©•æ™‚çŽ©äº†å¹¾å°æ™‚",  y="å•é¡Œåˆ†é¡ž", color="å•é¡Œåˆ†é¡ž", ,
                        log_x=True, template="plotly_dark",
                        title="è² è©•çŽ©å®¶éƒ½çŽ©äº†å¤šä¹…æ‰å—ä¸äº†ï¼ˆç´…è™›ç·šï¼2 ¼2 å°æ™‚é€€æ¬¾é–€æª»ï¼‰" "
                    )
                    fig_box.add_vline(x=2.0, line_dash="dash", line_color="#ff4b4b",
                                      annotation_text="Steam 2å°æ™‚é€€æ¬¾ç´…ç·š", annotation_position="top right") 
                    fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                          yaxis_title="", height=370)
                    st.plotly_chart(fig_box, use_container_width=True)
                else:
                    st.info("ç›®å‰æ¨£æœ¬ä¸­ç„¡å¤§æ–¼ 0  å°æ™‚çš„è² è©•éŠçŽ©æ™‚æ•¸ç´€éŒ„ã€‚") )

            daily_df = df_reviews.groupby("date").agg(
                æ¯æ—¥è² è©•ç¸½æ•¸=("voted_up", lambda s:  (~s.astype(bool)).sum()),
                æ¯æ—¥çœŸçš„é€€å‘äººæ•¸=("is_churned", "sum") )
            ).reset_index().sort_values("date")

            if len(daily_df) > 1:
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=daily_df["date"].astype(str), y=daily_df["æ¯æ—¥è² è©•ç¸½æ•¸"], mode="lines+markers",  name="ç•¶å¤©è² è©•ç¸½æ•¸", line=dict(color="#ffa15a", width=3)))
                fig_ts.add_trace(go.Scatter(x=daily_df["date"].astype(str), y=daily_df["æ¯æ—¥çœŸçš„é€€å‘äººæ•¸"], mode="lines+markers", , name="ç½µå®ŒçœŸçš„é€€å‘äººæ•¸", line=dict(color="#ff4b4b", width=3))) 
                fig_ts.update_layout(
                    template="plotly_dark", title="æ¯å¤©çš„è² è©•æ•¸ vs.  çœŸçš„é€€å‘äººæ•¸è®ŠåŒ–è¶¨å‹¢ï¼ˆå¯è§€å¯Ÿå“ªå¤©æ”¹ç‰ˆå‡ºåŒ…ï¼‰", ,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", hovermode="x unified", height=330
                )
                st.plotly_chart(fig_ts, use_container_width=True)

        # --- TAB 3: åŒé¡žåž‹éŠæˆ²å¤§ PK --- -
        with tabs[2]:
            st.markdown("""
            <div class="explain-strip">
                <strong>âš”ï¸ åŒé¡žåž‹ç«¶å“å°æ¯”ï¼š</strong> ng> å°‡å…©æ¬¾åŒé¡žåž‹éŠæˆ²çš„äº”å¤§å¼±é»žç–Šåœ¨åŒä¸€å¼µé›·é”åœ–”åœ–ä¸Šï¼›è¶Šé å¤–åœˆçš„åœ°æ–¹ä»£è¡¨é‚£æ––¹é¢çš„é€€å‘ç½æƒ…è¶Šåš´é‡ï¼Œèƒ½ç›´æŽ¥çœ‹å‡ºç«¶çˆ­å°æ‰‹çš„å¼·é …èˆ‡å¼±ˆ‡å¼±é …ã€‚
            </div>
            """, unsafe_allow_html=True)

            if st.session_state["pk_enabled"] and st.session_state["pk_df"] is not None:
                df_pk = st.session_state["pk_df"].copy()
                df_pk["is_churned"] = (~df_pk["voted_up"].astype(bool)) & (df_pk["post_review_mins"] <= churn_mins)
                pk_name = st.session_state["pk_name"]
                pk_appid = st.session_state["pk_appid"]

                absa_pk, _ = run_sentence_absa(df_pk)
                ppi_pk = calculate_ppi(df_pk, absa_pk, prior_strength=float(prior_c))

                if ppi_pk.empty:
                    st.warning(f"å°ç…§çµ„éŠæˆ²ã€Š{pk_name}ã€‹ç›®å‰æ¨£æœ¬ä¸­ç—›é»žè³‡æ–‡æ–™ä¸è¶³ï¼Œç„¡æ³•ç¹ªè£½é›™éŠæˆ²é›·é”åœ–ï¼Œè«‹å˜—è©¦èª¿é«˜è©•è«–è«–æ•¸é‡æˆ–æ›´æ›ç«¶å“ã€‚") ")
                else:
                    p_img1, p_img2 = st.columns(2)
                    with p_img1:
                        h1 = get_game_header_url(selected_appid)
                        if h1:
                            st.image(h1, caption=f"ðŸ”µ [è—ç·š]  ä¸»é«”æª¢éŠæˆ²ï¼š{selected_name}", use_container_width=True) 
                        else:
                            st.info(f"ðŸ”µ [è—ç·š] {selected_name}") 
                    with p_img2:
                        h2 = get_game_header_url(pk_appid)
                        if h2:
                            st.image(h2, caption=f"ðŸ”´ [ç´…ç·š] å°ç…§çµ„ç«¶å“ï¼š{pk_name}", use_container_width=True) )
                        else:
                            st.info(f"ðŸ”´ [ç´…ç·š] {pk_name}")

                    all_asps = list(ASPECT_KEYWORDS.keys())
                    s1_map = dict(zip(ppi_df["ç—›é»žå±¬æ€§"], ppi_df["ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"])) 
                    s2_map = dict(zip(ppi_pk["ç—›é»žå±¬æ€§"], ppi_pk["ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"])) 
                    v1 = [s1_map.get(a, 0) for a in all_asps]
                    v2 = [s2_map.get(a, 0) for a in all_asps]

                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(r=v1 + [v1[0]], theta=all_asps + [all_asps[0]], fill="toself", name=selected_name, line_color="#66c0f4"))
                    fig_radar.add_trace(go.Scatterpolar(r=v2 + [v2[0]], theta=all_asps + [all_asps[0]], fill="toself", name=pk_name, line_color="#ff4b4b"))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        template="plotly_dark", title="åŒé¡žåž‹ç«¶å“äº”å¤§ç—›é»žé›·é”åœ–å°æ±ºï¼ˆè¶Šé å¤– å¤–åœˆè¶Šåš´é‡ï¼‰", ,
                        paper_bgcolor="rgba(0,0,0,0)", height=480
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

                    # æ–°å¢žé›™éŠæˆ²æ•¸å€¼ä¸¦æŽ’å°ç…§è¡¨ï¼Œè®“å·®ç•°æ›´ä¸€ç›®äº†ç„¶ ¶
                    comp_df = pd.DataFrame({
                        "ç—›é»žç¶­åº¦": all_asps,
                        f"ðŸ”µ {selected_name} (PPI)": v1,
                        f"ðŸ”´ {pk_name} (PPI)": v2,
                        "å·®è· (ä¸»éŠæˆ² - ç«¶å“)": [round(a - b, 1) for a, b in in zip(v1, v2)]
                    })
                    st.dataframe(comp_df, use_container_width=True, hide_index=True)
            else:
                st.info("ç›®å‰ç‚ºå–®æ¬¾éŠæˆ²é«”æª¢æ¨¡å¼ã€‚è«‹é»žæ“Šä¸Šæ–Šæ–¹ã€ŒðŸ”„ é‡é¸ï¼æ›´æ›æ¯”è¼ƒéŠæˆ²ã€æˆ–åœ¨å·¦å´é–‹å•Ÿã€Œâš”ï¸ é–š”ï¸ é–‹å•Ÿé›™éŠæˆ² PK æ¯”è¼ƒã€é¸æ“‡åŒé¡žåž‹å°æ‰‹å³å¯å°æ±ºã€‚") æ±ºã€‚")

        # --- TAB 4: è³‡æ–™ç§‘å­¸èˆ‡çµ±è¨ˆé©—è­‰ ---
        with tabs[3]:
            st.markdown("""
            <div class="explain-strip">
                <strong>ðŸ”¬ è³‡æ–™ç§‘å­¸æ ¸å¿ƒæ–¹æ³•è«–é©—è­‰å°ˆå€ï¼š</strong> å®Œæ•´å‘ˆç¾èƒŒå¾Œçš„çµ±è¨ˆæŽ¨è«–ï¼ˆå‹ç®—æ¯” 95% 5% CI æ£®æž—åœ–ã€å¡æ–¹æª¢å®šã€è²è‘‰æ–‘‰æ–¯å¹³æ»‘ï¼‰ã€ç›£ç£å¼æ©Ÿå™¨å­¸ç¿’æ¨¡åž‹è©•ä¼°ï¼ˆROC-AUCã€XAI XAI ä¿‚æ•¸ï¼‰ä»¥åŠåƒæ•¸æ•æ„Ÿåº¦ç©©å¥æ€§æª¢é©—ï¼ˆKendall's Wï¼‰ã€‚ \
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 1. çµ±è¨ˆæŽ¨è«–ï¼šå‹ç®—æ¯” 95% ä¿¡è³´å€é–é–“æ£®æž—åœ– & è²è‘‰æ–¯å°æ¨£æœ¬å¹³æ»‘") )
            s1, s2 = st.columns(2)
            with s1:
                f_df = ppi_df.sort_values("_or_num", ascending=True).copy()
                fig_forest = go.Figure()
                fig_forest.add_trace(go.Scatter(
                    x=f_df["_or_num"], y=f_df["ç—›é»žå±¬æ€§"], mode="markers",
                    marker=dict(size=12, color=["#ff4b4b" if v > 1.0 else "#4ecdc4" for v in f_df["_or_num"]]),
                    error_x=dict(
                        type="data", symmetric=False,
                        array=(f_df["_ci_high"] - f_df["_or_num"]).clip(lower=0),
                        arrayminus=(f_df["_or_num"] - f_df["_ci_low"]).clip(lower=0),
                        color="#c7d5e0", thickness=2
                    ),
                    hovertemplate="<b>%{y}</b><br>Odds Ratio: %{x:.2f}x<extra></extra>"
                ))
                fig_forest.add_vline(x=1.0, line_dash="dash", line_color="#ffa15a",
                                     annotation_text="OR = 1.0 (ç„¡é¡¯è‘—å½±éŸ¿ç·š)", annotation_position="top right")
                fig_forest.update_layout(
                    xaxis_type="log", template="plotly_dark",
                    title="æµå¤±å‹ç®—æ¯” (Odds Ratio) 95% CI æ£®æž—åœ–œ–ï¼ˆå°æ•¸è»¸ï¼‰", 
                    xaxis_title="Odds Ratio (>1 ä»£è¡¨é¡¯è‘—å¢žåŠ é€€å‘é¢¨éšª)", yaxis_title="", 
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340
                )
                st.plotly_chart(fig_forest, use_container_width=True)

            with s2:
                melt_b = ppi_df.melt(id_vars="ç—›é»žå±¬æ€§", value_vars=["åŽŸå§‹è² è©•çŽ‡ (%)", "å¹³æ»‘è² è©•çŽ‡ (%)"], var_name="ä¼°è¨ˆæ–¹æ³•", value_name="è² è©•çŽ‡ (%)")
                fig_bayes = px.bar(melt_b, x="ç—›é»žå±¬æ€§", y="è² è©•çŽ‡ (%)", color="ä¼°è¨ˆæ–¹æ³•", barmode="group",
                                   color_discrete_map={"åŽŸå§‹è² è©•çŽ‡ (%)": "#6c7a89", "å¹³æ»‘è² è©•çŽ‡ (%)": "#66c0f4"},
                                   template="plotly_dark", title=f"è²è‘‰æ––¯å¹³æ»‘æ ¡æ­£å‰å¾Œå°ç…§ (å…ˆé©—å¼·åº¦ C = {prior_c})") )
                fig_bayes.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                        xaxis_title="", height=340)
                st.plotly_chart(fig_bayes, use_container_width=True)

            show_cols = ["ç—›é»žå±¬æ€§", "æåŠæ¬¡æ•¸", "è² é¢æåŠæ•¸", Šæ•¸", "å¹³æ»‘è² è©•çŽ‡ (%)", "å¹³æ»‘æµå¤±è½‰åŒ–çŽ‡ (%)", "æµå¤±å‹ç®—æ¯” ¯” (OR)", "OR 95% ä¿¡è³´å€é–“", "å¡æ–¹æª¢å®š p-value", "è² è©•ä¸­ä½æ•¸æ™‚æ•¸ •¸ (hr)", "ç—›é»žè¡æ“ŠæŒ‡æ•¸ (PPI)"] 
            st.dataframe(ppi_df[show_cols], use_container_width=True, hide_index=True)

            st.divider()
            st.markdown("#### 2. ç›£ç£å¼æ©Ÿå™¨å­¸ç¿’æ¨¡åž‹è©•ä¼°ï¼ˆROC-AUCï¼‰èˆ‡ç‰¹å¾µå¯è§£é‡‹æ€§ï¼ˆXAIXAIï¼‰")
            if ml_ready:
                lr_prob = lr_pipe.predict_proba(X_te)[:, 1]
                rf_prob = rf_clf.predict_proba(X_te)[:, 1]
                rf_pred = rf_clf.predict(X_te)

                lr_auc = roc_auc_score(y_te, lr_prob)
                rf_auc = roc_auc_score(y_te, rf_prob)
                rf_acc = accuracy_score(y_te, rf_pred)
                rf_f1 = f1_score(y_te, rf_pred, zero_division=0)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Random Forest AUC", f"{rf_auc:.3f}")
                m2.metric("Logistic Regression AUC", f"{lr_auc:.3f}")
                m3.metric("æ¸¬è©¦é›†æº–ç¢ºçŽ‡ (Accuracy)", f"{rf_acc*100:.1f}%")
                m4.metric("æµå¤±é æ¸¬ F1-Score", f"{rf_f1:.3f}") )

                ml_c1, ml_c2 = st.columns([1.0, 1.2])
                with ml_c1:
                    fpr_lr, tpr_lr, _ = roc_curve(y_te, lr_prob)
                    fpr_rf, tpr_rf, _ = roc_curve(y_te, rf_prob)
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr_rf, y=tpr_rf, mode="lines", name=f"Random Forest (AUC={rf_auc:.3f})", line=dict(color="#66c0f4", width=3)))
                    fig_roc.add_trace(go.Scatter(x=fpr_lr, y=tpr_lr, mode="lines", name=f"Logistic Reg (AUC={lr_auc:.3f})", line=dict(color="#4ecdc4", width=2.5)))
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="éš¨æ©ŸåŸºæº–ç·š (0.50)", line=dict(color="#8f98a0", dash="dash")))
                    fig_roc.update_layout(template="plotly_dark", title="æµå¤±é æ¸¬æ¨¡åž‹ ROC-AUC æ›²ç·š", ,
                                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340)
                    st.plotly_chart(fig_roc, use_container_width=True)

                with ml_c2:
                    coefs = lr_pipe.named_steps["clf"].coef_[0]
                    imp_df = pd.DataFrame({
                        "ç‰¹å¾µè®Šæ•¸": X_df.columns,
                        "æ¨™æº–åŒ–é‚è¼¯è¿´æ­¸ä¿‚æ•¸": np.round(coefs, 3), 
                        "å½±éŸ¿æ–¹å‘": ["æ­£å‘æŽ¨å‡é€€å‘é¢¨éšª" if c > 0 else lse "ä¿è­·ç•™å­˜ï¼é™ä½Žæµå¤±" for c in coefs] fs]
                    }).sort_values("æ¨™æº–åŒ–é‚è¼¯è¿´æ­¸ä¿‚æ•¸",  ascending=True)
                    fig_imp = px.bar(
                        imp_df, x="æ¨™æº–åŒ–é‚è¼¯è¿´æ­¸ä¿‚æ•¸",  y="ç‰¹å¾µè®Šæ•¸", orientation="h",
                        color="å½±éŸ¿æ–¹å‘",  color_discrete_map={"æ­£å‘æŽ¨å‡é€€å‘é¢¨éšª": "#ff4b4b", ", "ä¿è­·ç•™å­˜ï¼é™ä½Žæµå¤±": "#4ecdc4"}, "},
                        template="plotly_dark", title="æ¨¡åž‹å¯è§£é‡‹æ€§  (XAI)ï¼šå„ç—›é»žå°é€€å‘çš„çœŸå¯¦é‚Šéš›å½±éŸ¿" ¿"
                    )
                    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)",
                                          yaxis_title="", height=340)
                    st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("ç›®å‰é€™çµ„è³‡æ–™é¡žåˆ¥åˆ†å¸ƒéŽæ–¼åæ–æ–œï¼Œè«‹èª¿æ•´åƒæ•¸æˆ–æ›´æ›éŠæˆ²æª¢è¦–æ¨¡åž‹è©•ä¼°çµæžœã€‚") \")

            st.divider()
            st.markdown("#### 3. ç—›é»žå…±ç¾é—œè¯èˆ‡åƒæ•¸æ•æ„Ÿåº¦é©—è­‰ï¼ˆKendall's W æŽ’åºä¸€è‡´æ€§ï¼‰") ¼‰")
            v1, v2 = st.columns([1.0, 1.2])
            with v1:
                neg_only_co = df_absa[df_absa["is_neg"]]
                if not neg_only_co.empty:
                    piv_co = pd.crosstab(neg_only_co["review_idx"], neg_only_co["aspect"]).clip(upper=1)
                    co_mat = piv_co.T.dot(piv_co)
                    fig_heat = px.imshow(
                        co_mat, text_auto=True, color_continuous_scale="Blues",
                        template="plotly_dark", title="è² é¢ç—›é»žå…±ç¾çŸ©é™£ (Co-occurrence)" "
                    )
                    fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=340)
                    st.plotly_chart(fig_heat, use_container_width=True)

            with v2:
                sens_df, kendall_w = run_sensitivity_kendall_w(df_reviews, prior_strength=float(prior_c))
                if not sens_df.empty:
                    fig_sens = px.line(
                        sens_df, x="é–€æª» Î”T (åˆ†é˜)", y="PPI åˆ†æ•¸",  color="ç—›é»žå±¬æ€§", markers=True,
                        template="plotly_dark",
                        title=f"æ•æ„Ÿåº¦æª¢å®šï¼šä¸åŒ Î”T é– é–€æª»ä¸‹æŽ’åç©©å¥æ€§ (Kendall's W = {kendall_w})" )"
                    )
                    fig_sens.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(23,26,33,0.6)", height=340)
                    st.plotly_chart(fig_sens, use_container_width=True)

