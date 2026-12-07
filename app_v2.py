"""제주 숨은 여행지 찾기 2.0 (JEJU SMART TRAVEL 2.0) — Streamlit 앱

- 기본 추천: 기존 app_test.py와 같은 방식(basic_core.py). 후보·기준이 달라 개인 맞춤 추천과 섞지 않는다.
- 여행 취향 맞춤 추천: 27단원 랜덤포레스트(재학습 없음) 예측 확률 + 35·37단원 추천 규칙(recommend_core.py, v3 파일)
- 활동 선택 추천: 사용자가 고른 활동을 선호 값으로 쓰는 새 기능(검증된 성능이 아님)
추천 알고리즘은 recommend_core.py에만 있다. 이 파일은 입력·화면·API 캐시만 담당한다.
API 인증키는 환경변수(.env) 또는 Streamlit Secrets에서만 읽는다.
"""
from pathlib import Path
from urllib.parse import quote
import datetime as dt
import html
import io
import json
import os
import re
import time

import numpy as np
import pandas as pd
import streamlit as st

import basic_core as bc
import recommend_core as rc

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(os.environ.get("JEJU_DATA_DIR") or APP_DIR)   # 앱 파일 위치(기본: 이 파일과 같은 폴더)
DATA_VERSION = "v3"                                           # 37-2 (7) 어르신·접근성 보완 파일

try:                                                          # 로컬 개발: .env (GitHub에 올리지 않음)
    from dotenv import load_dotenv
    load_dotenv(APP_DIR / ".env")
except ImportError:
    pass

st.set_page_config(page_title="제주 숨은 여행지 찾기 2.0", page_icon="🌴", layout="wide",
                   initial_sidebar_state="collapsed")

CORE_FILES = ["recommend_core.py", "27_활동선호예측_모델.joblib", "35_app_입력정의.json", "35_app_후보쌍.csv",
              "35_app_출발지.csv", "35_app_설정.json", "35-3_app_경로좌표.csv",
              "37_관광지_환경및편의시설_v3.csv", "37_관광지_분류기준_v3.json", "37_상황별_추천설정_v3.json",
              "37-2_상세정보_구조화.csv"]
ACT_ICON = {}                                                    # 이모지는 쓰지 않는다(선 아이콘·글자만)


def svg_icon(body, size=22):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')


ICON = {"pin": '<path d="M12 21s-6-5.3-6-10a6 6 0 0 1 12 0c0 4.7-6 10-6 10z"/><circle cx="12" cy="11" r="2.2"/>',
        "phone": '<path d="M5 4h3l2 5-2.5 1.5a11 11 0 0 0 6 6L15 14l5 2v3a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2z"/>',
        "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>','logo': '<path d="M3 16l5-7 4 5 3-3 6 5"/><path d="M3 20c2 0 2-1 4.5-1s2.5 1 4.5 1 2-1 4.5-1 2.5 1 4.5 1"/>', 'basic': '<circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>', 'ml': '<path d="M4 6h10M4 12h6M4 18h12"/><circle cx="17" cy="6" r="2"/><circle cx="13" cy="12" r="2"/><circle cx="19" cy="18" r="2"/>', 'act': '<path d="M5 21V4"/><path d="M5 4h11l-2 4 2 4H5"/>'}
ACT_DESC = {"자연경관": "숲·오름·폭포 등 경치 감상", "트레킹": "올레길·숲길 걷기", "박물관·테마공원": "박물관·전시·테마파크",
            "해변활동": "해수욕장·해변 산책", "식도락": "전통시장·오일장 구경(맛집·카페는 포함하지 않음)", "레포츠": "골프·카트·체험 레저", "기타": "그 밖의 체험"}
INTENSITY = {"제한 없음": "상관없음", "낮음 (가벼운 산책·관람)": "저강도", "보통 (일반적인 관광)": "저·중강도"}
# 데이터의 활동강도에 '고'가 없어 '높음'은 고를 수 없게 했다(고르면 제한 없음과 같아져 오해를 줌)
LABEL = {"연령대": "연령대", "성별": "성별", "여행목적": "여행 목적", "선택요인": "여행지 선택 기준", "체류구간": "여행 기간",
         "주교통": "교통수단", "인원구간": "여행 인원"}
AMENITY_ATTR = [("화장실", "화장실"), ("주차", "주차"), ("장애인 화장실", "장애인화장실"), ("휴식 공간", "휴식공간"),
                ("휠체어 접근", "휠체어"), ("유모차 이동", "유모차_이동"), ("평탄한 산책로", "평탄산책로"),
                ("엘리베이터", "엘리베이터"), ("수유실", "수유실"), ("주차요금", "주차요금")]


# ─────────────────────────────────────────────────────────────
# 0. 공통 도우미
# ─────────────────────────────────────────────────────────────
def secret(name):
    """환경변수 → Streamlit Secrets 순서. 값은 화면·로그에 쓰지 않는다."""
    v = os.getenv(name, "").strip()
    if v:
        return v
    try:
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:                                         # secrets.toml이 없을 때
        return ""


def esc(v):
    return html.escape("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def known(v):
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    return s if s and s not in ("미확인", "nan", "None") else ""


def show(v, empty="미확인"):
    return known(v) or empty


def won(v):
    return f"{int(round(v)):,}원"


def url_of(v):
    """관광공사 홈페이지 항목(HTML 링크가 섞여 있음) → 첫 http 주소 또는 ''"""
    m = re.search(r"https?://[^\s\"'<>]+", str(v or ""))
    return m.group(0) if m else ""


def missing_files(names, base=BASE_DIR):
    return [n for n in names if not ((APP_DIR / n).exists() if n.endswith(".py") else (base / n).exists())]


def chart_bar(df, x, y, title_x, color=None, height=200, fmt=",.0f", sort=None):
    spec = {"mark": {"type": "bar", "cornerRadiusEnd": 4},
            "encoding": {"x": {"field": x, "type": "quantitative", "title": title_x},
                         "y": {"field": y, "type": "nominal", "title": None, "sort": sort or "-x"},
                         "color": {"value": color or "#0D9488"},
                         "tooltip": [{"field": y, "type": "nominal"}, {"field": x, "type": "quantitative", "format": fmt}]},
            "height": {"step": 38}}                    # 막대 1개당 38px — 막대 수만큼 높이가 늘어 겹치지 않는다
    if color == "by":                                 # 출발지 파랑, 추천지 초록(기존 app_test.py와 같은 색)
        spec["encoding"]["color"] = {"field": "구분", "type": "nominal", "legend": None,
                                     "scale": {"domain": ["출발지", "추천지"], "range": ["#2563EB", "#0D9488"]}}
    st.vega_lite_chart(df, spec, use_container_width=True)
    if color == "by":
        st.caption("파란 막대: 출발지 · 초록 막대: 추천지")


# ─────────────────────────────────────────────────────────────
# 1. 데이터·모델 (앱 시작 시 한 번) — 노트북 캐시(37_cache·37_raw)는 읽지 않는다
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="추천 데이터를 불러오는 중...")
def load_core():
    t0 = time.perf_counter()
    D = rc.rc_load(BASE_DIR, DATA_VERSION)
    if D["version"] != DATA_VERSION:
        raise RuntimeError(f"{DATA_VERSION} 파일을 읽지 못했습니다(읽은 버전 {D['version']})")
    org = pd.read_csv(BASE_DIR / "35_app_출발지.csv", encoding="utf-8-sig", dtype={"hubTatsCd": str})
    spec = json.load(open(BASE_DIR / "35_app_입력정의.json", encoding="utf-8"))
    return {"D": D, "origins": org.set_index("출발관광지"), "spec": spec, "load_s": time.perf_counter() - t0}


@st.cache_resource(show_spinner="선호 예측 모델을 불러오는 중...")
def load_model():
    t0 = time.perf_counter()
    model, spec, classes = rc.rc_model_load(BASE_DIR)
    return {"model": model, "spec": spec, "classes": classes, "load_s": time.perf_counter() - t0}


@st.cache_resource(show_spinner=False)
def load_routes_v2():
    """35-3 경로 좌표 → {(출발관광지, hubTatsCd): {좌표, km, 분, 상태}}"""
    r = pd.read_csv(BASE_DIR / "35-3_app_경로좌표.csv", encoding="utf-8-sig", dtype={"hubTatsCd": str})
    out = {}
    for row in r.itertuples(index=False):
        try:
            coords = json.loads(row.경로좌표) if isinstance(row.경로좌표, str) else []
        except ValueError:
            coords = []
        out[(row.출발관광지, row.hubTatsCd)] = {"좌표": coords, "km": row.경로_km, "분": row.경로_분, "상태": row.API상태}
    return out


@st.cache_resource(show_spinner=False)
def load_basic():
    miss = missing_files(list(bc.FILES.values())[:3])
    if miss:
        return {"missing": miss}
    return {"missing": [], "df": bc.load_candidates(BASE_DIR), "routes": bc.load_routes(BASE_DIR),
            "loc": bc.load_locations(BASE_DIR), "obs": bc.load_observation(BASE_DIR)}


# ─────────────────────────────────────────────────────────────
# 2. API (추천 버튼을 누른 뒤에만 호출) — 짧은 보관 시간, 실패와 '없음'을 구분
# ─────────────────────────────────────────────────────────────
class _ApiFail(Exception):
    """조회 실패 — 캐시에 남기지 않으려고 예외로 돌려보낸다(Streamlit은 예외를 캐시하지 않음)"""


@st.cache_data(ttl=rc.RC_APP_TTL["특보"], show_spinner=False)
def _kma_ok():
    r = rc.rc_kma_get(secret("TOUR_API_KEY"))
    if r["상태"] != "성공":
        raise _ApiFail(r["오류"])
    return r


def kma_cached():
    """기상청 특보 현황(성공 결과만 10분 보관). 실패하면 다음 추천 때 다시 조회한다."""
    try:
        return _kma_ok()
    except _ApiFail as e:
        return {"상태": "실패", "item": None, "조회시각": rc.rc_now().isoformat(timespec="seconds"), "오류": str(e)}


@st.cache_data(ttl=rc.RC_APP_TTL["예보"], show_spinner=False)
def _forecast_ok(coords):
    r = rc.rc_wx_fetch_many(list(coords))
    if not r or r[0]["상태"] != "성공":
        raise _ApiFail(r[0]["오류"] if r else "응답 없음")
    return r


def forecast_many_cached(coords):
    """Open-Meteo 시간별 예보(성공 결과만 30분 보관). 출발지와 후보 관광지 좌표를 한 번의 요청으로 받는다."""
    try:
        return _forecast_ok(coords)
    except _ApiFail as e:
        now = rc.rc_now().isoformat(timespec="seconds")
        return [{"상태": "실패", "hourly": None, "조회시각": now, "오류": str(e)} for _ in coords]


@st.cache_data(ttl=600, show_spinner=False)
def current_weather_cached(lat, lon):
    """기본 추천 화면의 현재 날씨(app_test.py와 같은 항목, 10분 보관)"""
    import requests
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast",
                         params={"latitude": lat, "longitude": lon, "timezone": "Asia/Seoul",
                                 "current": "temperature_2m,precipitation,weather_code,wind_speed_10m"}, timeout=4)
        r.raise_for_status()
        return {**r.json()["current"], "조회시각": rc.rc_now().isoformat(timespec="seconds")}
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def naver_cached(coord_list):
    """네이버 Directions 현재 교통 이동시간(5분 보관, 동시 4건) + 조회시각. 키가 없거나 실패한 건은 None."""
    return {"분": bc.naver_many(list(coord_list), secret("NAVER_CLIENT_ID"), secret("NAVER_CLIENT_SECRET")),
            "조회시각": rc.rc_now().isoformat(timespec="seconds")}


TTL_TRAFFIC = 300                                             # 현재 교통은 5분이 지나면 다시 보여 주지 않는다


def stale_check(res, info=None):
    """저장된 결과를 다시 그릴 때 조회시각·최신성 확인 → ([(이름, 조회 HH:MM)], 현재 교통을 써도 되는지)"""
    out = []
    def old(iso, ttl):
        a = rc.rc_age_s(iso)
        return a is None or a > ttl
    w = res.get("wx") or {}
    if info is not None and w.get("상태") not in (None, "반영 안 함", "직접 선택(가정)") and w.get("조회시각") \
            and old(w["조회시각"], rc.RC_APP_TTL["예보"]):
        out.append(("날씨 예보", w["조회시각"][11:16]))
    k = (info or {}).get("특보") or {}
    if k.get("조회시각") and k.get("상태") not in (None, "조회 안 함") and old(k["조회시각"], rc.RC_APP_TTL["특보"]):
        out.append(("기상특보", k["조회시각"][11:16]))
    live_ok = True
    if res.get("live"):
        if old(res.get("live_at"), TTL_TRAFFIC):
            live_ok = False
            out.append(("교통", (res.get("live_at") or "")[11:16] or "이전"))
    return out, live_ok


def stale_msg(items):
    """오래된 정보 안내(부드러운 말투)"""
    info_ = [f"{n} {t}" for n, t in items if n != "교통"]
    traffic = [t for n, t in items if n == "교통"]
    msg = []
    if info_:
        msg.append(f"{' · '.join(info_)} 기준 정보예요. 시간이 지나 지금과 다를 수 있어요.")
    if traffic:
        msg.append(f"교통 이동시간은 {traffic[0]}에 확인한 것이라 지금과 다를 수 있어요.")
    return " ".join(msg) + " 아래 '최신 정보로 다시 받기'를 눌러 주세요."


def stale_notice(items, key, refresh):
    """'최신 정보로 다시 받기' 버튼은 항상 보여 주고(같은 조건으로 다시 계산), 정보가 오래됐을 때만 안내를 덧붙인다"""
    if items:
        st.info(stale_msg(items))
    if refresh is not None and st.button("최신 정보로 다시 받기", key=key, icon=":material/refresh:", use_container_width=True,
                                         help="같은 조건으로 날씨·기상특보·교통을 다시 확인해요. 아주 최근에 확인한 정보는 잠깐 재사용해요."):
        if refresh():
            st.rerun()


# ─────────────────────────────────────────────────────────────
# 3. 디자인 — 청록 테마 + Pretendard, 넓은 여백·둥근 카드, 모바일 우선(768px 이상에서 넓게)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css");
:root {--jt:#087F8C; --jt-d:#06656F; --jt-l:#E6F4F5; --ink:#0F172A; --sub:#64748B; --line:#E2E8F0; --bg:#F6F9F9;}
html, body, p, li, label, input, textarea, select, button, h1, h2, h3, h4, h5, h6, .stMarkdown, .stCaption {
  font-family: "Pretendard", -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif !important;}
.stApp {background: var(--bg);}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1040px; padding: 3.2rem 1rem 4rem 1rem;}
@media (min-width: 768px) {.block-container {padding: 3.6rem 2rem 4rem 2rem;}}

/* 상단 메뉴 */
.brand, .stMarkdown a.brand, .stMarkdown a.brand:visited, .stMarkdown a.brand:hover {display: flex; align-items: center; gap: 10px;
  padding: 4px 0; text-decoration: none !important; width: fit-content; color: var(--ink) !important;}
.brand > span {text-decoration: none !important;}
.brand .nm > span {display: block; color: var(--ink);}
.brand:hover .logo {background: var(--jt-d);}
.brand .logo {width: 34px; height: 34px; border-radius: 11px; background: var(--jt); color: #fff; display: flex;
              align-items: center; justify-content: center; font-size: 18px;}
.brand .nm {font-size: 17px; font-weight: 800; color: var(--ink); line-height: 1.15; letter-spacing: -.3px;}
.brand .nm small {display: block !important; font-size: 10px; letter-spacing: 2px; color: var(--jt); font-weight: 700;}
.st-key-topnav [role="radiogroup"], .st-key-modepick [role="radiogroup"] {gap: 6px; flex-wrap: wrap;}
.st-key-topnav [role="radiogroup"] {justify-content: flex-end;}
.st-key-topnav label[data-baseweb="radio"], .st-key-modepick label[data-baseweb="radio"] {
  background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: 7px 15px; margin: 0;}
.st-key-topnav label[data-baseweb="radio"] > div:first-child, .st-key-modepick label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-topnav label[data-baseweb="radio"]:has(input:checked), .st-key-modepick label[data-baseweb="radio"]:has(input:checked) {
  background: var(--jt); border-color: var(--jt);}
.st-key-topnav label[data-baseweb="radio"]:has(input:checked) p, .st-key-modepick label[data-baseweb="radio"]:has(input:checked) p {color: #fff;}
.st-key-modepick label[data-baseweb="radio"] {padding: 10px 18px;}
.st-key-modepick label[data-baseweb="radio"] p {font-size: 15px; font-weight: 700;}
@media (max-width: 640px) {.st-key-topnav [role="radiogroup"] {justify-content: flex-start;}
  .st-key-modepick [role="radiogroup"] {flex-direction: column;} .st-key-modepick label[data-baseweb="radio"] {border-radius: 14px;}}

/* 메인 화면 */
.hero2 {position: relative; border-radius: 26px; overflow: hidden; min-height: 400px; margin: 8px 0 26px 0;
        background: linear-gradient(140deg, #0B5D66 0%, #0E9AA7 60%, #7FD1C7 100%); display: flex; align-items: flex-end;}
.hero2 img {position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; color: transparent;}   /* 사진을 못 불러오면 대체 글자 대신 배경색 */
.hero2 .shade {position: absolute; inset: 0;                    /* 밝은 사진(유채꽃)에서도 글자가 읽히도록 왼쪽·아래를 어둡게 */
               background: linear-gradient(90deg, rgba(3,26,30,.78) 0%, rgba(3,26,30,.50) 45%, rgba(3,26,30,.10) 80%),
                           linear-gradient(180deg, rgba(3,26,30,0) 35%, rgba(3,26,30,.70) 100%);}
@media (max-width: 640px) {.hero2 .shade {background: linear-gradient(180deg, rgba(3,26,30,.15) 0%, rgba(3,26,30,.55) 40%, rgba(3,26,30,.88) 100%);}}
.hero2 .txt {position: relative; padding: 28px 22px; color: #fff; text-shadow: 0 2px 14px rgba(0,0,0,.45);}
.hero2 .season:empty {display: none;}
.hero2 .season {display: inline-block; font-size: 13.5px; font-weight: 700; background: rgba(255,255,255,.18);
                border: 1px solid rgba(255,255,255,.35); border-radius: 999px; padding: 5px 12px; text-shadow: none;
                backdrop-filter: blur(4px); -webkit-backdrop-filter: blur(4px);}
.hero2 .eye {font-size: 12px; font-weight: 700; letter-spacing: 2.5px; opacity: .9;}
.hero2 .h {font-size: clamp(29px, 6.4vw, 48px); font-weight: 800; line-height: 1.22; letter-spacing: -.6px; margin: 10px 0 12px 0;}
.hero2 .h em {font-style: normal; color: #A7F3EA;}
.hero2 .d {font-size: 15.5px; line-height: 1.65; opacity: .93; max-width: 560px;}
.hero2 .credit {position: absolute; right: 12px; top: 12px; font-size: 10.5px; color: #fff; background: rgba(0,0,0,.32);
                padding: 3px 9px; border-radius: 999px;}
@media (min-width: 768px) {.hero2 {min-height: 460px;} .hero2 .txt {padding: 46px 48px;}}
.mcard {background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 22px 20px; min-height: 176px; margin-bottom: 10px;}
.mcard .ic {width: 46px; height: 46px; border-radius: 14px; background: var(--jt-l); display: flex; align-items: center;
            justify-content: center; font-size: 23px; margin-bottom: 12px;}
.mcard .t {font-size: 18.5px; font-weight: 800; color: var(--ink); margin-bottom: 6px;}
.mcard .p {font-size: 14.5px; color: var(--sub); line-height: 1.6;}
.mcard .tag {display: inline-block; font-size: 11.5px; font-weight: 700; color: var(--jt); background: var(--jt-l);
             border-radius: 999px; padding: 2px 9px; margin-bottom: 8px;}
.how {display: grid; grid-template-columns: 1fr; gap: 10px; margin: 6px 0 10px 0;}
.how > div {background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 16px 18px; display: flex; gap: 12px;}
.how .n {flex: 0 0 30px; height: 30px; border-radius: 50%; background: var(--jt); color: #fff; font-weight: 800;
         display: flex; align-items: center; justify-content: center;}
.how b {display: block; color: var(--ink); font-size: 15.5px;} .how span {color: var(--sub); font-size: 14px; line-height: 1.55;}
@media (min-width: 768px) {.how {grid-template-columns: repeat(3, 1fr);}}

/* 페이지 머리말·질문 */
.phead {padding: 6px 0 16px 0;}
.phead .eye {font-size: 12px; font-weight: 700; letter-spacing: 2.5px; color: var(--jt);}
.phead .t {font-size: clamp(25px, 5.4vw, 34px); font-weight: 800; color: var(--ink); letter-spacing: -.5px; margin: 6px 0 6px 0; line-height: 1.3;}
.phead .t em {font-style: normal; color: var(--jt);}
.phead .d {font-size: 15px; color: var(--sub); line-height: 1.6;}
.sec {font-size: 21px; font-weight: 800; letter-spacing: -.3px; margin: 30px 0 10px 0; color: var(--ink);}
.q {font-size: 19px; font-weight: 800; color: var(--ink); margin: 14px 0 2px 0; letter-spacing: -.3px;}
.q .b {font-size: 11.5px; font-weight: 700; border-radius: 999px; padding: 2px 8px; margin-left: 6px; vertical-align: 3px;}
.q .req {background: var(--jt-l); color: var(--jt);} .q .opt {background: #F1F5F9; color: var(--sub);}
.qh {font-size: 13.5px; color: var(--sub); margin: 0 0 8px 0; line-height: 1.55;}
.stepper {background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 14px 18px 12px 18px; margin: 4px 0 14px 0;}
.stepper .top {display: flex; justify-content: space-between; font-size: 13.5px; color: var(--sub);}
.stepper .top b {color: var(--jt); font-weight: 800;}
.stepper .bar {height: 7px; background: #E8EEF0; border-radius: 999px; margin: 9px 0 9px 0; overflow: hidden;}
.stepper .bar i {display: block; height: 100%; background: var(--jt); border-radius: 999px;}
.stepper .dots {display: flex; gap: 4px;} .stepper .dots span {flex: 1; text-align: center; font-size: 11.5px; color: #94A3B8;}
.stepper .dots span.on {color: var(--jt); font-weight: 800;} .stepper .dots span.done {color: var(--ink);}
.sumbar {background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 14px 16px; margin: 4px 0 12px 0;
         font-size: 14px; color: var(--sub); line-height: 1.8;}
.sumbar b {color: var(--ink);} .sumbar .pill {display: inline-block; background: #F1F5F9; color: #334155; border-radius: 999px;
         padding: 1px 10px; margin: 2px 4px 2px 0; font-size: 13px;}

/* 위젯 */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {border-radius: 22px;}
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a {border-radius: 14px; min-height: 48px; font-weight: 700;}
.stButton > button[kind="primary"], .stFormSubmitButton > button {background: var(--jt); border-color: var(--jt); color: #fff;}
.stButton > button[kind="primary"]:hover {background: var(--jt-d); border-color: var(--jt-d);}
button[data-testid^="stBaseButton-pills"], button[data-testid^="stBaseButton-segmented_control"] {min-height: 40px; font-size: 15px;}
button[data-testid^="stBaseButton-pills"] {border-radius: 999px; padding: 6px 15px;}
[data-baseweb="select"] > div, .stDateInput input, .stTextInput input, .stNumberInput input, .stTimeInput input {border-radius: 12px;}
[data-testid="stExpander"] details {border-radius: 18px; background: #fff; border: 1px solid var(--line);}
[data-testid="stExpander"] summary p {font-weight: 700; font-size: 15px;}
.st-key-wiznav [data-testid="stHorizontalBlock"] {flex-wrap: nowrap; gap: 10px;}
.st-key-wiznav [data-testid="stColumn"] {min-width: 0; width: auto; flex: 1 1 0;}

/* 날씨 요약 */
.wx {background: linear-gradient(135deg, #E6F4F5, #F3FAFA); border-radius: 20px; padding: 14px 16px; margin: 6px 0 8px 0;}
.wx .hd {font-size: 14px; color: var(--sub); margin-bottom: 8px;} .wx .hd b {color: var(--ink); font-size: 16px;}
.wx .row {display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;}
.wx .it {background: #fff; border-radius: 14px; padding: 9px 12px; font-size: 12.5px; color: var(--sub);}
.wx .it b {display: block; font-size: 16px; color: var(--ink);}
@media (min-width: 768px) {.wx .row {grid-template-columns: repeat(4, 1fr);}}

/* 추천 관광지 카드 */
.card.pcard {background: #fff; border: 1px solid var(--line); border-radius: 24px; overflow: hidden; margin: 14px 0 6px 0;
             display: flex; flex-direction: column; box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 10px 26px rgba(15,23,42,.05);}
.pimg {position: relative; aspect-ratio: 16 / 10; background: #E9F1F2; flex: 0 0 auto;}
.pimg img {position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; color: transparent;}
.pimg.contain img {object-fit: contain;}
.pimg .rank {position: absolute; left: 12px; top: 12px; background: var(--jt); color: #fff; border-radius: 999px;
             padding: 5px 12px; font-weight: 800; font-size: 13px;}
.pimg .credit {position: absolute; right: 8px; bottom: 8px; font-size: 10.5px; background: rgba(0,0,0,.5); color: #fff;
               border-radius: 999px; padding: 2px 8px;}
.pimg .nophoto {position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
                gap: 4px; font-size: 13.5px; color: #475569; background: linear-gradient(135deg, #E6F4F5, #F1F5F9); text-align: center;}
.pimg .nophoto .ic {font-size: 36px;} .pimg .nophoto a {color: var(--jt); font-weight: 700; text-decoration: none;}
.pbody {padding: 16px 18px 18px 18px; min-width: 0; flex: 1;}
.ptag {font-size: 12.5px; color: var(--jt); font-weight: 700;}
.pname {font-size: 22px; font-weight: 800; color: var(--ink); letter-spacing: -.4px; margin: 2px 0 10px 0; line-height: 1.3;}
.chips {display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px;}
.chip {display: inline-flex; align-items: center; gap: 4px; font-size: 13.5px; font-weight: 600; background: #F1F5F9; color: #334155;
       border-radius: 999px; padding: 6px 11px; line-height: 1.3;}
.chip.ok {background: #ECFDF5; color: #047857;} .chip.warn {background: #FFF7E6; color: #B45309;} .chip.no {background: #FEF2F2; color: #B91C1C;}
.pinfo {display: grid; grid-template-columns: 66px 1fr; gap: 6px 10px; font-size: 14px; color: #334155;}
.pinfo .k {color: var(--sub);}
.why {margin-top: 12px; padding: 10px 13px; background: #F8FAFC; border-radius: 14px; font-size: 13.5px; color: #475569; line-height: 1.6;}
.why b {color: var(--ink);} .why ul {margin: 4px 0 0 0; padding-left: 18px;}
.pact {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px;}
.pact a {flex: 1 1 auto; text-align: center; text-decoration: none; border-radius: 13px; padding: 11px 14px; font-weight: 700;
         font-size: 14.5px; border: 1px solid var(--line); color: var(--ink); background: #fff;}
.pact a.map {background: var(--jt); border-color: var(--jt); color: #fff; flex-basis: 100%;}
@media (min-width: 768px) {.card.pcard {flex-direction: row;} .pimg {flex: 0 0 40%; aspect-ratio: auto; min-height: 290px;}
  .pact a.map {flex-basis: auto;}}
.bcard {display: flex; gap: 14px; align-items: center; background: #fff; border: 1px solid var(--line); border-radius: 20px;
        padding: 14px 16px; margin: 8px 0;}
.bcard .rk {flex: 0 0 34px; height: 34px; border-radius: 50%; background: var(--jt); color: #fff; font-weight: 800;
            display: flex; align-items: center; justify-content: center;}
.bcard .bd {flex: 1; min-width: 0;} .bcard .bnm {font-size: 17.5px; font-weight: 800; color: var(--ink);}
.bcard .mt {font-size: 13.5px; color: var(--sub); margin-top: 2px;}
.bcard a {flex: 0 0 auto; font-size: 13.5px; font-weight: 700; color: var(--jt); text-decoration: none; border: 1px solid var(--jt);
          border-radius: 12px; padding: 8px 11px;}
.result-card {background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 20px 22px; margin: 12px 0 14px 0;}
.result-card .rl {font-size: 13px; color: var(--jt); font-weight: 700;}
.result-card .rn {font-size: clamp(22px, 4.6vw, 30px); font-weight: 800; margin: 4px 0; color: var(--ink);}
.note {font-size: 13.5px; color: var(--sub);}
.fb {border-bottom: 1px solid var(--line); padding: 12px 2px; font-size: 14.5px; line-height: 1.6;}
.fb .fbh {margin-bottom: 2px;} .fb .star {color: #F59E0B; margin-left: 6px; letter-spacing: 1px;}
.fb .d {opacity: .6; font-size: 12.5px; margin-left: 8px;}
.foot {font-size: 12px; color: #94A3B8; text-align: center; line-height: 1.7; margin-top: 8px;}
/* 단계별 질문 카드 */
.st-key-wizcard {background: #fff; border-radius: 28px; padding: 24px 18px 20px 18px; margin: 4px 0 14px 0;
                 box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 12px 32px rgba(15,23,42,.06);}
@media (min-width: 768px) {.st-key-wizcard {padding: 34px 38px 28px 38px;}}
.segbar {display: flex; align-items: center; gap: 14px; margin-bottom: 26px;}
.segbar .segs {flex: 1; display: flex; gap: 6px;}
.segbar .segs i {flex: 1; height: 6px; border-radius: 999px; background: #E7ECEC;}
.segbar .segs i.on {background: var(--jt);}
.segbar span {font-size: 15px; color: #475569; font-weight: 600; white-space: nowrap;}
.wq {font-size: clamp(26px, 6.2vw, 34px); font-weight: 800; letter-spacing: -.8px; color: #111827; line-height: 1.28;}
.wd {font-size: 14.5px; color: var(--sub); margin: 8px 0 20px 0; line-height: 1.6;}
.wsub {font-size: 16px; font-weight: 800; color: var(--ink); margin: 16px 0 8px 0;}
.wsub small {font-size: 12.5px; font-weight: 600; color: var(--sub); margin-left: 4px;}
.wline {border-top: 1px solid #EEF2F2; margin: 22px 0 14px 0;}
.wopt {font-size: 14px; font-weight: 700; color: var(--sub); margin-bottom: 8px;}
[class*="st-key-bg2_"] [data-testid="stHorizontalBlock"] {flex-wrap: nowrap; gap: 10px;}
[class*="st-key-bg2_"] [data-testid="stColumn"] {min-width: 0; width: auto; flex: 1 1 0;}
[class*="st-key-bg"] .stButton > button {min-height: 64px; justify-content: flex-start; padding: 12px 18px; border-radius: 18px;
  background: #fff; border: 1px solid #E5E7E1; color: var(--ink); font-weight: 600; font-size: 16px;}
[class*="st-key-bg"] .stButton > button > div {justify-content: flex-start; width: 100%;}
[class*="st-key-bg"] .stButton > button[kind="primary"] {background: var(--jt-l); border-color: var(--jt); color: var(--jt-d);}
[class*="st-key-rc_"] [role="radiogroup"] {display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; width: 100%;}
@media (min-width: 768px) {[class*="st-key-rc_"] [role="radiogroup"] {grid-template-columns: repeat(3, 1fr);}}
[class*="st-key-rc_"] label[data-baseweb="radio"] {background: #fff; border: 1px solid #E5E7E1; border-radius: 18px; padding: 16px 16px;
  margin: 0; align-items: flex-start; min-height: 104px; width: 100%;}
[class*="st-key-rc_"] label[data-baseweb="radio"] > div:first-child {display: none;}
[class*="st-key-rc_"] label[data-baseweb="radio"]:has(input:checked) {background: var(--jt-l); border-color: var(--jt);}
[class*="st-key-rc_"] label[data-baseweb="radio"] p {font-size: 16px; font-weight: 700; color: var(--ink);}
[class*="st-key-rc_"] label[data-baseweb="radio"] [data-testid="stCaptionContainer"] p {font-size: 13.5px; font-weight: 400; color: var(--sub);}
.st-key-wizcard .st-key-wiznav {margin-top: 18px;}
.st-key-wiznav .stButton > button {border-radius: 999px; min-height: 54px; font-size: 16px;}
.sumbar .pill {background: var(--jt-l); color: var(--jt-d);}
.pcard.basic .pbody {padding: 18px 20px;}
.ptag .rkb {display: inline-block; background: var(--jt); color: #fff; border-radius: 999px; padding: 2px 10px; margin-right: 8px;
            font-size: 12.5px; font-weight: 800;}
/* 소개·평가 */
.icard {background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 20px 22px; margin: 10px 0;}
.icard .t {font-size: 18px; font-weight: 800; color: var(--ink); margin-bottom: 8px; letter-spacing: -.3px;}
.icard p, .icard li {font-size: 15px; color: #334155; line-height: 1.75; margin: 0 0 8px 0;}
.icard ul {padding-left: 18px; margin: 0;}
.icard ul.src {list-style: none; padding: 0;}
.icard ul.src li {padding: 10px 0; border-bottom: 1px solid #EEF2F2;}
.icard ul.src li:last-child {border-bottom: 0;}
.icard ul.src b {display: block; color: var(--jt); font-size: 13px;}
.icard ul.src span {display: block; font-size: 13.5px; color: var(--sub);}
.icard .note {font-size: 13px; color: var(--sub); margin-top: 10px;}
.icard .fb:last-child {border-bottom: 0;}
[data-baseweb="tab-list"] {gap: 6px; flex-wrap: wrap;}
button[data-baseweb="tab"] {border-radius: 999px; padding: 6px 16px; background: #fff; border: 1px solid var(--line); height: auto;}
button[data-baseweb="tab"][aria-selected="true"] {background: var(--jt); border-color: var(--jt);}
button[data-baseweb="tab"][aria-selected="true"] p {color: #fff;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display: none;}
.st-key-fbpick [role="radiogroup"] {gap: 6px; flex-wrap: wrap;}
.st-key-fbpick label[data-baseweb="radio"] {background: #fff; border: 1px solid #E5E7E1; border-radius: 999px; padding: 8px 14px; margin: 0;}
.st-key-fbpick label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-fbpick label[data-baseweb="radio"]:has(input:checked) {background: var(--jt-l); border-color: var(--jt);}
.st-key-fbpick label[data-baseweb="radio"]:has(input:checked) p {color: var(--jt-d); font-weight: 700;}
.st-key-fbpick [data-testid="stWidgetLabel"] p {font-size: 16px; font-weight: 800; color: var(--ink);}
/* 세부 다듬기 */
.card.pcard.nophoto .pbody {padding: 18px 20px;}
.pname, .wq, .bcard .bnm, .icard .t {word-break: keep-all; overflow-wrap: anywhere;}
.chip {white-space: normal;}
.pnote {margin-top: 10px; font-size: 13px; color: #92400E; background: #FFF7E6; border-radius: 12px; padding: 8px 12px; line-height: 1.55;}
.wx.compact {display: flex; align-items: center; gap: 12px; padding: 12px 16px;}
.wx.compact .wic {font-size: 24px; line-height: 1;}
.wx.compact b {display: block; font-size: 15.5px; color: var(--ink);}
.wx.compact span {font-size: 13px; color: var(--sub);}
[class*="st-key-bg"] .stButton > button {position: relative;}
[class*="st-key-bg"] .stButton > button:hover {border-color: var(--jt);}
[class*="st-key-bg"] .stButton > button[kind="primary"] {background: var(--jt-l); border-color: var(--jt); color: var(--jt-d);
  font-weight: 800; box-shadow: inset 0 0 0 1.5px var(--jt);}
[class*="st-key-bg"] .stButton > button[kind="primary"]::after {content: "✓"; position: absolute; right: 14px; top: 50%;
  transform: translateY(-50%); width: 22px; height: 22px; border-radius: 50%; background: var(--jt); color: #fff;
  font-size: 13px; font-weight: 800; display: flex; align-items: center; justify-content: center;}
[class*="st-key-rc_"] label[data-baseweb="radio"] {position: relative;}
[class*="st-key-rc_"] label[data-baseweb="radio"]:hover {border-color: var(--jt);}
[class*="st-key-rc_"] label[data-baseweb="radio"]:has(input:checked) {box-shadow: inset 0 0 0 1.5px var(--jt);}
[class*="st-key-rc_"] label[data-baseweb="radio"]:has(input:checked) p {color: var(--jt-d);}
[class*="st-key-rc_"] label[data-baseweb="radio"]:has(input:checked)::after {content: "✓"; position: absolute; right: 12px; top: 12px;
  width: 22px; height: 22px; border-radius: 50%; background: var(--jt); color: #fff; font-size: 13px; font-weight: 800;
  display: flex; align-items: center; justify-content: center;}
button[data-testid="stBaseButton-pillsActive"], button[data-testid="stBaseButton-segmented_controlActive"] {
  background: var(--jt-l) !important; border-color: var(--jt) !important; box-shadow: inset 0 0 0 1px var(--jt);}
button[data-testid="stBaseButton-pillsActive"] p, button[data-testid="stBaseButton-segmented_controlActive"] p {color: var(--jt-d); font-weight: 800;}
.st-key-fbpick label[data-baseweb="radio"]:has(input:checked) {box-shadow: inset 0 0 0 1px var(--jt);}
@media (max-width: 640px) {
  .pname {font-size: 20px;} .wq {font-size: 25px;}
  .pact a {padding: 11px 10px; font-size: 14px;}
  .pinfo {grid-template-columns: 60px 1fr; font-size: 13.5px;}
  .st-key-wizcard {padding: 20px 14px 16px 14px; border-radius: 22px;}
  [class*="st-key-bg"] .stButton > button {padding: 12px 34px 12px 12px; font-size: 15px;}
  [class*="st-key-rc_"] label[data-baseweb="radio"] {padding: 14px 12px; min-height: 96px;}
}
/* 라디오 카드(버전에 따라 구조가 달라도 잡히도록) */
[class*="st-key-rc_"] [role="radiogroup"] > label {background: #fff; border: 1px solid #E5E7E1; border-radius: 18px;
  padding: 16px; margin: 0; align-items: flex-start; min-height: 104px; width: 100%; position: relative;}
[class*="st-key-rc_"] [role="radiogroup"] > label > div:first-child,
.st-key-modepick [role="radiogroup"] > label > div:first-child,
.st-key-topnav [role="radiogroup"] > label > div:first-child,
.st-key-fbpick [role="radiogroup"] > label > div:first-child {display: none;}
[class*="st-key-rc_"] [role="radiogroup"] > label:has(input:checked) {background: var(--jt-l); border-color: var(--jt);
  box-shadow: inset 0 0 0 1.5px var(--jt);}
[class*="st-key-rc_"] [role="radiogroup"] > label:has(input:checked)::after {content: "✓"; position: absolute; right: 12px; top: 12px;
  width: 22px; height: 22px; border-radius: 50%; background: var(--jt); color: #fff; font-size: 13px; font-weight: 800;
  display: flex; align-items: center; justify-content: center;}
[class*="st-key-rc_"] [role="radiogroup"] > label p {font-size: 16px; font-weight: 700; color: var(--ink);}
[class*="st-key-rc_"] [role="radiogroup"] > label:has(input:checked) p {color: var(--jt-d);}
.st-key-modepick [role="radiogroup"] > label, .st-key-topnav [role="radiogroup"] > label, .st-key-fbpick [role="radiogroup"] > label {
  background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: 8px 15px; margin: 0;}
.st-key-modepick [role="radiogroup"] > label:has(input:checked), .st-key-topnav [role="radiogroup"] > label:has(input:checked) {
  background: var(--jt); border-color: var(--jt);}
.st-key-modepick [role="radiogroup"] > label:has(input:checked) p, .st-key-topnav [role="radiogroup"] > label:has(input:checked) p {color: #fff;}
.st-key-fbpick [role="radiogroup"] > label:has(input:checked) {background: var(--jt-l); border-color: var(--jt);}
button[kind="pillsActive"], button[kind="segmented_controlActive"] {background: var(--jt-l) !important; border-color: var(--jt) !important;
  box-shadow: inset 0 0 0 1px var(--jt);}
button[kind="pillsActive"] p, button[kind="segmented_controlActive"] p {color: var(--jt-d); font-weight: 800;}
/* 절제된 스타일: 둥근 모서리·그림자·알약 모양 줄이기 */
.st-key-wizcard {border-radius: 16px; box-shadow: none; border: 1px solid var(--line);}
.st-key-wizcard .wq + .sumbar, .st-key-wizcard .wq + div {margin-top: 12px;}
.hero2 {border-radius: 16px;}
.hero2 .credit, .pimg .credit {border-radius: 4px;}
.hero2 .season {background: none; border: 0; padding: 0; backdrop-filter: none; -webkit-backdrop-filter: none; font-size: 14px; opacity: .92;}
.card.pcard {border-radius: 14px; box-shadow: none;}
.icard, .result-card, .bcard {border-radius: 12px;}
.mcard .ic {color: var(--jt);} .mcard .p, .mcard .t, .wd, .qh, .pinfo, .why li {word-break: keep-all;} .brand .logo svg {display: block;}
.pimg .rank, .ptag .rkb {border-radius: 6px;}
.chips {gap: 0; row-gap: 4px;}
.chip {background: none !important; padding: 0; border-radius: 0; font-size: 14px; font-weight: 600; color: #334155;}
.chip + .chip::before {content: "·"; margin: 0 8px; color: #CBD5E1; font-weight: 400;}
.chip.ok {color: #047857;} .chip.warn {color: #B45309;} .chip.no {color: #B91C1C;}
.why {background: none; padding: 10px 0 0 0; border-top: 1px solid #EEF2F2; border-radius: 0;}
.pnote {border-radius: 8px;}
.pact a {border-radius: 10px;}
.wx, .wx.compact {background: #fff; border: 1px solid var(--line); border-radius: 12px;}
.wx .it {border-radius: 8px; background: #F8FAFC;}
.sumbar {border-radius: 10px; background: #F8FAFC; border: 0;}
.sumbar .pill {background: none !important; color: #334155 !important; padding: 0; margin: 0; border-radius: 0; font-size: 13.5px;}
.sumbar .pill + .pill::before {content: "·"; margin: 0 7px; color: #94A3B8;}
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a, .st-key-wiznav .stButton > button,
[class*="st-key-bg"] .stButton > button {border-radius: 10px;}
[class*="st-key-rc_"] label[data-baseweb="radio"], [class*="st-key-rc_"] [role="radiogroup"] > label {border-radius: 10px;}
button[data-testid^="stBaseButton-pills"], button[kind^="pills"], button[data-testid^="stBaseButton-segmented_control"] {border-radius: 8px;}
[data-testid="stExpander"] details {border-radius: 10px;}
[data-baseweb="select"] > div, .stDateInput input, .stTextInput input, .stNumberInput input, .stTimeInput input {border-radius: 8px;}
.segbar .segs i {border-radius: 2px; height: 4px;}
.st-key-fbpick label[data-baseweb="radio"], .st-key-fbpick [role="radiogroup"] > label {border-radius: 8px;}
/* 상단 메뉴: 알약 → 밑줄 */
.st-key-topnav label[data-baseweb="radio"], .st-key-topnav [role="radiogroup"] > label {background: none !important; border: 0 !important;
  border-radius: 0 !important; padding: 6px 2px !important; margin: 0 0 0 16px !important; border-bottom: 2px solid transparent !important;}
.st-key-topnav label:has(input:checked) {background: none !important; border-bottom-color: var(--jt) !important;}
.st-key-topnav label:has(input:checked) p {color: var(--jt-d) !important; font-weight: 800;}
@media (max-width: 640px) {.st-key-topnav label[data-baseweb="radio"], .st-key-topnav [role="radiogroup"] > label {margin: 0 16px 0 0 !important;}}
/* 추천 방식 선택: 알약 → 붙어 있는 구획 */
.st-key-modepick [role="radiogroup"] {gap: 0 !important; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: #fff; width: fit-content;}
.st-key-modepick label[data-baseweb="radio"], .st-key-modepick [role="radiogroup"] > label {border: 0 !important; border-radius: 0 !important;
  border-right: 1px solid var(--line) !important; margin: 0 !important;}
.st-key-modepick [role="radiogroup"] > label:last-child {border-right: 0 !important;}
@media (max-width: 640px) {.st-key-modepick [role="radiogroup"] {width: 100%;}
  .st-key-modepick label[data-baseweb="radio"], .st-key-modepick [role="radiogroup"] > label {border-right: 0 !important; border-bottom: 1px solid var(--line) !important;}}
/* 소개 탭: 알약 → 밑줄 */
button[data-baseweb="tab"] {background: none !important; border: 0 !important; border-radius: 0 !important; border-bottom: 2px solid transparent !important;
  padding: 8px 2px !important; margin-right: 16px;}
button[data-baseweb="tab"][aria-selected="true"] {border-bottom-color: var(--jt) !important;}
button[data-baseweb="tab"][aria-selected="true"] p {color: var(--jt-d) !important; font-weight: 800;}
/* 홈: 추천 방식 목록 */
.st-key-moderows {background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 4px 16px;}
.st-key-moderows [data-testid="stHorizontalBlock"] {flex-wrap: nowrap; gap: 12px; padding: 12px 0; border-bottom: 1px solid #EEF2F2;}
.st-key-moderows [data-testid="stHorizontalBlock"]:last-child {border-bottom: 0;}
.st-key-moderows [data-testid="stColumn"] {min-width: 0;}
.st-key-moderows [data-testid="stColumn"]:last-child {flex: 0 0 88px; width: 88px;}
.mrow b {display: block; font-size: 16.5px; color: var(--ink);}
.mrow span {display: block; font-size: 13.5px; color: var(--sub); margin-top: 2px; line-height: 1.5;}
/* 홈 카드 높이 맞춤 · 추천 카드 버튼 */
@media (min-width: 768px) {.mcard {min-height: 272px; box-sizing: border-box;}}
.pact a {display: inline-flex; align-items: center; justify-content: center; gap: 7px;}
.pact a svg {flex: 0 0 auto;}
.pact a.sub {background: var(--jt-l); border-color: transparent; color: var(--jt-d);}
.pact a.sub:hover {background: #D5ECEE;}
.pact a.map:hover {background: var(--jt-d); border-color: var(--jt-d);}
@media (min-width: 768px) {.pact a.map {flex: 2 1 auto;} .pact a.sub {flex: 1 1 auto;}}
@media (max-width: 767px) {.pact a.sub {flex: 1 1 0;}}
[class*="st-key-bg3_"] [data-testid="stHorizontalBlock"] {gap: 10px;}
.st-key-modepick {margin-bottom: 4px;}
.st-key-modepick button {min-height: 44px; padding: 8px 18px;}
/* 질문 제목 공통 양식(필수/선택 배지) */
.qlab {display: flex; align-items: center; flex-wrap: wrap; gap: 6px; font-size: 16px; font-weight: 800; color: var(--ink);
       margin: 18px 0 8px 0; letter-spacing: -.2px; line-height: 1.4;}
.qlab .b {font-size: 11.5px; font-weight: 700; border-radius: 4px; padding: 1px 7px; line-height: 1.6;}
.qlab .b.req {background: var(--jt-l); color: var(--jt-d);}
.qlab .b.opt {background: #F1F5F9; color: var(--sub);}
.qlab small {font-size: 12.5px; font-weight: 500; color: var(--sub);}
.qlab + .qh {margin-top: -4px;}
/* 상단 메뉴(Streamlit 머리줄) */
header[data-testid="stHeader"] {background: rgba(246,249,249,.92); backdrop-filter: blur(6px); border-bottom: 1px solid #E8EEEE;}
header[data-testid="stHeader"] a[href] p, header[data-testid="stHeader"] [data-testid="stTopNavLink"] p {font-weight: 600;}
.st-key-topnav {margin-bottom: 6px;}
/* 카드 한 줄 소개 */
.pdesc {font-size: 14px; color: #475569; line-height: 1.6; margin: -2px 0 10px 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}                /* 화면이 좁아도 한 줄 */
/* 5단계: 앞에서 받은 나이대 확인 줄 */
.agefix {display: flex; align-items: baseline; flex-wrap: wrap; gap: 8px; padding: 12px 14px; margin: 2px 0 18px;
  background: #F8FAFA; border: 1px solid var(--line); border-radius: 8px;}
.agefix .k {font-size: 13px; font-weight: 700; color: var(--sub);}
.agefix b {font-size: 16px; color: var(--ink);}
.agefix .s {font-size: 13px; color: var(--sub);}
/* 추천 방식: 한 줄 전환 스위치 */
.st-key-modepick {background: #E9EFEF; border-radius: 12px; padding: 4px; margin: 4px 0 6px; width: 100%;}
.st-key-modepick [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: 4px !important;}
.st-key-modepick [data-testid="stColumn"], .st-key-modepick [data-testid="column"] {min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;}
.st-key-modepick button {background: transparent !important; border: 0 !important; border-radius: 9px !important; box-shadow: none !important;
  min-height: 46px !important; padding: 6px 10px !important; transition: background .15s, box-shadow .15s;}
.st-key-modepick button p {font-size: 15px !important; font-weight: 600 !important; color: #5B6B7A !important; white-space: nowrap;}
.st-key-modepick button [data-testid="stIconMaterial"], .st-key-modepick button span[translate="no"] {color: #8A99A6 !important; font-size: 19px !important;}
.st-key-modepick button:hover {background: rgba(255,255,255,.55) !important;}
.st-key-modepick button:hover p {color: var(--ink) !important;}
.st-key-mode_on button, .st-key-mode_on button:hover {background: #fff !important; box-shadow: 0 1px 2px rgba(15,23,42,.08), 0 2px 8px rgba(15,23,42,.06) !important;}
.st-key-mode_on button p {color: var(--jt-d) !important; font-weight: 800 !important;}
.st-key-mode_on button [data-testid="stIconMaterial"], .st-key-mode_on button span[translate="no"] {color: var(--jt) !important;}
.st-key-modepick button:focus-visible {outline: 2px solid var(--jt) !important; outline-offset: 1px;}
@media (max-width: 640px) {
  .st-key-modepick button {min-height: 52px !important; padding: 4px 2px !important; flex-direction: column; gap: 0 !important;}
  .st-key-modepick button > div {flex-direction: column !important; gap: 2px !important;}
  .st-key-modepick button p {font-size: 12.5px !important; letter-spacing: -.3px;}
  .st-key-modepick button [data-testid="stIconMaterial"], .st-key-modepick button span[translate="no"] {font-size: 18px !important; margin: 0 !important;}}
</style>
""", unsafe_allow_html=True)


def hero(title, desc, label=""):
    """페이지 머리말. title은 HTML 허용(강조는 <em>)"""
    st.markdown(f'<div class="phead">' + (f'<div class="eye">{esc(label)}</div>' if label else "") + f'<div class="t">{title}</div>'
                f'<div class="d">{desc}</div></div>', unsafe_allow_html=True)


def sec(t):
    st.markdown(f'<div class="sec">{esc(t)}</div>', unsafe_allow_html=True)


def qlabel(text, required=True, note=None, hint=None):
    """모든 질문 제목의 공통 양식: 제목 + 필수/선택 배지 + (여러 개 선택 같은 보조 글) + (설명 한 줄)"""
    badge = '<span class="b req">필수</span>' if required else '<span class="b opt">선택</span>'
    st.markdown(f'<div class="qlab">{esc(text)}{badge}' + (f'<small>{esc(note)}</small>' if note else "") + '</div>'
                + (f'<div class="qh">{esc(hint)}</div>' if hint else ""), unsafe_allow_html=True)


def q(text, required=True, hint=None):
    qlabel(text, required=required, hint=hint)


def choice(label, options, key, multi=False, fmt=None, help=None):
    """선택형 버튼(st.pills). 이 기능이 없는 Streamlit 버전이면 라디오·다중 선택으로 대신한다.
    값은 session_state[key]에 있다(기본값을 위젯에 넘기지 않아 단계를 오가도 값이 유지된다)."""
    fmt = fmt or str
    f = getattr(st, "pills", None)
    if f is not None:
        return f(label, options, selection_mode="multi" if multi else "single", key=key, format_func=fmt,
                 help=help, label_visibility="collapsed")
    if multi:
        return st.multiselect(label, options, key=key, format_func=fmt, help=help, label_visibility="collapsed")
    return st.radio(label, options, key=key, format_func=fmt, help=help, horizontal=True, label_visibility="collapsed")


def keep(keys):
    """화면에 그리지 않은 단계의 위젯 값도 지워지지 않도록 다시 넣어 둔다(Streamlit 권장 방식)"""
    for k in keys:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]


HERO_SPOTS = ["산방산유채꽃밭", "외돌개", "신창풍차해안"]   # 공공누리 제1유형(출처표시, 변형 가능) 사진만 메인 배경에 쓴다
# 계절별 메인 사진(앞에서부터 사진이 있는 곳) + 문구. 모두 37-2 상세정보의 공공누리 제1유형 사진
HERO_SEASON = {"봄": (["산방산유채꽃밭", "녹산로유채꽃도로"], "", "봄 제주 · 꽃길을 걷기 좋은 계절"),
               "여름": (["답다니수국밭", "김녕바닷길", "신흥해수욕장"], "", "여름 제주 · 수국과 바다의 계절"),
               "가을": (["아부오름", "군산오름", "천제연폭포"], "", "가을 제주 · 오름을 걷기 좋은 계절"),
               "겨울": (["위미동백나무군락", "산방산유채꽃밭"], "", "겨울 제주 · 동백이 피는 계절")}


def season_of(d):
    return {3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}.get(d.month, "겨울")


@st.cache_data(show_spinner=False)
def hero_photo(spots):
    """메인 배경 사진: 37-2 상세정보의 한국관광공사 사진 중 공공누리 제1유형. 없으면 None(그라데이션 배경)"""
    try:
        d = pd.read_csv(BASE_DIR / "37-2_상세정보_구조화.csv", encoding="utf-8-sig", usecols=["관광지", "사진URL", "사진이용조건"])
    except Exception:
        return None
    for n in spots:                                    # 목록을 인자로 받아야 목록이 바뀌면 캐시도 새로 만든다
        r = d[d["관광지"].eq(n)]
        if len(r) and "제1유형" in str(r["사진이용조건"].iloc[0]) and known(r["사진URL"].iloc[0]):
            return {"이름": n, "url": re.sub(r"^http://", "https://", known(r["사진URL"].iloc[0]))}
    return None


# ─────────────────────────────────────────────────────────────
# 4. 메뉴
# ─────────────────────────────────────────────────────────────
MENU = ["홈", "관광지 추천", "서비스 소개 및 평가"]
MODES = ["기본 추천", "여행 취향 맞춤 추천", "활동 선택 추천"]
st.session_state.setdefault("menu", "홈")
st.session_state.setdefault("rec_mode", MODES[1])


def go(menu, mode=None):
    st.session_state["menu"] = menu
    st.session_state["_goto"] = menu                               # 상단 메뉴 페이지 이동은 본문에서(st.switch_page)
    if mode:
        st.session_state["rec_mode"] = mode


# ─────────────────────────────────────────────────────────────
# 5. 공통 여행 조건 입력 (st.form 안에서 호출 — 버튼을 누를 때만 반영)
# ─────────────────────────────────────────────────────────────
def parse_ages(text):
    """'40, 8, 5' → [40, 8, 5]. 숫자가 아니거나 0~120 밖이면 ValueError."""
    t = (text or "").strip()
    if not t:
        return []
    out = []
    for x in re.split(r"[,\s/]+", t):
        if not x:
            continue
        if not re.fullmatch(r"\d{1,3}", x) or not 0 <= int(x) <= 120:
            raise ValueError(f"나이는 0~120 사이의 숫자로 입력하세요: '{x}'")
        out.append(int(x))
    return out


WX_AUTO = "자동(방문일 예보 + 기상청 특보)"
KM_OPTS = ["제한 없음(분석한 후보 반경 안)", "5km 이내", "10km 이내"]
TMODE_OPTS = ["입력 안 함", "출발 예정 시각", "방문 예정 시각"]
BUDGET_OPTS = ["제한 없음", "무료 관광지만", "일행 전체 입장료", "1인 평균 입장료", "개인별 최대 입장료"]
PET = {"pk": ["미입력", "개", "고양이", "기타"], "psz": ["미입력", "소형", "중형", "대형"],
       "pcg": ["미입력", "준비함", "준비 안 함"], "pfi": ["미입력", "해당 안 함", "해당"]}
# 세부 조건(선택) 기본값 — 이전 화면의 기본값과 같다
COND_DEF = {"origin": "함덕해수욕장", "date": None, "tmode": TMODE_OPTS[0], "time": dt.time(10, 0), "km": KM_OPTS[0],
            "open": False, "unv": True, "resv": False, "comp": [], "uage": "", "cages": "", "ncomp": 0, "int": list(INTENSITY)[0],
            "intreq": False, "amen": [], "amk": "우선 추천", "bud": BUDGET_OPTS[0], "bwon": 30000,
            "pk": "미입력", "pkg": 0.0, "psz": "미입력", "pcg": "미입력", "pfi": "미입력", "wx": WX_AUTO}


def cond_init(p, origins):
    """여행 조건 위젯 값의 처음 값(session_state). 이미 고른 값은 건드리지 않는다."""
    ss, today = st.session_state, rc.rc_today()
    names = sorted(origins.index)
    for k, v in COND_DEF.items():
        if k == "origin":
            v = v if v in names else names[0]
        elif k == "date":
            v = today
        ss.setdefault(p + k, list(v) if isinstance(v, list) else v)
    if not isinstance(ss.get(p + "date"), dt.date) or ss[p + "date"] < today:   # 지난 날짜가 남아 있으면 오늘로
        ss[p + "date"] = today
    for j in range(MAX_COMP + 1):
        ss.setdefault(f"{p}age{j}", None)
    keep([p + k for k in COND_DEF] + [f"{p}age{j}" for j in range(MAX_COMP + 1)])


def cond_get(p):
    """session_state → 여행 조건 dict(build_condition 입력, 이전 화면과 같은 키)"""
    ss = st.session_state
    def g(k):
        v = ss.get(p + k)
        return COND_DEF[k] if v is None else v
    wx = g("wx")
    c = {"origin": g("origin"), "date": g("date") or rc.rc_today(), "time_mode": g("tmode"), "time": g("time"),
         "max_km": g("km"), "open_only": g("open"), "unverified_out": g("unv"), "resv_out": g("resv"),
         "companions": list(g("comp")), "user_age": ages_text(p)[0], "comp_ages": ages_text(p)[1], "intensity": g("int"),
         "int_req": g("intreq"), "amen": list(g("amen")), "amen_kind": g("amk"), "budget": g("bud"), "budget_won": g("bwon"),
         "pet_kind": g("pk"), "pet_kg": g("pkg"), "pet_size": g("psz"), "pet_cage": g("pcg"), "pet_fierce": g("pfi")}
    c["wx_mode"] = "방문일 예보 자동 반영" if wx == WX_AUTO else "날씨 직접 선택"
    c["wx_preset"] = wx.replace("가정: ", "") if wx != WX_AUTO else None
    c["kma"] = True
    return c


def render_where(p, origins):
    """필수: 원래 가려던 관광지와 방문 날짜"""
    today = rc.rc_today()
    a, b = st.columns([1.3, 1])
    with a:
        q("출발지", hint="원래 가려던 관광지나, 지금 계신 곳(숙소·회의장)에서 가까운 관광지를 골라 주세요.")
        st.selectbox("출발 관광지(원래 가려던 곳)", sorted(origins.index), key=p + "origin", label_visibility="collapsed")
    with b:
        q("방문 날짜", hint="방문일 날씨와 운영 여부를 함께 확인해요.")
        st.date_input("방문 예정 날짜", min_value=today, max_value=today + dt.timedelta(days=365), key=p + "date",
                      label_visibility="collapsed")


AGE_OPTS = [None] + list(range(0, 101))
MAX_COMP = 9                                                    # 본인 제외 최대 9명(10명까지 나이별 요금 계산)


def age_fmt(v):
    return "선택 안 함" if v is None else f"{v}세"


def render_ages(p):
    """방문자 1(본인)·방문자 2…의 나이를 목록에서 고른다(입장료 계산·이용 연령 확인에만 사용, 저장 안 함)"""
    ss = st.session_state
    st.markdown("**방문자 나이** <small>(입장료 계산·이용 연령 확인에만 쓰고 저장하지 않아요)</small>", unsafe_allow_html=True)
    band = ss.get("m_n") if p == "m_" else None
    n = st.number_input("함께 가는 사람 수(나 빼고)", min_value=0, max_value=MAX_COMP, step=1, key=p + "ncomp",
                        help="여행 인원과 같게 맞춰 주세요." + (f" 앞에서 고른 여행 인원: {band}" if band else ""))
    for i in range(0, int(n) + 1, 2):                          # 두 명씩 한 줄(모바일에서도 순서 유지)
        row = st.columns(2)
        for j, col in zip(range(i, min(i + 2, int(n) + 1)), row):
            col.selectbox("방문자 1 (나)" if j == 0 else f"방문자 {j + 1}", AGE_OPTS, key=f"{p}age{j}", format_func=age_fmt)
    if int(n) > 0 and any(ss.get(f"{p}age{j}") is None for j in range(int(n) + 1)):
        st.caption("나이를 고르지 않은 사람이 있으면 일행 전체 입장료는 계산하지 않아요.")


def ages_text(p):
    """방문자 나이 → (본인 나이, 동반자 나이) 글자. build_condition은 이전과 같은 글자 입력을 받는다."""
    ss = st.session_state
    if str(ss.get(p + "uage") or "").strip() or str(ss.get(p + "cages") or "").strip():   # 예전 글자 입력(시험용)
        return ss.get(p + "uage") or "", ss.get(p + "cages") or ""
    n = int(ss.get(p + "ncomp") or 0)
    ages = [ss.get(f"{p}age{j}") for j in range(n + 1)]
    me = "" if ages[0] is None else str(ages[0])
    return me, ", ".join(str(a) for a in ages[1:] if a is not None)


def render_details(p, D, header=True):
    """선택: 세부 조건(접어 두고 필요할 때만)"""
    c37 = D["conf37"]
    if header:
        q("더 정확한 추천을 위한 옵션", required=False, hint="고르지 않아도 추천을 받을 수 있어요. 필요한 항목만 펼쳐 보세요.")
    with st.expander("출발 시각과 이동 거리"):
        st.markdown("**시각 기준**")
        choice("시각 기준", TMODE_OPTS, p + "tmode",
               help="출발 시각을 넣으면 출발지별 자동차 이동 시간을 더해 도착 예정 시각으로 운영 여부를 판단합니다.")
        st.time_input("시각(출발 또는 방문 예정)", step=600, key=p + "time")
        st.markdown("**최대 자동차 이동거리**")
        choice("최대 자동차 이동거리", KM_OPTS, p + "km",
               fmt=lambda x: "제한 없음" if x.startswith("제한") else x,
               help="분석에서 정한 후보(출발지 반경 10~15km)를 넘어서 새 관광지를 추가하지 않습니다.")
        st.checkbox("운영 중으로 확인된 곳만 추천", key=p + "open", help="방문 날짜·시각에 운영 여부를 확인하지 못한 곳도 뺍니다.")
        st.checkbox("운영 상태를 확인하지 못한 시설 제외(권장)", key=p + "unv")
        st.checkbox("사전 예약이 필요한 시설 제외", key=p + "resv")
    with st.expander("함께하는 분과 활동 강도"):
        st.markdown("**함께하는 분** (여러 명 선택 가능)")
        choice("함께하는 분", rc.RC_COMPANIONS, p + "comp", multi=True,
               help="어르신을 골라도 활동적인 곳을 무조건 빼지 않습니다. 원하는 활동 강도를 함께 골라 주세요.")
        st.caption("방문자 나이는 " + ("2단계(누구와)" if p == "m_" else "위의 '여행 인원'") + "에서 입력했어요.")
        st.markdown("**얼마나 걷고 움직이실 건가요?**")
        choice("희망 활동 강도", list(INTENSITY), p + "int")
        st.checkbox("활동 강도를 필수 조건으로 적용", key=p + "intreq", help="필수로 하면 활동 강도가 확인되지 않은 곳도 뺍니다(후보가 크게 줄 수 있음).")
    with st.expander("꼭 있었으면 하는 편의시설"):
        opts = [o for o in rc.rc_extra_options(c37) if o != "무료 입장"]   # 무료 입장은 입장료에서 고른다
        choice("원하는 편의시설", opts, p + "amen", multi=True)
        st.markdown("**편의시설 적용 방식**")
        choice("편의시설 적용", ["우선 추천", "반드시 확인된 곳만"], p + "amk",
               help="'반드시'를 고르면 정보가 미확인인 곳은 충족하지 않은 것으로 보고 뺍니다.")
    with st.expander("입장료 예산"):
        choice("예산 설정", BUDGET_OPTS, p + "bud")
        st.number_input("예산 금액(원)", min_value=0, max_value=1_000_000, step=1000, key=p + "bwon")
        st.caption("예산을 쓰려면 위 '함께하는 분' 칸의 방문자 나이를 모두 골라 주세요. 일행 전체 기준으로 입장료를 계산해요.")
    with st.expander("반려동물과 함께라면"):
        st.caption("'함께하는 분'에 반려동물을 고른 경우에만 사용합니다.")
        st.markdown("**종류**")
        choice("종류", PET["pk"], p + "pk")
        st.number_input("몸무게(kg, 0이면 미입력)", min_value=0.0, max_value=100.0, step=0.5, key=p + "pkg")
        st.markdown("**크기**")
        choice("크기", PET["psz"], p + "psz")
        st.markdown("**이동장(케이지) 준비**")
        choice("이동장(케이지) 준비", PET["pcg"], p + "pcg")
        st.markdown("**맹견 해당 여부**")
        choice("맹견 해당 여부", PET["pfi"], p + "pfi")
    with st.expander("다른 날씨 가정하기"):
        st.selectbox("날씨", [WX_AUTO] + [f"가정: {k}" for k in rc.RC_WX_PRESETS], key=p + "wx",
                     help="16일보다 먼 날짜는 예보가 없어 '날씨 미확인'으로 둡니다. 그런 날 비가 오면 어디로 갈지 미리 보고 싶을 때 날씨를 가정해 보세요.")


def build_condition(c, D, origins, party_band=None, model_age=None):
    """화면 입력 → rc_recommend 인자 + 날씨·특보 조회. 입력 오류는 ValueError(한국어)."""
    errs = []
    try:
        cages = parse_ages(c["comp_ages"])
    except ValueError as e:
        errs.append(str(e)); cages = []
    ua_txt = (c["user_age"] or "").strip()
    ua = None
    if ua_txt:
        if re.fullmatch(r"\d{1,3}", ua_txt) and 0 <= int(ua_txt) <= 120:
            ua = int(ua_txt)
        else:
            errs.append(f"본인 나이는 0~120 사이의 숫자로 입력하세요: '{ua_txt}'")
    if c["budget"] in ("일행 전체 입장료", "1인 평균 입장료", "개인별 최대 입장료") and ua is None:
        errs.append("예산을 쓰려면 '방문자 나이'에서 내 나이를 골라 주세요. 나이에 따라 입장료가 달라져요.")
    n_people = 1 + len(cages)
    if party_band and c["budget"] in ("일행 전체 입장료", "1인 평균 입장료", "개인별 최대 입장료"):
        msg = rc.rc_party_check(party_band, n_people)     # 예산을 쓰면 인원 불일치를 반드시 막는다
        if msg:
            errs.append(msg + " — 예산을 쓰려면 여행 인원과 동반자 나이 수를 맞춰 주세요.")
    if errs:
        raise ValueError(" / ".join(errs))
    timings = {}
    kw = dict(origin=c["origin"], visit_date=c["date"], companions=list(c["companions"]),
              intensity=INTENSITY[c["intensity"]], intensity_required=bool(c["int_req"]) and INTENSITY[c["intensity"]] != "상관없음",
              user_age=ua if ua is not None else model_age, companion_ages=cages if (cages or ua is not None) else None,
              max_km={"5km 이내": 5, "10km 이내": 10}.get(c["max_km"]), party_band=party_band,
              open_unknown="제외" if c["open_only"] else "안내", reservation="제외" if c["resv_out"] else "안내",
              ops={"unverified": "제외" if c["unverified_out"] else "안내", "unknown": "제외"})
    if c["time_mode"] == "출발 예정 시각":
        kw["depart_time"] = c["time"]
    elif c["time_mode"] == "방문 예정 시각":
        kw["visit_time"] = c["time"]
    kind = "필수" if c["amen_kind"] == "반드시 확인된 곳만" else "선호"
    kw["extra"] = {a: kind for a in c["amen"]} or None
    won_ = float(c["budget_won"])
    kw["free_only"] = c["budget"] == "무료 관광지만"
    kw["budget_total"] = won_ if c["budget"] == "일행 전체 입장료" else None
    kw["budget_per_person"] = won_ if c["budget"] == "1인 평균 입장료" else None
    kw["budget_max_person"] = won_ if c["budget"] == "개인별 최대 입장료" else None
    if "반려동물" in kw["companions"]:
        pet = {"종류": None if c["pet_kind"] == "미입력" else c["pet_kind"],
               "무게kg": float(c["pet_kg"]) if c["pet_kg"] and c["pet_kg"] > 0 else None,
               "크기": None if c["pet_size"] == "미입력" else c["pet_size"],
               "이동장": {"준비함": True, "준비 안 함": False}.get(c["pet_cage"]),
               "맹견": {"해당": True, "해당 안 함": False}.get(c["pet_fierce"])}
        kw["pet"] = pet
    # 날씨: 예보 자동(출발지·후보 관광지 좌표) / 직접 선택(가정, 모든 곳 같은 날씨) / 반영 안 함(미확인)
    wxv = {"상태": "반영 안 함", "요약": None, "상황": None, "관광지": {}}
    if c["wx_mode"] == "방문일 예보 자동 반영":
        o = origins.loc[c["origin"]]
        cand = D["pairs"].loc[D["pairs"]["출발관광지"].eq(c["origin"]), ["hubTatsCd", "mapY", "mapX"]].drop_duplicates("hubTatsCd")
        coords = tuple([(round(float(o["mapY"]), 4), round(float(o["mapX"]), 4))] +
                       [(round(float(y), 4), round(float(x), 4)) for y, x in zip(cand["mapY"], cand["mapX"])])
        t0 = time.perf_counter()
        in_range = rc.rc_today() <= c["date"] < rc.rc_today() + dt.timedelta(days=rc.RC_WX_MAX_DAYS)
        many = forecast_many_cached(coords) if in_range else [None] * len(coords)
        timings[f"날씨 예보 조회(출발지 + 후보 {len(cand)}곳, 1회 요청)"] = time.perf_counter() - t0
        fetched = many[0]
        wxv = {**rc.rc_wx_for_visit(fetched, c["date"]), "조회시각": (fetched or {}).get("조회시각", ""), "관광지": {}}
        poi_sits = {}
        for code, f in zip(cand["hubTatsCd"], many[1:]):
            v = rc.rc_wx_for_visit(f, c["date"])
            poi_sits[code] = v["상황"]
            if v["요약"]:
                wxv["관광지"][code] = v["요약"]
        kw["situations"] = wxv["상황"]
        kw["wx_source"] = "Open-Meteo 예보(출발지·관광지 좌표)"
        kw["poi_situations"] = poi_sits
        if fetched and fetched.get("상태") == "성공":
            kw["wx_fetched_at"], kw["wx_max_age"] = fetched["조회시각"], rc.RC_APP_TTL["예보"]
    elif c["wx_mode"] == "날씨 직접 선택":
        kw["situations"] = rc.rc_wx_classify(rc.RC_WX_PRESETS[c["wx_preset"]])
        kw["wx_source"] = f"직접 선택(가정: {c['wx_preset']})"
        wxv = {"상태": "직접 선택(가정)", "요약": None, "상황": kw["situations"], "관광지": {}}
    else:
        kw["situations"] = None
    if c["kma"]:
        t0 = time.perf_counter()
        kw["kma_result"] = kma_cached()
        kw["kma_max_age"] = rc.RC_APP_TTL["특보"]
        timings["기상특보 조회"] = time.perf_counter() - t0
    return kw, wxv, timings, n_people


# ─────────────────────────────────────────────────────────────
# 6. 추천 결과 화면 (여행 취향 맞춤·활동 선택 공통)
# ─────────────────────────────────────────────────────────────
def reasons(row, poi, info, kind, sel_acts, proba, classes):
    """실제 점수와 '확인된' 조건만으로 쓴 추천 이유"""
    out = []
    if pd.notna(row.get("출발_수요")) and row.get("출발_수요", 0) > 0 and pd.notna(row.get("월평균_도착수")):
        ratio = row["월평균_도착수"] / row["출발_수요"]
        if ratio < 1:
            out.append(f"원래 가려던 곳보다 월평균 관광객 도착 수가 {demand_short(ratio).replace('적음', '적어요')}")
    acts = [a for a in [row.get("주활동"), row.get("보조활동")] if isinstance(a, str)]
    if kind == "ml" and proba is not None:
        pr = dict(zip(classes, proba))
        best = max(acts, key=lambda a: pr.get(a, 0)) if acts else None
        if best and pr.get(best, 0) >= sorted(pr.values())[-3]:
            out.append(f"내 여행 스타일로 예측한 선호 활동('{best}')과 맞아요")
    if kind == "act":
        hit = [a for a in acts if a in sel_acts]
        if hit:
            out.append(f"직접 고른 활동 '{'·'.join(hit)}'에 해당")
    wlab = str(row.get("적용날씨_관광지") or "")
    if row.get("날씨우선") == 1 and wlab and wlab not in ("맑음·특이 없음", "날씨 미확인"):
        io = known(poi.get("실내외"))
        out.append(f"{wlab} 예보에서 우선 추천 대상" + (f"({io})" if io else ""))
    met = []
    for cnd in info["조건"]:
        if cnd["종류"] in ("선호", "필수"):
            v = poi.get(cnd["속성"])
            if known(v) and v in cnd["허용"]:
                met.append(f"{cnd['속성'].replace('_', ' ')} {v}")
    if met:
        out.append("확인된 조건: " + ", ".join(dict.fromkeys(met)))
    if row.get("운영판정") == "운영" and info["시각기준"] != "시각 미입력":
        out.append("방문 시각에 운영 중으로 확인")
    return out or [f"출발지에서 자동차로 {row['자동차거리_km']:.1f}km로 가까움"]


NO_INFO = "정보 없음 · 방문 전 확인"


def demand_short(ratio):
    """출발지 대비 월평균 도착 수 → '약 92% 적음' 같은 짧은 표현"""
    if ratio is None or not np.isfinite(ratio):
        return ""
    d = (1 - float(ratio)) * 100
    if d >= 99.5:
        return "99% 넘게 적음"
    if d >= 0.5:
        return f"약 {d:.0f}% 적음"
    if d > -0.5:
        return "비슷함"
    return f"약 {-d:.0f}% 많음"


def short(t, n=48):
    t = re.sub(r"\s+", " ", str(t)).strip()
    return t[:n] + ("…" if len(t) > n else "")


def fee_text(row):
    """입장료: 무료 → 일행 예상 금액 → 성인 요금 → 원문 → 정보 없음 (모르는 금액을 무료로 보지 않는다)"""
    if row.get("무료입장") == "무료":
        return "무료"
    if pd.notna(row.get("예상입장료")) and row.get("예상입장료") is not None:
        return f"일행 {won(row['예상입장료'])} · {row['요금상태']}"
    adult = row.get("요금_성인")
    if pd.notna(adult) and adult:
        return f"성인 {won(adult)}"
    raw = known(row.get("입장료_원문"))
    return f"{short(raw)} · 방문 전 확인" if raw else NO_INFO


def hours_text(row, timed=True):
    """운영시간: 원문 + 판정. 원문이 없으면 '정보 없음'(같은 말을 두 번 쓰지 않는다)"""
    raw = known(row.get("운영시간_원문"))
    judge = row.get("운영판정")
    if not raw:
        return NO_INFO
    if judge == "운영":
        j = " (방문일 휴무 아님)" if not timed else " (운영 중)"
    elif judge == "미확인":
        j = " · 방문 전 확인"
    else:
        j = ""
    return short(raw, 60) + j


def info_missing(row):
    return NO_INFO in (fee_text(row), hours_text(row)) or row.get("운영판정") == "미확인"


def contact_html(row):
    """전화·홈페이지(있는 것만)와 네이버 지도 확인 링크(항상)"""
    from urllib.parse import quote
    out = []
    tel = known(row.get("전화번호"))
    if tel:
        num = re.sub(r"[^0-9+]", "", tel.split(",")[0].split("/")[0])
        out.append(f'<a href="tel:{esc(num)}">{esc(short(tel, 20))}</a>' if num else esc(short(tel, 20)))
    home = url_of(row.get("홈페이지"))
    if home:
        out.append(f'<a href="{esc(home)}" target="_blank" rel="noopener">홈페이지 ↗</a>')
    out.append(f'<a href="{naver_url(row["hubTatsNm"])}" target="_blank" rel="noopener">네이버 지도 ↗</a>')
    return " · ".join(out)


def last_entry(row):
    try:
        rules = json.loads(row.get("운영시간_규칙") or "[]")
    except ValueError:
        rules = []
    v = sorted({r["입장마감"] for r in rules if r.get("입장마감")})
    return ", ".join(v) if v else "미확인"


def weather_text(row, sm):
    """카드에 쓰는 그 관광지의 방문일 날씨"""
    lab = str(row.get("적용날씨_관광지") or "날씨 미확인")
    if sm:
        return (f"{lab} · 비 최대 {sm['최대시간강수_mm']:.1f}mm/h · 바람 {sm['최대풍속_ms']:.1f}m/s · "
                f"체감 최고 {sm['체감최고_C'][0]:.0f}°C")
    return lab + ("" if row.get("날씨근거") != "출발지 예보" or lab == "날씨 미확인" else " (출발지 기준)")


def naver_query(name):
    """네이버 지도 검색어: '런닝맨/제주점' → '런닝맨 제주점'(이름에 제주가 없을 때만 앞에 '제주')"""
    n = re.sub(r"\s+", " ", re.sub(r"[/·]", " ", str(name))).strip()
    return n if "제주" in n else f"제주 {n}"


def naver_url(name):
    """네이버 지도 검색 링크. '/'·'&'도 모두 인코딩해야 검색어가 잘리지 않는다."""
    return f"https://map.naver.com/p/search/{quote(naver_query(name), safe='')}"


def op_chip(row, timed=True):
    """운영 여부 배지: (글자, 색 구분)"""
    j = row.get("운영판정")
    if j == "운영":
        return ("운영 중" if timed else "방문일 운영"), "ok"
    if j == "미확인":
        return "운영 여부 확인 필요", "warn"
    if isinstance(j, str) and j and j != "판단 안 함":
        return j, "no"
    return "운영 정보 확인 필요", "warn"


def fee_chip(row):
    """입장권 가격 배지(모르는 금액을 무료로 쓰지 않는다)"""
    if row.get("무료입장") == "무료":
        return "무료 입장"
    if pd.notna(row.get("예상입장료")) and row.get("예상입장료") is not None:
        return f"일행 {won(row['예상입장료'])}"
    adult = row.get("요금_성인")
    if pd.notna(adult) and adult:
        return f"성인 {won(adult)}"
    return "입장료 확인 필요"


def photo_html(row, rank):
    """한국관광공사 사진 + 출처·공공누리 유형 표시. 제3유형(변경금지)은 잘라 내지 않고 원본 비율로 보여 준다."""
    img = re.sub(r"^http://", "https://", known(row.get("사진URL")) or known(row.get("사진URL_작은")))
    lic = known(row.get("사진이용조건"))
    rk = f'<span class="rank">{int(rank)}위</span>'
    if not img:                                               # 사진이 없으면 빈 사진 칸을 두지 않는다(간결한 카드)
        return ""
    kind = "제1유형" if "제1유형" in lic else ("제3유형" if "제3유형" in lic else "")
    credit = "사진 한국관광공사" + (f" · 공공누리 {kind}" if kind else "")
    cls = "pimg" if kind == "제1유형" else "pimg contain"
    return (f'<div class="{cls}"><img src="{esc(img)}" alt="{esc(row["hubTatsNm"])} 사진" loading="lazy" decoding="async">'
            f'{rk}<span class="credit">{esc(credit)}</span></div>')


def fee_detail(row):
    """카드 '입장료' 줄: 배지에 없는 정보가 있을 때만(무료·성인 요금은 배지로 충분)"""
    if row.get("무료입장") == "무료":
        return None
    if pd.notna(row.get("예상입장료")) and row.get("예상입장료") is not None:
        return f"일행 기준 · {row['요금상태']}"
    adult = row.get("요금_성인")
    if pd.notna(adult) and adult:
        return None
    raw = known(row.get("입장료_원문"))
    return short(raw) if raw else None


def first_sentence(text):
    """관광공사 소개글의 첫 문장(소개가 없거나 글자가 아니면 빈 글자)"""
    t = re.sub(r"\s+", " ", known(text) or "").strip()
    if not re.search(r"[가-힣]", t):
        return ""
    m = re.search(r"^(.+?[다요]\.)(\s|$)", t)
    return m.group(1) if m else t


@st.cache_data(show_spinner=False)
def short_intro_map(path):
    """관광지별 한 줄 소개(37-2 소개글을 줄인 것, 파일 37-2_한줄소개.csv). 파일이 없으면 빈 사전"""
    try:
        d = pd.read_csv(path, encoding="utf-8-sig")
        return {str(a).strip(): str(b).strip() for a, b in zip(d["관광지"], d["한줄소개"]) if known(b)}
    except Exception:
        return {}


def card_intro(row):
    """카드 한 줄 소개: 줄인 소개가 있으면 그것, 없으면 원문 첫 문장을 잘라서"""
    s = short_intro_map(str(BASE_DIR / "37-2_한줄소개.csv")).get(str(row.get("hubTatsNm", "")).strip())
    return s or one_line(row.get("소개"))


def one_line(text, limit=46):
    """카드 한 줄 소개: 첫 문장, 길면 낱말 경계에서 자르고 '…'"""
    first = first_sentence(text)
    if len(first) <= limit:
        return first
    cut = first[:limit]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > limit // 2 else cut).rstrip(" ,·&") + "…"


def card_html(row, poi, why, live=None, timed=True, wx=None):
    """추천 관광지 카드: 사진·이름·이동거리·이동시간·운영 여부·입장권 가격 중심. 점수는 아래 '추천 근거'에서 보여 준다.
    사진이 없으면 사진 칸 없이 전체 너비 카드. 운영 여부·입장료를 모르면 안내를 카드에 한 번만 쓴다."""
    acts = " · ".join(a for a in [row.get("주활동"), row.get("보조활동")] if isinstance(a, str))
    io = known(poi.get("실내외"))
    tag = esc(acts) + (f" · {esc(io)}" if io else "")
    t = f"약 {row['자동차시간_분']:.0f}분"
    if live is not None:
        t += f" (현재 교통 약 {live:.0f}분)"
    op, cls = op_chip(row, timed)
    fee = fee_chip(row)
    fee_cls = " warn" if fee == "입장료 확인 필요" else ""
    chips = (f'<span class="chip">자동차 {row["자동차거리_km"]:.1f}km · {esc(t)}</span>'
             f'<span class="chip {cls}">{esc(op)}</span><span class="chip{fee_cls}">{esc(fee)}</span>')
    facts = []
    raw_h = known(row.get("운영시간_원문"))
    if raw_h:
        facts.append(("운영시간", short(raw_h, 60)))
    fd = fee_detail(row)
    if fd:
        facts.append(("입장료", fd))
    if isinstance(row.get("도착예정"), str):
        facts.append(("도착 예정", row["도착예정"]))
    facts.append(("날씨", weather_text(row, wx)))
    fx = "".join(f'<div class="k">{esc(k)}</div><div>{esc(v)}</div>' for k, v in facts)
    unknown = [x for x, bad in [("운영 여부", cls == "warn"), ("입장료", bool(fee_cls))] if bad]
    how = "지도·전화" if known(row.get("전화번호")) else ("지도·홈페이지" if url_of(row.get("홈페이지")) else "네이버 지도")
    note = (f'<div class="pnote">{"·".join(unknown)}는 확인되지 않았어요. 방문 전 아래 {how}로 확인해 주세요.</div>'
            if unknown else "")
    li = "".join(f"<li>{esc(w)}</li>" for w in why)
    acts_html = [f'<a class="map" href="{naver_url(row["hubTatsNm"])}" target="_blank" rel="noopener">{svg_icon(ICON["pin"], 18)}네이버 지도에서 보기</a>']
    tel = known(row.get("전화번호"))
    if tel:
        num = re.sub(r"[^0-9+]", "", tel.split(",")[0].split("/")[0])
        if num:
            acts_html.append(f'<a class="sub" href="tel:{esc(num)}">{svg_icon(ICON["phone"], 17)}전화하기</a>')
    home = url_of(row.get("홈페이지"))
    if home:
        acts_html.append(f'<a class="sub" href="{esc(home)}" target="_blank" rel="noopener">{svg_icon(ICON["globe"], 17)}홈페이지</a>')
    photo = photo_html(row, row["추천순위"])
    rkb = "" if photo else f'<span class="rkb">{int(row["추천순위"])}위</span>'
    return (f'<div class="card pcard{"" if photo else " nophoto"}">{photo}<div class="pbody">'
            f'<div class="ptag">{rkb}{tag}</div><div class="pname">{esc(row["hubTatsNm"])}</div>'
            f'<div class="chips">{chips}</div>'
            + (f'<div class="pdesc" title="{esc(first_sentence(row.get("소개")))}">{esc(card_intro(row))}</div>'
               if card_intro(row) else "")
            + f'<div class="pinfo">{fx}</div>{note}'
            f'<div class="why"><b>추천 이유</b><ul>{li}</ul></div>'
            f'<div class="pact">{"".join(acts_html)}</div></div></div>')


def detail_table(row, poi, live=None):
    fee_rows = [(f"{k} 입장료", won(row[f"요금_{k}"]) if pd.notna(row.get(f"요금_{k}")) else "미확인")
                for k in ["성인", "청소년", "어린이", "유아", "경로"]]
    items = [("소개", show(row.get("소개"))), ("휴무일", show(row.get("휴무_원문"))), ("입장 마감", last_entry(row)),
             ("운영 판정", f"{row.get('운영판정')} {row.get('운영판정사유') or ''}".strip()),
             ("도착 예정", show(row.get("도착예정"), "출발 시각 미입력")),
             ("현재 교통", f"약 {live:.0f}분(네이버, 순위에는 반영하지 않음)" if live is not None else "조회 안 함 또는 조회 실패"),
             ("방문일 날씨(이 관광지)", f"{row.get('적용날씨_관광지') or '날씨 미확인'} — {row.get('날씨근거') or ''}"),
             ("예상 총 입장료", fee_text(row) + (f" — {row['요금내역']}" if known(row.get("요금내역")) else "")),
             ("표시한 이용권", show(row.get("요금이용권"), "-")),
             *fee_rows, ("할인·무료 조건", show(row.get("할인_안내")) if known(row.get("할인_안내")) else show(row.get("요금안내"))),
             ("입장료 원문", show(row.get("입장료_원문"))), ("권장 관람시간", show(row.get("소요시간_비짓제주"))),
             ("사전 예약", show(row.get("사전예약"))),
             *[(lab, show(poi.get(attr))) for lab, attr in AMENITY_ATTR],
             ("동반자 조건 확인 필요", show(row.get("확인필요"), "-")),
             ("반려동물 이용 조건", show(row.get("반려동물_조건"), "-")),
             ("반려동물 주의", show(row.get("반려동물_주의"), "-")),
             ("전화번호", show(row.get("전화번호"))), ("주소", show(row.get("주소"))),
             ("공식 홈페이지", url_of(row.get("홈페이지")) or "미확인"),
             ("사진 이용 조건", show(row.get("사진이용조건"), "-")),
             ("정보 출처", " / ".join(x for x in [known(row.get("출처_관광공사")) and "한국관광공사 TourAPI",
                                               known(row.get("출처_비짓제주")) and "비짓제주",
                                               known(row.get("출처_반려동물")) and "관광공사 반려동물 동반여행"] if x) or "미확인"),
             ("정보 확인 날짜", show(row.get("상세_확인날짜")))]
    return pd.DataFrame(items, columns=["항목", "내용"])


def draw_map(origin_name, origins, top, chosen_code, routes):
    import folium
    from streamlit_folium import st_folium
    o = origins.loc[origin_name]
    pts = [(float(o["mapY"]), float(o["mapX"]))] + list(zip(top["mapY"].astype(float), top["mapX"].astype(float)))
    m = folium.Map(location=pts[0], zoom_start=12, tiles="OpenStreetMap", control_scale=True)
    folium.Marker(pts[0], tooltip=f"출발: {origin_name}", icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
    route_ok = False
    for _, r in top.iterrows():
        on = r["hubTatsCd"] == chosen_code
        folium.Marker((float(r["mapY"]), float(r["mapX"])), tooltip=f"{int(r['추천순위'])}위 {r['hubTatsNm']}",
                      icon=folium.Icon(color="green" if on else "lightgray", icon="ok-sign" if on else "flag")).add_to(m)
        if on:
            rt = routes.get((origin_name, r["hubTatsCd"]))
            if rt and rt["상태"] == "성공" and len(rt["좌표"]) >= 2:
                line = [(y, x) for x, y in rt["좌표"]]
                folium.PolyLine(line, color="#2563EB", weight=6, opacity=.9, tooltip="분석 시점의 자동차 경로").add_to(m)
                pts += line
                route_ok = True
    m.fit_bounds([[min(p[0] for p in pts), min(p[1] for p in pts)], [max(p[0] for p in pts), max(p[1] for p in pts)]])
    st_folium(m, height=430, use_container_width=True, returned_objects=[], key=f"map_{origin_name}_{chosen_code}")
    return route_ok


def wx_icon(text):
    return ""                                                    # 이모지 날씨 아이콘은 쓰지 않는다


def show_weather(res, info):
    """방문일 날씨: 한 줄 요약(날씨 판단·기상특보) + '자세히'에 예보 수치·현재 날씨·출처"""
    k = info["특보"]
    kst = k["상태"] if k["상태"] != "조회 안 함" else "반영 안 함"
    when = f" (조회 {k['조회시각'][11:16]})" if k.get("조회시각") and kst != "반영 안 함" else ""
    sits = [s for s in info["적용날씨"] if s != rc.RC_NONE]
    judge = "날씨 미확인" if info["날씨상태"] == rc.RC_WX_UNKNOWN else (", ".join(sits) if sits else "맑음·특이 없음")
    if k.get("안내특보"):
        judge += " · " + ", ".join(k["안내특보"]) + " 발효"
    head = "방문일 " + judge if judge.startswith("날씨") else "방문일 날씨 " + judge
    st.markdown(f'<div class="wx compact"><div><b>{esc(head)}</b>'
                f'<span>기상특보 {esc(kst)}{esc(when)}</span></div></div>', unsafe_allow_html=True)
    sm = res["wx"].get("요약")
    with st.expander("날씨 자세히 보기 (강수량·풍속·체감온도)"):
        if sm:
            st.markdown('<div class="wx"><div class="row">' + "".join(f'<div class="it">{esc(a)}<b>{esc(b)}</b></div>' for a, b in [
                ("최고 체감온도", f"{sm['체감최고_C'][0]:.0f}°C"), ("최대 시간당 강수", f"{sm['최대시간강수_mm']:.1f}mm"),
                ("최대 풍속", f"{sm['최대풍속_ms']:.1f}m/s"), ("최대 순간풍속", f"{sm['최대순간풍속_ms']:.1f}m/s")]) + "</div></div>",
                unsafe_allow_html=True)
        o = load_core()["origins"].loc[res["origin"]]
        if info["입력"]["방문날짜"] == str(rc.rc_today()):
            w = current_weather_cached(round(float(o["mapY"]), 4), round(float(o["mapX"]), 4))
            if w:
                st.caption(f"지금 {res['origin']} 주변: 기온 {w['temperature_2m']}°C · 강수량 {w['precipitation']}mm · "
                           f"풍속 {w['wind_speed_10m']}km/h (조회 {w['조회시각'][11:16]})")
            else:
                st.caption("현재 날씨 정보를 불러오지 못했습니다.")
        if sm:
            t = res["wx"].get("조회시각", "")
            st.caption(f"{res['origin']}(출발지)의 방문일 9~18시 예보(Open-Meteo, 관측값 아님)" + (f" · 조회 {t[11:16]}" if t else "")
                       + ". 추천지마다 그곳 좌표의 예보로 비·바람 규칙을 적용하고, 날씨는 각 카드에 표시합니다.")
        else:
            st.caption(f"예보: {res['wx']['상태']}")


DANGER = r"주의보|경보|태풍|여행 자제|폭풍해일"


def render_personal(res, kind, refresh=None):
    """여행 취향 맞춤(kind='ml')·활동 선택(kind='act') 결과 — 안전 안내 → 날씨 → 추천 카드 → 지도 → 추천 근거(점수·예측)"""
    core = load_core()
    D, origins = core["D"], core["origins"]
    top, stt, info = res["top"], res["st"], res["info"]
    P = D["poi"]
    classes = D["conf35"]["classes"]
    # 1) 안전·날씨 안내 먼저
    notes = list(info["안내"])
    danger = [n for n in notes if re.search(DANGER, n) and not re.search(r"확인하지 못|조회 실패", n)]
    notes = [n for n in notes if n not in danger]
    for n in danger:                                                # 위험 기상특보는 항상 맨 위
        (st.error if "여행 자제" in n else st.warning)(n)
    stale, live_ok = stale_check(res, info)
    stale_notice(stale, f"refresh_{kind}", refresh)
    # 2) 추천 관광지 3곳(여행 취향 맞춤은 위 질문 카드에 제목이 있다)
    # (제목은 위 질문 카드에 있다)
    row0 = stt.iloc[0] if len(stt) else None
    if top.empty:
        st.error("조건에 맞는 추천 관광지가 없습니다.")
        show_weather(res, info)
        for n in notes:
            (st.warning if re.search(r"확인하지 못|조회 실패|오래|자제|주의|특보", n) else st.info)(n)
        if row0 is not None:
            st.write("후보가 줄어든 과정: " + str(row0["사유"]))
        st.info("날씨를 '반영 안 함'으로 바꾸거나, 필수 조건(편의시설·활동 강도·예산·선택 활동만)을 줄이거나, 다른 날짜·출발지를 골라 보세요.")
        return
    if len(top) < 3 and row0 is not None:
        st.warning(f"조건을 만족하는 곳이 {len(top)}곳뿐입니다. {row0['사유']}")
    if kind == "act":
        miss = [r["hubTatsNm"] for _, r in top.iterrows()
                if not ({r.get("주활동"), r.get("보조활동")} & set(res["acts"]))]
        if miss:
            st.info(f"고른 활동에 맞는 후보가 부족해 다른 활동 관광지도 넣었습니다: {', '.join(miss)}. "
                    "'선택한 활동만 추천'을 켜면 고른 활동만 보여 줍니다.")
    live = (res.get("live") or {}) if live_ok else {}
    show_weather(res, info)                                         # 방문일 날씨 요약(한 줄)은 카드 바로 위
    for _, r in top.iterrows():
        poi = P.loc[r["hubTatsCd"]] if r["hubTatsCd"] in P.index else pd.Series(dtype=object)
        why = reasons(r, poi, info, kind, res.get("acts", []), res.get("proba"), classes)
        st.markdown(card_html(r, poi, why, live.get(r["hubTatsCd"]), info["시각기준"] != "시각 미입력",
                              res["wx"].get("관광지", {}).get(r["hubTatsCd"])), unsafe_allow_html=True)
        with st.expander(f"{r['hubTatsNm']} 상세 정보 (운영·요금·편의시설)"):
            msg = " / ".join(x for x in str(r.get("안내문구") or "").split(" / ") if x and "운영 여부 미확인" not in x)
            if known(msg):
                st.info(msg)
            st.dataframe(detail_table(r, poi, live.get(r["hubTatsCd"])), hide_index=True, use_container_width=True)
    for n in notes:                                                 # 그 밖의 안내는 카드 아래
        (st.warning if re.search(r"확인하지 못|조회 실패|오래|자제|주의|특보", n) else st.info)(n)
    if res.get("party_note"):
        st.caption(res["party_note"])
    # 3) 현재 교통(요청할 때만)
    if st.button("지금 교통으로 이동시간 확인하기 (순위는 그대로)", key=f"live_{kind}", icon=":material/traffic:",
                 use_container_width=True):
        if not (secret("NAVER_CLIENT_ID") and secret("NAVER_CLIENT_SECRET")):
            st.warning("네이버 API 인증정보가 설정되지 않아 현재 교통을 조회하지 않았습니다. 분석 기준 이동시간을 보여 줍니다.")
        else:
            o = origins.loc[res["origin"]]
            jobs = tuple((float(o["mapX"]), float(o["mapY"]), float(x), float(y)) for x, y in zip(top["mapX"], top["mapY"]))
            t0 = time.perf_counter()
            got = naver_cached(jobs)
            mins = got["분"]
            res["timings"]["현재 교통 조회(TOP3)"] = time.perf_counter() - t0
            res["live"] = {c_: m for c_, m in zip(top["hubTatsCd"], mins) if m is not None}
            res["live_at"] = got["조회시각"]
            if not res["live"]:
                st.warning("현재 교통 조회에 실패했습니다. 분석 기준 이동시간을 보여 줍니다.")
            st.rerun()
    # 4) 지도
    sec("지도에서 보기")
    names = dict(zip(top["hubTatsNm"], top["hubTatsCd"]))
    pick = st.radio("경로를 볼 추천지", list(names), horizontal=True, key=f"mapsel_{kind}")
    try:
        ok = draw_map(res["origin"], origins, top, names[pick], load_routes_v2())
        rt = load_routes_v2().get((res["origin"], names[pick]))
        st.caption("빨간 표시: 출발 관광지 · 초록: 선택한 추천지 · 회색: 다른 추천지 · 파란 선: 분석 시점(35-3)의 실제 자동차 경로"
                   + (f" — {rt['km']:.1f}km, 약 {rt['분']:.0f}분" if ok and rt else ""))
        if not ok:
            st.caption("이 추천지는 저장된 자동차 경로가 없어 위치만 표시했습니다(직선 경로를 그리지 않음).")
    except ImportError:
        st.info("지도 라이브러리(folium, streamlit-folium)가 설치되지 않아 지도를 표시하지 않았습니다.")
    # 5) 추천 근거(하단 상세) — 선호 예측, 점수 구성, 관광수요 비교, 처리 시간
    sec("왜 이곳을 추천했나요?")
    st.caption("추천 순위를 정한 근거입니다. 필요할 때 펼쳐 보세요.")
    if kind == "ml":
        with st.expander("내 여행 스타일로 예측한 활동 선호도"):
            pdf = pd.DataFrame({"활동": classes, "확률(%)": np.round(res["proba"] * 100, 1)})
            chart_bar(pdf, "확률(%)", "활동", "모델이 예측한 선호 가능성(%)", height=230, fmt=".1f")
            st.caption("제주 방문관광객 실태조사로 학습한 모델이, 입력한 여행 스타일이면 각 활동을 가장 선호할 가능성을 추정한 값이에요. "
                       "실제 여행자의 응답 비율이 아니며 참고용이에요. 가능성이 높은 활동을 하는 관광지가 추천에서 더 앞에 와요.")
    else:
        st.caption("직접 고른 활동을 하는 관광지가 추천에서 앞에 옵니다. 이 방식은 새로 만든 기능이라 "
                   "분석에서 성능을 검증하지 않았습니다.")
    with st.expander("추천 점수 구성"):
        w = D["conf35"]["weights"]
        sc = pd.DataFrame({"순위": top["추천순위"].astype(int), "관광지": top["hubTatsNm"],
                           "거리 점수": top["거리점수"].round(0), "관광수요 여유 점수": top["수요여유점수"].round(0),
                           "개인 선호 점수": top["선호점수"].round(0), "추천점수": top["추천점수"].round(1)})
        st.dataframe(sc, hide_index=True, use_container_width=True)
        st.caption(f"추천점수 = 거리 점수×{w['distance']} + 관광수요 여유 점수×{w['demand']}(방문 월 기준) + 개인 선호 점수×{w['preference']}. "
                   "같은 출발지 후보끼리 비교하는 상대 점수이며 관광지의 품질 점수가 아닙니다.")
    with st.expander("관광수요 비교 (원래 가려던 곳 vs 추천지)"):
        org_cnt = float(top["출발_수요"].iloc[0])
        dem = pd.DataFrame({"관광지": [res["origin"]] + top["hubTatsNm"].tolist(),
                            "월평균 도착 수": [org_cnt] + top["월평균_도착수"].astype(float).tolist(),
                            "구분": ["출발지"] + ["추천지"] * len(top)})
        chart_bar(dem, "월평균 도착 수", "관광지", "월평균 관광객 도착 수(티맵 도착 기준)", color="by", height=60 + 34 * len(dem),
                  sort=dem["관광지"].tolist())
        cols = st.columns(len(top))
        for col, (_, r) in zip(cols, top.iterrows()):
            col.metric(r["hubTatsNm"], demand_short(r["월평균_도착수"] / org_cnt), f"{r['월평균_도착수'] - org_cnt:,.0f}건",
                       delta_color="inverse", help="원래 가려던 곳 대비 월평균 관광객 도착 수(차이는 건수)")
        mm = pd.DataFrame([{"월": f"{m}월", "관광지": r["hubTatsNm"], "수요여유점수": r.get(f"수요여유_{m}월")}
                           for _, r in top.iterrows() for m in range(1, 13)])
        mm = mm.dropna()
        if mm.empty:
            st.caption("월별 자료가 없습니다.")
        else:
            st.markdown("**월별 관광수요 여유 점수(추천지)**")
            wide = mm.pivot(index="월", columns="관광지", values="수요여유점수").reindex([f"{m}월" for m in range(1, 13)])
            wide.index = range(1, 13)
            wide.index.name = "월"
            st.line_chart(wide, height=260)
            st.caption("앱 파일에는 월별 도착 수가 아니라 출발지 대비로 계산한 월별 '수요여유점수'만 있어 점수로 보여 줍니다. "
                       "도착 수는 내비게이션 도착 기록이며 실시간 혼잡도나 실제 방문객 수가 아닙니다.")
    with st.expander("처리 시간과 입력 정보"):
        t = pd.DataFrame([(k_, f"{v:.3f}초") for k_, v in res["timings"].items()], columns=["단계", "시간"])
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption(f"데이터 버전 {info['데이터버전']} · 시각 기준: {info['시각기준']} · 방문 월 {info['방문월']}월")


def run_personal(kind, c, model_inp=None, acts=None, acts_only=False):
    core, timings = load_core(), {}
    D, origins = core["D"], core["origins"]
    t_all = time.perf_counter()
    party_band = model_inp.get("인원구간") if model_inp else None
    kw, wxv, tm, n_people = build_condition(c, D, origins, party_band, model_inp.get("연령대") if model_inp else None)
    timings.update(tm)
    if kind == "ml":
        M = load_model()
        mi = dict(model_inp)
        mi["방문월"] = c["date"].month
        if kw.get("companion_ages") is not None:
            mi["미성년자동반"] = any(a < 19 for a in kw["companion_ages"])
        t0 = time.perf_counter()
        proba = rc.rc_predict(M["model"], M["spec"], mi)
        timings["모델 예측"] = time.perf_counter() - t0
    else:
        proba = rc.rc_activity_proba(D["conf35"]["classes"], acts)
        kw["preference"] = "직접선택"                    # 0/1 선택 점수는 모델 확률 검사와 따로 검사
        if acts_only:
            kw["activity_only"] = acts
    t0 = time.perf_counter()
    top, stt, info = rc.rc_recommend(D, proba, **kw)
    timings["추천 계산"] = time.perf_counter() - t0
    timings["전체(조회 포함)"] = time.perf_counter() - t_all
    note = ""
    if info.get("일행인원확인") and (str(c["user_age"] or "").strip() or str(c["comp_ages"] or "").strip()):   # 나이를 넣은 경우에만 안내
        m = re.search(r"여행 인원 '([^']+)'과 나이를 입력한 일행 (\d+)명", info["일행인원확인"])
        note = (f"여행 인원({m.group(1)})과 나이를 고른 사람 수({m.group(2)}명)가 달라서 일행 전체 입장료는 계산하지 않았어요. "
                "방문자 나이를 여행 인원 수만큼 고르면 계산해요.") if m else info["일행인원확인"]
    return {"top": top, "st": stt, "info": info, "proba": proba, "origin": c["origin"], "wx": wxv, "timings": timings,
            "acts": acts or [], "party_note": note, "live": {}}


# ─────────────────────────────────────────────────────────────
# 7. 페이지
# ─────────────────────────────────────────────────────────────
MODE_ICON = {"기본 추천": ":material/near_me:", "여행 취향 맞춤 추천": ":material/tune:", "활동 선택 추천": ":material/hiking:"}
MODE_INFO = {"기본 추천": ("basic", "가장 빠름", "출발지만 고르면 이동시간과 관광객 수로 바로 추천"),
             "여행 취향 맞춤 추천": ("ml", "추천", "5단계 질문으로 여행 스타일·일행·날씨까지 반영"),
             "활동 선택 추천": ("act", "직접 선택", "자연경관·박물관·해변 등 하고 싶은 활동 기준")}


def page_home():
    spots, ic, slogan = HERO_SEASON[season_of(rc.rc_today())]     # 오늘(한국 시간) 계절의 사진
    hp = hero_photo(tuple(spots + [x for x in HERO_SPOTS if x not in spots]))
    img = (f'<img src="{esc(hp["url"])}" alt="{esc(hp["이름"])} 풍경" fetchpriority="high" decoding="async">'
           f'<span class="credit">사진 {esc(hp["이름"])} · 한국관광공사 · 공공누리 제1유형</span>') if hp else ""
    st.markdown(f'<div class="hero2">{img}<div class="shade"></div><div class="txt"><span class="season">{esc(slogan)}</span>'
                f'<div class="h">가려던 곳이 붐빈다면,<br><em>근처의 숨은 제주</em>로</div>'
                f'<div class="d">이동거리·관광객 수·날씨·운영시간을 함께 비교해 근처의 대체 여행지를 추천합니다.</div>'
                f'</div></div>', unsafe_allow_html=True)
    sec("추천 방식")
    cols = st.columns(3)
    for col, name in zip(cols, MODES):
        ic_, tag, desc = MODE_INFO[name]
        with col:
            st.markdown(f'<div class="mcard"><div class="ic">{svg_icon(ICON[ic_])}</div><span class="tag">{esc(tag)}</span>'
                        f'<div class="t">{esc(name)}</div><div class="p">{esc(desc)}</div></div>', unsafe_allow_html=True)
            st.button(f"{name} 시작하기", key=f"home_{name}", on_click=go, args=("관광지 추천", name), use_container_width=True,
                      type="primary" if name == "여행 취향 맞춤 추천" else "secondary")
    st.caption("추천 결과는 데이터에 기반한 후보입니다. 운영 여부·혼잡도·안전은 방문 전 공식 안내를 확인하세요.")


BASIC_META = {"⚖️ 균형 추천 (이동시간 50% · 수요 50%)": (":material/balance:", "균형 있게", "이동시간 50% · 한적함 50%"),
              "🚗 이동시간 우선 (이동시간 60% · 수요 40%)": (":material/directions_car:", "가까운 곳 우선", "이동시간 60% · 한적함 40%"),
              "🌿 수요 분산 우선 (이동시간 40% · 수요 60%)": (":material/forest:", "한적한 곳 우선", "이동시간 40% · 한적함 60%")}


def basic_compute(B, selected, weight_choice):
    """기본 추천 계산(기존 app_test.py와 같은 방식, basic_core) → 결과 dict"""
    t0 = time.perf_counter()
    cands, excluded = bc.candidates_for(B["df"], selected, B["obs"])
    res = {"selected": selected, "w": bc.WEIGHT_OPTIONS[weight_choice], "w_label": weight_choice, "excluded": excluded, "timings": {}}
    if not cands.empty:
        jobs = bc.traffic_jobs(cands, selected, B["loc"])
        t1 = time.perf_counter()
        got = naver_cached(tuple(jobs.values())) if jobs else {"분": [], "조회시각": rc.rc_now().isoformat(timespec="seconds")}
        mins = got["분"]
        res["timings"]["현재 교통 조회"] = time.perf_counter() - t1
        res["live"] = dict(zip(jobs.keys(), mins))
        res["live_at"] = got["조회시각"]
        res["cands"], res["used_live"] = bc.score(cands, res["live"], res["w"])
    else:
        res["cands"] = cands
    res["timings"]["전체"] = time.perf_counter() - t0
    return res


def basic_card_html(rank, c, tt):
    """기본 추천 카드(사진·운영·요금 자료가 없는 방식이라 거리·시간·관광객 수 중심)"""
    tag = " · ".join(x for x in [known(c.get("카테고리 3단계")), known(c.get("signguNm"))] if x)
    oc, dc = c.get("출발관광지_도착수"), c.get("관광객 도착 수")
    chips = f'<span class="chip">자동차 {c["자동차거리_km"]:.1f}km · {esc(tt)}</span>'
    if pd.notna(oc) and oc and pd.notna(dc):
        chips += f'<span class="chip ok">관광객 {esc(demand_short(dc / oc))}</span>'
    return (f'<div class="card pcard basic"><div class="pbody"><div class="ptag"><span class="rkb">{rank}위</span>{esc(tag)}</div>'
            f'<div class="pname">{esc(c["목적지명_정리"])}</div><div class="chips">{chips}</div>'
            f'<div class="pact"><a class="map" href="{naver_url(c["목적지명_정리"])}" target="_blank" rel="noopener">{svg_icon(ICON["pin"], 18)}네이버 지도에서 보기</a></div>'
            f'</div></div>')


def page_basic():
    B = load_basic()
    if B["missing"]:
        st.error("기본 추천에 필요한 파일이 없습니다: " + ", ".join(B["missing"]))
        return
    df = B["df"]
    options = sorted(df["출발관광지"].dropna().unique().tolist())
    ss = st.session_state
    ss.setdefault("b_origin", "함덕해수욕장" if "함덕해수욕장" in options else options[0])
    ss.setdefault("b_weight", list(bc.WEIGHT_OPTIONS)[0])
    ss.setdefault("b_view", "form")
    for k, v in BASIC_META.items():
        ML_META.setdefault(k, v)
    res = ss.get("basic_res")
    if ss["b_view"] != "result" or not res:
        with st.container(key="wizcard"):
            st.markdown('<div class="wq">원래 어디를 가려고 하셨나요?</div>'
                        '<div class="wd">출발지에서 자동차로 가깝고 관광객이 적은 곳을 추천합니다.</div>',
                        unsafe_allow_html=True)
            q("출발지", hint="원래 가려던 관광지나, 지금 계신 곳에서 가까운 관광지를 골라 주세요.")
            selected = st.selectbox("방문하려는 관광지를 선택하세요", options, key="b_origin", label_visibility="collapsed")
            wsub("추천 기준")
            radio_cards("추천 기준을 선택하세요", "b_weight", list(bc.WEIGHT_OPTIONS))
            with st.container(key="wiznav"):
                go_btn = st.button("추천 받기  ›", key="b_go", type="primary", use_container_width=True)
        if go_btn:
            ss["basic_res"] = basic_compute(B, selected, ss.get("b_weight") or list(bc.WEIGHT_OPTIONS)[0])
            ss["b_view"] = "result"
            st.rerun()
        return
    cands, selected = res["cands"], res["selected"]
    with st.container(key="wizcard"):
        st.markdown(f'<div class="wq">{esc(selected)} 주변 추천</div>', unsafe_allow_html=True)
        wl = res.get("w_label")
        st.markdown('<div class="sumbar">' + "".join(f'<span class="pill">{esc(x)}</span>'
                    for x in [selected, wl and BASIC_META.get(wl, (None, wl))[1]] if x) + "</div>", unsafe_allow_html=True)
        with st.container(key="wiznav"):
            if st.button("조건 바꾸기", key="b_edit", icon=":material/tune:", use_container_width=True):
                ss["b_view"] = "form"
                st.rerun()
    if cands.empty:
        st.warning("선택한 관광지에는 현재 추천할 수 있는 대체 관광지가 없습니다. 후보 관광지의 최근 운영 기록이 확인되지 않았습니다.")
        return
    stale, live_ok = stale_check({"live": {k_: v for k_, v in res.get("live", {}).items() if v is not None},
                                  "live_at": res.get("live_at")})
    def refresh():
        ss["basic_res"] = basic_compute(B, selected, wl or list(bc.WEIGHT_OPTIONS)[0])
        return True
    stale_notice(stale, "refresh_basic", refresh)
    result = cands.iloc[0]
    destination = str(result["목적지명_정리"])
    loc = B["loc"].set_index("hubTatsNm")
    for rank, (_, c) in enumerate(cands.head(3).iterrows(), start=1):
        lt = c["실시간이동시간_분"]
        tt = (f"약 {float(lt):.0f}분 (현재 교통 반영)" if live_ok else f"약 {float(lt):.0f}분 ({(res.get('live_at') or '')[11:16]} 교통 기준)") \
            if pd.notna(lt) else f"약 {c['자동차시간_분']:.0f}분 (분석 기준)"
        st.markdown(basic_card_html(rank, c, tt), unsafe_allow_html=True)
    st.caption("기본 추천은 운영시간·입장료 자료를 함께 보지 않아요. 방문 전 지도에서 운영 여부를 확인해 주세요. "
               "추천 순위: " + ("실시간 교통 반영 이동시간과 관광 수요 여유 점수를 결합했습니다." if res["used_live"] else
                               "실시간 교통 비교가 어려워 기존 분석 거리 점수와 관광 수요 여유 점수를 결합했습니다.")
               + f" 추천 후보는 총 {len(cands)}개이며, 3개 미만이면 있는 후보만 보여 줍니다.")
    if res["excluded"]:
        st.caption(f"최근 {bc.RECENT_MONTHS}개월 도착 기록이 없어 제외: {', '.join(res['excluded'])}")
    wnow = {}
    for nm, label in [(selected, "출발지"), (destination, "추천지")]:
        if nm in loc.index:
            wnow[label] = (nm, current_weather_cached(float(loc.loc[nm, "mapY"]), float(loc.loc[nm, "mapX"])))
    outdoor = str(result.get("카테고리 3단계")) in bc.OUTDOOR_TYPES or "트래킹" in destination
    wd = wnow.get("추천지", (None, None))[1]
    if wd and outdoor and wd["precipitation"] > 0:                  # 안전 관련 안내는 접지 않는다
        st.warning("추천 관광지 주변에 강수가 표시됩니다. 야외 관광지이므로 방문 전 현지 날씨와 운영·출입 상황을 확인해 주세요.")
    if wd and outdoor and wd["wind_speed_10m"] >= 36:
        st.warning("추천 관광지 주변 풍속이 36km/h 이상입니다. 야외 활동 시 강풍에 주의하고, 방문 전 기상특보와 출입 상황을 확인해 주세요.")
    temps = [f"{label} {w['temperature_2m']}°C" for label, (nm, w) in wnow.items() if w]
    st.markdown(f'<div class="wx compact"><div><b>지금 날씨 · {esc(" · ".join(temps))}</b>'
                f'<span>관광지 좌표 기준 현재 날씨</span></div></div>' if temps else
                '<div class="wx compact"><div><b>지금 날씨 정보를 불러오지 못했어요</b>'
                '<span>방문 전 현지 날씨를 확인해 주세요</span></div></div>', unsafe_allow_html=True)
    with st.expander("날씨 자세히 보기 (강수량·풍속)"):
        for label, (nm, w) in wnow.items():
            if w:
                st.write(f"{label} {nm}: 기온 {w['temperature_2m']}°C · 강수량 {w['precipitation']}mm · "
                         f"풍속 {w['wind_speed_10m']}km/h (조회 {w['조회시각'][11:16]})")
            else:
                st.caption(f"{nm} 주변 날씨 정보를 불러올 수 없습니다.")
        st.caption("날씨 데이터: Open-Meteo API(관광지 좌표 기준, 현장 실측값 아님) · 교통 최대 5분, 날씨 최대 10분 이전 조회 결과를 재사용할 수 있습니다.")
    lt = result["실시간이동시간_분"]
    duration, src = (float(lt), "현재 교통 반영" if live_ok else "이전 조회 교통 기준") if pd.notna(lt) else (float(result["자동차시간_분"]), "분석 기준")
    sec(f"지도에서 보기 · 1위 {destination}")
    st.caption(f"자동차 이동거리 {float(result['자동차거리_km']):.2f}km · 예상 이동시간 {duration:.1f}분({src}). "
               "이동거리는 분석 시점의 도로 경로 데이터 기준입니다.")
    route = bc.route_for(B["routes"], selected, destination)
    try:
        import folium
        from streamlit_folium import st_folium
        if route:
            co = route["geometry"]["coordinates"]
            m = folium.Map(location=[co[0][1], co[0][0]], zoom_start=13, tiles="OpenStreetMap", control_scale=True)
            folium.GeoJson(route, style_function=lambda x: {"color": "#2563EB", "weight": 6, "opacity": .9}).add_to(m)
            folium.Marker([co[0][1], co[0][0]], tooltip=f"출발: {selected}", icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
            folium.Marker([co[-1][1], co[-1][0]], tooltip=f"추천: {destination}", icon=folium.Icon(color="green", icon="ok-sign")).add_to(m)
            m.fit_bounds([[min(p[1] for p in co), min(p[0] for p in co)], [max(p[1] for p in co), max(p[0] for p in co)]])
            st_folium(m, height=430, use_container_width=True, returned_objects=[], key="basic_map")
            st.caption("빨간 표시: 출발 관광지 · 초록: 추천 관광지 · 파란 선: 분석 시점의 실제 자동차 도로 경로")
        elif destination in loc.index:
            d_ = loc.loc[destination]
            m = folium.Map(location=[float(d_["mapY"]), float(d_["mapX"])], zoom_start=13, tiles="OpenStreetMap")
            folium.Marker([float(d_["mapY"]), float(d_["mapX"])], tooltip=destination, icon=folium.Icon(color="green")).add_to(m)
            if selected in loc.index:
                s_ = loc.loc[selected]
                folium.Marker([float(s_["mapY"]), float(s_["mapX"])], tooltip=f"출발: {selected}", icon=folium.Icon(color="red")).add_to(m)
                m.fit_bounds([[float(s_["mapY"]), float(s_["mapX"])], [float(d_["mapY"]), float(d_["mapX"])]])
            st_folium(m, height=430, use_container_width=True, returned_objects=[], key="basic_map2")
            st.caption("초록 표시가 추천 관광지 위치입니다. 이 목적지의 실제 자동차 도로 경로는 아직 제공되지 않습니다.")
        else:
            st.warning("추천 관광지의 위치 좌표를 찾지 못했습니다.")
    except ImportError:
        st.info("지도 라이브러리가 설치되지 않아 지도를 표시하지 않았습니다.")
    sec("왜 이곳을 추천했나요?")
    with st.expander("관광수요 비교 (원래 가려던 곳 vs 1위 추천지)"):
        oc, dc = int(result["출발관광지_도착수"]), int(result["관광객 도착 수"])
        chart_bar(pd.DataFrame({"관광지": [selected, destination], "관광객 도착 수": [oc, dc], "구분": ["출발지", "추천지"]}),
                  "관광객 도착 수", "관광지", "관광객 도착 수", color="by", height=150, sort=[selected, destination])
        a, b = st.columns(2)
        a.metric(f"기존 관광지 · {selected}", f"{oc:,}")
        b.metric(f"추천 관광지 · {destination}", f"{dc:,}", f"출발지보다 {demand_short(dc / oc)}" if oc else None, delta_color="off")
        st.caption("※ 도착 수는 분석에 사용한 관광지별 관측값입니다. 실시간 혼잡도나 관광지 수용능력을 의미하지 않습니다.")
    with st.expander("분석 기준 및 이용 시 유의사항"):
        st.write("• 자동차 이동거리 10km 이내 후보를 우선 검토하고, 필요한 경우 최대 15km까지 확장했습니다.")
        st.write("• 추천 결과는 데이터 기반 1차 후보지이며, 실제 관광객 분산 효과를 검증한 결과는 아닙니다.")
        st.write(f"• 분석 기간 마지막 {bc.RECENT_MONTHS}개월 동안 도착 기록이 없는 관광지는 추천 후보에서 제외했습니다.")
        st.write("• 이 방식은 출발지와 같은 세부 유형만 추천하며, 여행 취향 맞춤 추천과 후보·분석 기준이 다릅니다.")
        st.write(f"• 처리 시간: " + ", ".join(f"{k} {v:.2f}초" for k, v in res["timings"].items()))


# 여행 취향 맞춤 추천 — 한 화면에 질문 하나씩(5단계). 모델 입력 8개는 모두 필수, 세부 조건은 마지막 단계에서 선택.
ML_STEPS = ["언제·어디로", "누구와", "이동수단", "여행 스타일", "여행자 정보"]
ML_KEYS = {"인원구간": "m_n", "동반": "m_with", "여행목적": "m_purp", "선택요인": "m_why", "체류구간": "m_stay",
           "주교통": "m_trans", "연령대": "m_age", "성별": "m_sex"}
ML_REQ = {1: ["체류구간"], 2: ["동반", "인원구간"], 3: ["주교통"], 4: ["여행목적", "선택요인"], 5: ["연령대", "성별"]}
ML_TITLE = {1: ("언제, 어디로 떠나시나요?", "출발지에서 자동차로 가까운 관광지 중에서 추천합니다."),
            2: ("누구와 함께 떠나시나요?", "함께하는 사람을 모두 고르세요."),
            3: ("어떻게 이동하시나요?", "주로 이용할 이동수단을 고르세요."),
            4: ("어떤 여행을 좋아하시나요?", "여행 목적과 제주를 고른 이유를 고르세요."),
            5: ("마지막으로, 성별과 추가 조건을 알려 주세요", "성별은 선호 활동 예측에만 쓰고 저장하지 않습니다. 추가 조건은 고르지 않아도 돼요.")}
ML_SUB = {"체류구간": "여행 기간", "인원구간": "여행 인원", "여행목적": "여행 목적", "선택요인": "제주를 고른 이유",
          "연령대": "나이대", "성별": "성별", "동반": "함께하는 사람", "주교통": "이동수단"}   # 큰 제목이 질문이라 작은 제목은 짧게
ML_ORDER = {"인원구간": ["1명", "2명", "3~4명", "5~9명", "10명 이상"],
            "동반": ["혼자", "친구·연인", "가족", "직장동료", "반려동물", "기타동반"],
            "여행목적": ["휴가·순수여행", "비즈니스·교육", "기타여행"],
            "선택요인": ["자연경관", "휴양·휴식", "음식·미식", "비용·편의", "기타요인"],
            "주교통": ["렌터카", "자차·지인차량", "버스", "택시", "전세버스", "기타교통"]}
# (아이콘, 이름, 설명) — 아이콘은 Streamlit 내장 Material 아이콘(외부 이미지 없음)
ML_META = {
    "혼자": (":material/person:", "혼자", ""), "친구·연인": (":material/favorite:", "친구·연인", ""),
    "가족": (":material/home:", "가족", ""), "직장동료": (":material/work:", "직장동료", ""),
    "반려동물": (":material/pets:", "반려동물과", ""), "기타동반": (":material/groups:", "그 밖의 일행", ""),
    "렌터카": (":material/directions_car:", "렌터카", "어디든 자유롭게 다닐 수 있어요"),
    "자차·지인차량": (":material/garage:", "내 차·지인 차", "배로 가져온 차나 지인 차로 다녀요"),
    "버스": (":material/directions_bus:", "버스", "버스로 주요 코스를 다녀요"),
    "택시": (":material/local_taxi:", "택시", "가고 싶은 곳만 콕 집어 다녀요"),
    "전세버스": (":material/airport_shuttle:", "전세버스", "단체로 함께 움직여요"),
    "기타교통": (":material/pedal_bike:", "기타", "자전거·도보 등 그 밖의 방법"),
    "휴가·순수여행": (":material/beach_access:", "휴가·여행", "쉬고 즐기러 왔어요"),
    "비즈니스·교육": (":material/business_center:", "출장·교육", "업무·출장·교육 목적이에요"),
    "기타여행": (":material/more_horiz:", "기타", "그 밖의 목적이에요"),
    "자연경관": (":material/landscape:", "자연경관", ""), "휴양·휴식": (":material/spa:", "휴양·휴식", ""),
    "음식·미식": (":material/restaurant:", "음식·미식", ""), "비용·편의": (":material/savings:", "비용·편의", ""),
    "기타요인": (":material/more_horiz:", "기타", ""),
    "1~2일": (None, "당일~1박 2일", ""), "3일": (None, "2박 3일", ""), "4일": (None, "3박 4일", ""),
    "5~7일": (None, "5~7일", ""), "8일 이상": (None, "8일 이상", "")}


def ml_options(field, uv, spec):
    opts = list(spec["bin_cols"].values()) if field == "동반" else list(uv[field])
    order = ML_ORDER.get(field)
    return [o for o in order if o in opts] + [o for o in opts if o not in order] if order else opts


def ml_fmt(v):
    """선택형 버튼 글자(아이콘 + 이름)"""
    ic, name, _ = ML_META.get(v, (None, v, ""))
    return f"{ic} {name}" if ic else name


def ml_text(v):
    return ML_META.get(v, (None, v, ""))[1]


def _pick(key, value, multi):
    ss = st.session_state
    if multi:
        cur = list(ss.get(key) or [])
        if value in cur:
            cur.remove(value)
        else:
            cur.append(value)
        ss[key] = cur
    else:
        ss[key] = value


def grid_buttons(key, options, cols=2, multi=False):
    """아이콘 카드 버튼(고른 항목은 강조). 행 단위로 배치해 모바일에서도 순서가 유지된다."""
    cur = st.session_state.get(key)
    with st.container(key=f"bg{cols}_{key}"):
        for i in range(0, len(options), cols):
            row = st.columns(cols)
            for j, o in enumerate(options[i:i + cols]):
                ic, name, _ = ML_META.get(o, (None, o, ""))
                on = (o in (cur or [])) if multi else cur == o
                row[j].button(name, key=f"{key}__{i + j}", icon=ic, type="primary" if on else "secondary",
                              use_container_width=True, on_click=_pick, args=(key, o, multi))


def radio_cards(label, key, options):
    """선택 카드: 아이콘 + 이름 버튼(고르면 강조) + 고른 항목의 설명 한 줄.
    (라디오를 꾸미는 방식은 Streamlit 버전에 따라 깨져서 버튼으로 만든다)"""
    grid_buttons(key, options, cols=3 if len(options) == 3 else 2)
    cur = st.session_state.get(key)
    if cur and ML_META.get(cur, (None, None, ""))[2]:
        st.caption(f"{ml_text(cur)}: {ML_META[cur][2]}")


def pill_choice(label, key, options):
    """짧은 선택지는 알약 버튼(st.pills). 처음에는 아무것도 고르지 않은 상태"""
    choice(label, options, key, fmt=ml_fmt)


BAND_RANGE = {"1명": (1, 1), "2명": (2, 2), "3~4명": (3, 4), "5~9명": (5, 9), "10명 이상": (10, 10)}


def age_band(age):
    """2단계에서 고른 내 나이 → 모델 나이대(설문 구분과 같게)"""
    if age is None:
        return None
    a = int(age)
    return "19세 이하" if a <= 19 else "60대 이상" if a >= 60 else f"{a // 10 * 10}대"


def party_total(p="m_"):
    """정확한 여행 인원. 범위(3~4명 등)면 고른 값, 아직 안 골랐으면 None"""
    ss, band = st.session_state, st.session_state.get(p + "n")
    if band not in BAND_RANGE:
        return None
    lo, hi = BAND_RANGE[band]
    if lo == hi:
        return lo
    t = ss.get(p + "total")
    return t if isinstance(t, int) and lo <= t <= hi else None


def party_ages_missing(p="m_"):
    """여행 인원과 방문자 나이는 모두 필수(1명이면 내 나이) → 빠진 것을 알려 줄 문장(없으면 빈 글자)"""
    ss, band = st.session_state, st.session_state.get(p + "n")
    if str(ss.get(p + "uage") or "").strip() or str(ss.get(p + "cages") or "").strip():   # 예전 글자 입력(시험용)
        return ""
    if not band:
        return "여행 인원을 골라 주세요." if p == "a_" else ""
    if band == "1명":
        return "내 나이를 골라 주세요." if ss.get(p + "age0") is None else ""
    n = party_total(p)
    if n is None:
        return "정확한 인원을 골라 주세요."
    if any(ss.get(f"{p}age{j}") is None for j in range(n)):
        return "방문자 나이를 모두 골라 주세요."
    return ""


def render_party_ages(p="m_"):
    """여행 인원에 맞춰 사람마다 나이(필수). 1명이면 내 나이"""
    ss, band = st.session_state, st.session_state.get(p + "n")
    if not band:
        return
    lo, hi = BAND_RANGE.get(band, (1, 1))
    if band == "1명":
        wsub("내 나이", "입장료·이용 연령 확인에만 쓰고 저장하지 않아요")
        st.selectbox("방문자 1 (나)", AGE_OPTS, key=p + "age0", format_func=age_fmt, label_visibility="collapsed")
        ss[p + "ncomp"] = 0
        return
    if lo != hi:
        if not (isinstance(ss.get(p + "total"), int) and lo <= ss[p + "total"] <= hi):
            ss.pop(p + "total", None)
        wsub("정확한 인원")
        choice("정확한 인원", list(range(lo, hi + 1)), p + "total", fmt=lambda v: f"{v}명")
    n = party_total(p)
    if n is None:
        return
    ss[p + "ncomp"] = n - 1
    wsub("방문자 나이", "입장료·이용 연령 확인에만 쓰고 저장하지 않아요")
    if band == "10명 이상":
        st.caption("10명 이상이면 10명까지 나이를 입력해요.")
    for i in range(0, n, 2):                                     # 두 명씩 한 줄(모바일에서도 순서 유지)
        row = st.columns(2)
        for j, col in zip(range(i, min(i + 2, n)), row):
            col.selectbox("방문자 1 (나)" if j == 0 else f"방문자 {j + 1}", AGE_OPTS, key=f"{p}age{j}", format_func=age_fmt)


ml_total = lambda: party_total("m_")
ml_ages_missing = lambda: party_ages_missing("m_")
render_ml_ages = lambda: render_party_ages("m_")


def ml_model_input():
    ss = st.session_state
    out = {f: ss.get(k) for f, k in ML_KEYS.items()}
    out["동반"] = list(out["동반"] or [])
    if out["인원구간"] == "1명" and out["동반"] == ["반려동물"]:     # 사람 1명 + 반려동물 = '혼자 + 반려동물'
        out["동반"] = ["혼자", "반려동물"]
    return out


def ml_missing(steps):
    mi = ml_model_input()
    return [ML_SUB[f] for s in steps for f in ML_REQ.get(s, []) if not mi[f]]


def stepper(step, n=len(ML_STEPS)):
    """분할 진행 막대 + 'n / 5'"""
    seg = "".join(f'<i class="{"on" if i <= step else ""}"></i>' for i in range(1, n + 1))
    st.markdown(f'<div class="segbar"><div class="segs">{seg}</div><span>{min(step, n)} / {n}</span></div>', unsafe_allow_html=True)


def wiz_title(step):
    t, d = ML_TITLE[step]
    st.markdown(f'<div class="wq">{esc(t)}</div><div class="wd">{esc(d)}</div>', unsafe_allow_html=True)


def wsub(text, note=None, required=True):
    qlabel(text, required=required, note=None if note == "필수" else note)


def ml_summary(c):
    mi = ml_model_input()
    pills = [c["origin"], c["date"].strftime("%m월 %d일"), mi["체류구간"] and ml_text(mi["체류구간"]), mi["인원구간"],
             " · ".join(ml_text(x) for x in mi["동반"]), mi["주교통"] and ml_text(mi["주교통"]),
             mi["여행목적"] and ml_text(mi["여행목적"]), mi["선택요인"] and ml_text(mi["선택요인"]), mi["연령대"], mi["성별"]]
    extra = [x for x in [c["time_mode"] != "입력 안 함" and f"{c['time_mode']} {c['time'].strftime('%H:%M')}",
                         c["companions"] and "함께: " + ", ".join(c["companions"]),
                         c["budget"] != "제한 없음" and c["budget"], c["amen"] and "편의시설: " + ", ".join(c["amen"]),
                         c["wx_preset"] and f"날씨 가정: {c['wx_preset']}"] if x]
    st.markdown('<div class="sumbar">' + "".join(f'<span class="pill">{esc(x)}</span>' for x in pills + extra if x) + "</div>",
                unsafe_allow_html=True)


FRIENDLY_RULE = {
    "R1": "'혼자'를 골랐는데 여행 인원이 2명 이상이에요. 혼자 여행이면 인원을 '1명'으로, 일행이 있으면 '혼자' 대신 함께 가는 사람을 골라 주세요.",
    "R2": "여행 인원을 '1명'으로 골랐어요. 혼자 여행이면 함께하는 사람에서 '혼자'를 골라 주세요.",
    "R3": "'혼자'와 가족·친구 같은 일행은 함께 고를 수 없어요. 둘 중 하나만 골라 주세요.",
    "R4": "함께하는 사람을 하나 이상 골라 주세요.",
    "R5": "어린이·영유아와 함께라면 '혼자' 대신 가족 등 함께 가는 사람을 골라 주세요."}


def friendly_error(msg):
    """추천 모듈의 오류 문장 → 여행자가 이해하기 쉬운 문장(여러 개면 각각 바꿔 이어 붙임)"""
    parts = [x for x in str(msg).split(" / ") if x.strip()]
    if len(parts) > 1:
        return " ".join(dict.fromkeys(friendly_error(x) for x in parts))
    codes = re.findall(r"\b(R[1-6])\b", msg)
    if codes:
        return "선택한 내용을 다시 확인해 주세요. " + " ".join(FRIENDLY_RULE.get(c, "") for c in dict.fromkeys(codes)).strip()
    m = re.search(r"여행 인원 '([^']+)'과 나이를 입력한 일행 (\d+)명", msg)
    if m:
        return (f"여행 인원({m.group(1)})과 나이를 고른 사람 수({m.group(2)}명)가 달라요. "
                "예산을 쓰려면 방문자 나이를 여행 인원 수만큼 골라 주세요.")
    if "나이는 0~120" in msg:
        return "나이를 다시 확인해 주세요. 0~120세 사이로 골라 주세요."
    if "본인 나이" in msg and "예산" in msg:
        return "예산을 쓰려면 방문자 나이를 골라 주세요. 나이에 따라 입장료가 달라져요."
    return re.sub(r"^(입력 오류|입력 모순): ", "입력을 확인해 주세요: ", msg)


def ml_rule_check():
    """2단계에서 바로 알려 줄 동반·인원 모순(35단원 규칙 R1~R4와 같은 조건)"""
    mi = ml_model_input()
    comp, n = set(mi["동반"]), mi["인원구간"]
    alone, people = "혼자" in comp, bool(comp & {"가족", "친구·연인", "직장동료", "기타동반"})
    hit = [k for k, v in {"R1": alone and n not in (None, "1명"), "R2": n == "1명" and not alone,
                          "R3": alone and people}.items() if v]
    return " ".join(FRIENDLY_RULE[k] for k in hit)


def run_and_store(kind, key, c, model_inp=None, acts=None, acts_only=False):
    """추천 계산(입력 오류는 화면에 표시) → 성공하면 True"""
    try:
        if kind == "ml" and "반려동물" in c["companions"] and "반려동물" not in model_inp["동반"]:
            st.info("함께하는 분에 반려동물을 골랐습니다. 동반 유형에도 '반려동물'을 넣으면 예측에 반영됩니다(지금은 넣지 않고 계산).")
        if kind == "act" and not acts:
            raise ValueError("활동을 1개 이상 고르세요.")
        with st.spinner("추천을 계산하는 중..."):
            st.session_state[key] = run_personal(kind, c, model_inp, acts, acts_only)
        return True
    except ValueError as e:
        st.session_state.pop(key, None)
        st.error(friendly_error(str(e)))
        return False


def page_ml():
    core = load_core()
    D, origins, spec = core["D"], core["origins"], core["spec"]
    uv, ss = spec["ui_values"], st.session_state
    cond_init("m_", origins)
    ss.setdefault("m_with", [])                                     # 버튼으로 고르는 값(위젯 아님)
    keep([k for f, k in ML_KEYS.items() if f != "동반"] + ["m_total"])
    if ss.get("m_age0") is not None and age_band(ss["m_age0"]) in uv["연령대"]:   # 나이대는 2단계의 내 나이로 정한다
        ss["m_age"] = age_band(ss["m_age0"])
    ss.setdefault("m_step", 1)
    step, n = ss["m_step"], len(ML_STEPS)
    if step > n:                                                    # 결과: 추천 관광지 3곳
        with st.container(key="wizcard"):
            stepper(n)
            c = cond_get("m_")
            st.markdown(f'<div class="wq">{esc(c["origin"])} 주변 추천</div>', unsafe_allow_html=True)
            ml_summary(c)
            with st.container(key="wiznav"):
                a, b = st.columns([1, 1])
                if a.button("조건 바꾸기", key="m_edit", icon=":material/tune:", use_container_width=True):
                    ss["m_step"] = n
                    st.rerun()
                if b.button("처음부터", key="m_restart", icon=":material/restart_alt:", use_container_width=True):
                    ss["m_step"] = 1
                    st.rerun()
        if ss.get("ml_res"):
            render_personal(ss["ml_res"], "ml",
                            refresh=lambda: run_and_store("ml", "ml_res", cond_get("m_"), ml_model_input()))
        return
    with st.container(key="wizcard"):
        stepper(step)
        wiz_title(step)
        if step == 1:
            render_where("m_", origins)
            wsub(ML_SUB["체류구간"], "필수")
            pill_choice("체류 기간", ML_KEYS["체류구간"], ml_options("체류구간", uv, spec))
        elif step == 2:
            wsub(ML_SUB["동반"], "여러 개 선택 가능")
            grid_buttons(ML_KEYS["동반"], ml_options("동반", uv, spec), cols=2, multi=True)
            wsub(ML_SUB["인원구간"], "필수")
            pill_choice("여행 인원", ML_KEYS["인원구간"], ml_options("인원구간", uv, spec))
            st.caption("인원은 사람 수만 셉니다. 반려동물만 데리고 혼자 가면 '반려동물' + '1명'을 고르면 돼요.")
            render_ml_ages()
        elif step == 3:
            wsub(ML_SUB["주교통"])
            radio_cards("이동수단", ML_KEYS["주교통"], ml_options("주교통", uv, spec))
        elif step == 4:
            wsub(ML_SUB["여행목적"], "필수")
            radio_cards("여행 목적", ML_KEYS["여행목적"], ml_options("여행목적", uv, spec))
            wsub(ML_SUB["선택요인"], "필수")
            pill_choice("선택 이유", ML_KEYS["선택요인"], ml_options("선택요인", uv, spec))
        else:
            if ss.get("m_age0") is not None:                        # 앞에서 나이를 받았으니 다시 묻지 않는다
                st.markdown(f'<div class="agefix"><span class="k">나이대</span><b>{esc(ss.get("m_age"))}</b>'
                            f'<span class="s">2단계에서 입력한 내 나이({esc(ss["m_age0"])}세) 기준</span></div>',
                            unsafe_allow_html=True)
            else:
                wsub(ML_SUB["연령대"], "필수")
                pill_choice("연령대", ML_KEYS["연령대"], ml_options("연령대", uv, spec))
            wsub(ML_SUB["성별"], "필수")
            pill_choice("성별", ML_KEYS["성별"], ml_options("성별", uv, spec))
            st.markdown('<div class="wline"></div>', unsafe_allow_html=True)
            qlabel("더 정확한 추천을 위한 옵션", required=False, hint="고르지 않아도 추천을 받을 수 있어요. 필요한 항목만 펼쳐 보세요.")
            render_details("m_", D, header=False)
            st.caption("방문 월과 계절은 방문 날짜에서, 나이대는 2단계에서 입력한 내 나이에서 자동으로 정합니다. 동반자 나이는 입장료·이용 연령 확인에만 씁니다.")
        last = step == n
        with st.container(key="wiznav"):
            a, b = st.columns([1, 3.2])
            back = a.button("이전", key="m_prev", use_container_width=True, disabled=step == 1)
            nxt = b.button("추천 받기  ›" if last else "다음  ›", key="m_go" if last else "m_next", type="primary",
                           use_container_width=True)
    if back:
        ss["m_step"] = step - 1
        st.rerun()
    if nxt and not last:
        miss = ml_missing([step])
        clash = ml_rule_check() if step == 2 and not miss else ""
        if step == 2 and not miss and not clash and ml_ages_missing():     # 인원·동반이 맞을 때만 나이 확인
            miss = [ml_ages_missing().rstrip(".")]
        if miss:
            st.warning("아직 고르지 않은 항목이 있어요: " + " / ".join(miss))
        elif clash:
            st.warning(clash)
        else:
            ss["m_step"] = step + 1
            st.rerun()
    if nxt and last:
        miss = ml_missing(list(ML_REQ))
        if not miss and not ml_rule_check() and ml_ages_missing():
            miss = [ml_ages_missing().rstrip(".") + "(2단계)"]
        if miss:
            st.error("앞 단계에서 고르지 않은 항목이 있어요: " + " / ".join(miss))
        elif run_and_store("ml", "ml_res", cond_get("m_"), ml_model_input()):
            ss["m_step"] = n + 1
            st.rerun()


ACT_META = {"자연경관": ":material/landscape:", "트레킹": ":material/hiking:", "박물관·테마공원": ":material/museum:",
            "해변활동": ":material/beach_access:", "식도락": ":material/restaurant:", "레포츠": ":material/kayaking:",
            "기타": ":material/more_horiz:"}


def act_summary(c, acts, only):
    pills = [c["origin"], c["date"].strftime("%m월 %d일"), " · ".join(acts), only and "선택한 활동만"]
    extra = [x for x in [c["time_mode"] != "입력 안 함" and f"{c['time_mode']} {c['time'].strftime('%H:%M')}",
                         c["companions"] and "함께: " + ", ".join(c["companions"]),
                         c["budget"] != "제한 없음" and c["budget"], c["amen"] and "편의시설: " + ", ".join(c["amen"]),
                         c["wx_preset"] and f"날씨 가정: {c['wx_preset']}"] if x]
    st.markdown('<div class="sumbar">' + "".join(f'<span class="pill">{esc(x)}</span>' for x in pills + extra if x) + "</div>",
                unsafe_allow_html=True)


def page_act():
    """활동 선택 추천 — 한 화면(단계 없음). 여행 취향 맞춤 추천과 같은 카드 디자인"""
    core = load_core()
    D, origins, ss = core["D"], core["origins"], st.session_state
    cond_init("a_", origins)
    ss.setdefault("a_acts", [])                                     # 버튼으로 고르는 값(위젯 아님)
    ss.setdefault("a_only", False)
    ss.setdefault("a_view", "form")
    keep(["a_only", "a_n", "a_total"])
    classes = D["conf35"]["classes"]
    for a in classes:                                               # 카드 버튼 아이콘
        ML_META.setdefault(a, (ACT_META.get(a), a, ""))
    if ss["a_view"] == "result" and ss.get("act_res"):              # 결과: 추천 관광지 3곳
        c = cond_get("a_")
        with st.container(key="wizcard"):
            st.markdown(f'<div class="wq">{esc(c["origin"])} 주변 추천</div>', unsafe_allow_html=True)
            act_summary(c, list(ss.get("a_acts") or []), bool(ss.get("a_only")))
            with st.container(key="wiznav"):
                if st.button("조건 바꾸기", key="a_edit", icon=":material/tune:", use_container_width=True):
                    ss["a_view"] = "form"
                    st.rerun()
        render_personal(ss["act_res"], "act", refresh=lambda: run_and_store(
            "act", "act_res", cond_get("a_"), None, list(ss.get("a_acts") or []), bool(ss.get("a_only"))))
        return
    with st.container(key="wizcard"):
        st.markdown('<div class="wq">활동으로 찾기</div>'
                    '<div class="wd">출발지·날짜와 하고 싶은 활동을 고르면 근처 관광지를 추천합니다.</div>', unsafe_allow_html=True)
        render_where("a_", origins)
        wsub("하고 싶은 활동", "여러 개 선택 가능")
        grid_buttons("a_acts", classes, cols=2, multi=True)
        st.caption(" · ".join(f"{a}: {ACT_DESC.get(a, '')}" for a in classes))
        st.checkbox("선택한 활동만 추천(부족하면 3곳보다 적게 나옴)", key="a_only")
        wsub("여행 인원")
        choice("여행 인원", list(BAND_RANGE), "a_n")
        render_party_ages("a_")
        st.markdown('<div class="wline"></div>', unsafe_allow_html=True)
        qlabel("더 정확한 추천을 위한 옵션", required=False, hint="고르지 않아도 추천을 받을 수 있어요. 필요한 항목만 펼쳐 보세요.")
        render_details("a_", D, header=False)
        with st.container(key="wiznav"):
            go_ = st.button("추천 받기  ›", key="a_go", type="primary", use_container_width=True)
    if go_ and party_ages_missing("a_"):
        st.warning("아직 고르지 않은 항목이 있어요: " + party_ages_missing("a_").rstrip("."))
        go_ = False
    if go_ and run_and_store("act", "act_res", cond_get("a_"), None, list(ss.get("a_acts") or []), bool(ss.get("a_only"))):
        ss["a_view"] = "result"
        st.rerun()


def page_recommend():
    hero("관광지 추천", "추천 방식을 고르고 조건을 입력하면 근처의 대체 여행지 3곳을 추천합니다.")
    ss = st.session_state
    if ss.get("rec_mode") not in MODES:
        ss["rec_mode"] = ss.get("_mode_last") if ss.get("_mode_last") in MODES else MODES[1]
    with st.container(key="modepick"):                              # 한 줄 전환 스위치(고른 칸만 흰 바탕으로 떠 보임)
        cols = st.columns(len(MODES), gap="small")
        for i, (m, col) in enumerate(zip(MODES, cols)):
            with col.container(key="mode_on" if ss["rec_mode"] == m else f"mode_{i}"):
                st.button(m, key=f"modebtn_{i}", icon=MODE_ICON[m], use_container_width=True,
                          on_click=lambda m=m: st.session_state.update(rec_mode=m))
    mode = ss["rec_mode"]
    ss["_mode_last"] = mode
    st.caption(MODE_INFO[mode][2])
    miss = missing_files(CORE_FILES)
    if mode == "기본 추천":
        page_basic()
        return
    if miss:
        st.error("개인 맞춤 추천에 필요한 파일이 없습니다: " + ", ".join(miss))
        return
    if mode == "여행 취향 맞춤 추천":           # 식(a if b else c)으로 쓰면 Streamlit이 반환값 None을 화면에 쓴다
        page_ml()
    else:
        page_act()


def load_summary():
    p = APP_DIR / "app_v2_분석요약.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


# ─────────────────────────────────────────────────────────────
# 평가(의견) — 구글 스프레드시트에 저장. Secrets: GCP_SERVICE_ACCOUNT_JSON, FEEDBACK_SHEET_ID
#   시트 열: 작성시각 | 닉네임 | 만족도 | 방문의향 | 사용방식 | 의견 | 공개(Y/N) — 관리자가 '공개'를 N으로 바꾸거나 행을 지우면 숨김
# ─────────────────────────────────────────────────────────────
FB_COLS = ["작성시각", "닉네임", "만족도", "방문의향", "사용방식", "의견", "공개", "글번호", "비밀번호", "수정시각"]
FB_SAT = ["매우 불만족", "불만족", "보통", "만족", "매우 만족"]
FB_VISIT = ["전혀 없음", "없음", "보통", "있음", "매우 있음"]
FB_ID_COL = FB_COLS.index("글번호") + 1                      # 시트의 열 번호(1부터)


def fb_ready():
    return bool(secret("GCP_SERVICE_ACCOUNT_JSON") and secret("FEEDBACK_SHEET_ID"))


@st.cache_resource(show_spinner=False)
def fb_sheet():
    """구글 시트 첫 번째 탭(서비스 계정 인증). 머리글이 없거나 예전 머리글이면 새 머리글로 맞춘다."""
    import gspread
    from google.oauth2.service_account import Credentials
    info = json.loads(secret("GCP_SERVICE_ACCOUNT_JSON"))
    creds = Credentials.from_service_account_info(info, scopes=["https://www.googleapis.com/auth/spreadsheets"])
    ws = gspread.authorize(creds).open_by_key(secret("FEEDBACK_SHEET_ID")).sheet1
    head = ws.row_values(1)
    if not head:
        ws.append_row(FB_COLS)
    elif head[:len(FB_COLS)] != FB_COLS and head == FB_COLS[:len(head)]:   # 열이 추가된 경우 머리글만 늘린다
        ws.update(range_name="A1", values=[FB_COLS])
    return ws


def fb_hash(pw, salt):
    """비밀번호는 원문을 저장하지 않고 소금(글번호)을 섞은 해시만 저장"""
    import hashlib
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 100_000).hex()


@st.cache_data(ttl=60, show_spinner=False)
def fb_rows():
    """공개 의견만, 최신순 (1분 보관). 비밀번호 열은 화면 쪽으로 넘기지 않는다."""
    vals = fb_sheet().get_all_values()
    if len(vals) <= 1:
        return pd.DataFrame(columns=[c for c in FB_COLS if c != "비밀번호"])
    df = pd.DataFrame([(r + [""] * len(FB_COLS))[:len(FB_COLS)] for r in vals[1:]], columns=FB_COLS)
    df = df[df["공개"].str.upper().ne("N")].drop(columns=["비밀번호"])
    return df.iloc[::-1].reset_index(drop=True)


def fb_find(ws, pid):
    """글번호 → 시트 행 번호(없으면 None)"""
    ids = ws.col_values(FB_ID_COL)
    return ids.index(pid) + 1 if pid and pid in ids else None


def fb_check(ws, pid, pw):
    """→ (행 번호, 문제 문장). 비밀번호가 맞을 때만 행 번호를 돌려준다."""
    row = fb_find(ws, pid)
    if row is None:
        return None, "의견을 찾지 못했어요. 이미 지워졌을 수 있어요."
    saved = (ws.row_values(row) + [""] * len(FB_COLS))[FB_COLS.index("비밀번호")]
    if not saved:
        return None, "비밀번호 없이 남긴 예전 의견이라 수정·삭제할 수 없어요."
    if fb_hash(pw, pid) != saved:
        return None, "비밀번호가 맞지 않아요."
    return row, ""


def fb_clean(t, n):
    """개인정보로 보이는 부분(전화번호·이메일) 가리기, 길이 제한"""
    t = re.sub(r"\s+", " ", str(t or "")).strip()[:n]
    t = re.sub(r"0\d{1,2}[-. ]?\d{3,4}[-. ]?\d{4}", "(개인정보 가림)", t)
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "(개인정보 가림)", t)
    return t


def fb_pw_ok(pw):
    return bool(re.fullmatch(r"\d{4,8}", pw or ""))


def page_feedback():
    st.markdown('<div class="wq">추천은 어떠셨나요?</div><div class="wd">남겨 주신 의견은 서비스 개선에 쓰이며, '
                '아래 목록에 다른 이용자에게도 공개됩니다.</div>', unsafe_allow_html=True)
    if not fb_ready():
        st.info("의견 저장소가 아직 연결되지 않았습니다. 관리자가 연결하면 의견을 남길 수 있습니다.")
        return
    if st.session_state.get("fb_flash"):
        st.success(st.session_state.pop("fb_flash"))
    with st.form("feedback", clear_on_submit=True), st.container(key="fbpick"):
        sat = st.radio("추천 결과 만족도", FB_SAT, index=None, horizontal=True,   # 미리 골라 두지 않는다
                       format_func=lambda x: f"{'★' * (FB_SAT.index(x) + 1)} {x}")
        visit = st.radio("추천받은 곳에 가 볼 의향", FB_VISIT, index=None, horizontal=True)
        used = st.multiselect("사용한 추천 방식", MODES)
        a, b = st.columns(2)
        nick = a.text_input("닉네임(선택)", max_chars=20, placeholder="비워 두면 '여행자'")
        pw = b.text_input("비밀번호(숫자 4~8자리, 수정·삭제할 때 필요)", type="password", max_chars=8)
        txt = st.text_area("한 줄 의견(선택) — 이름·연락처 등 개인정보는 적지 마세요", max_chars=300)
        ok = st.form_submit_button("의견 남기기", type="primary", use_container_width=True)
    if ok:
        last = st.session_state.get("fb_last", 0.0)
        if sat is None or visit is None:
            st.warning("만족도와 방문 의향을 골라 주세요.")
        elif not fb_pw_ok(pw):
            st.warning("비밀번호를 숫자 4~8자리로 입력해 주세요. 나중에 수정·삭제할 때 필요해요.")
        elif time.time() - last < 60:
            st.warning("의견은 1분에 한 번만 남길 수 있어요.")
        else:
            import secrets as _sec
            pid = _sec.token_hex(4)
            row = [rc.rc_now().strftime("%Y-%m-%d %H:%M"), fb_clean(nick, 20) or "여행자", str(FB_SAT.index(sat) + 1),
                   str(FB_VISIT.index(visit) + 1), ", ".join(used), fb_clean(txt, 300), "Y", pid, fb_hash(pw, pid), ""]
            try:
                fb_sheet().append_row(row, value_input_option="RAW")
                st.session_state["fb_last"] = time.time()
                st.session_state["fb_mine"] = pid
                fb_rows.clear()
                st.success("의견이 등록되었습니다. 고맙습니다!")
            except Exception as e:
                st.error(f"의견을 저장하지 못했습니다({type(e).__name__}). 잠시 뒤 다시 시도해 주세요.")
    try:
        df = fb_rows()
    except Exception as e:
        st.caption(f"의견 목록을 불러오지 못했습니다({type(e).__name__}).")
        return
    if df.empty:
        st.caption("아직 남겨진 의견이 없어요. 첫 의견을 남겨 주세요.")
        return
    sat_n = pd.to_numeric(df["만족도"], errors="coerce")
    vis_n = pd.to_numeric(df["방문의향"], errors="coerce")
    a, b, c = st.columns(3)
    a.metric("의견 수", f"{len(df)}개")
    b.metric("평균 만족도", f"{sat_n.mean():.1f} / 5" if sat_n.notna().any() else "-")
    c.metric("방문 의향(있음 이상)", f"{(vis_n >= 4).mean():.0%}" if vis_n.notna().any() else "-")
    st.caption("앱 이용자가 남긴 의견이라 표본이 작고 치우칠 수 있습니다.")
    st.markdown('<div class="wsub">다른 여행자들의 의견</div>', unsafe_allow_html=True)
    rows = ""
    for _, r in df.head(20).iterrows():
        n = pd.to_numeric(r["만족도"], errors="coerce")
        stars = "★" * int(n) + "☆" * (5 - int(n)) if pd.notna(n) and 1 <= n <= 5 else ""
        edited = " · 수정됨" if known(r.get("수정시각")) else ""
        rows += (f'<div class="fb"><div class="fbh"><b>{esc(r["닉네임"])}</b> <span class="star">{stars}</span>'
                 f'<span class="d">{esc(r["작성시각"])}{edited}</span></div>'
                 + (f'<div>{esc(r["의견"])}</div>' if known(r["의견"]) else "") + "</div>")
    st.markdown(f'<div class="icard">{rows}</div>', unsafe_allow_html=True)
    fb_edit(df)


def fb_edit(df):
    """내 의견 수정·삭제 — 글을 고르고 등록할 때 정한 비밀번호를 넣는다(로그인 없음)"""
    mine = df[df["글번호"].astype(str).str.len() > 0].head(50)
    if mine.empty:
        return
    with st.expander("내 의견 수정·삭제"):
        label = {r["글번호"]: f'{r["닉네임"]} · {r["작성시각"]} · {short(r["의견"] or "(의견 없음)", 24)}' for _, r in mine.iterrows()}
        ids = list(label)
        default = ids.index(st.session_state["fb_mine"]) if st.session_state.get("fb_mine") in ids else 0
        with st.form("fb_edit"):
            pid = st.selectbox("의견 고르기", ids, index=default, format_func=lambda k: label[k])
            pw = st.text_input("등록할 때 정한 비밀번호", type="password", max_chars=8)
            act = st.radio("할 일", ["수정", "삭제"], horizontal=True)
            st.caption("수정할 때만 아래 칸을 씁니다.")
            a, b = st.columns(2)
            sat = a.radio("만족도(수정)", FB_SAT, index=None, key="fbe_sat")
            visit = b.radio("방문 의향(수정)", FB_VISIT, index=None, key="fbe_visit")
            txt = st.text_area("의견(수정)", max_chars=300, key="fbe_txt")
            go_ = st.form_submit_button("확인")
        if go_:
            tries = st.session_state.get("fb_tries", 0)
            if tries >= 5:
                st.error("비밀번호를 여러 번 틀려서 잠시 수정·삭제를 막았어요. 새로고침 후 다시 시도해 주세요.")
                return
            if act == "수정" and (sat is None or visit is None):
                st.warning("수정할 만족도와 방문 의향을 골라 주세요.")
                return
            try:
                ws = fb_sheet()
                row, msg = fb_check(ws, pid, pw or "")
                if row is None:
                    st.session_state["fb_tries"] = tries + (msg == "비밀번호가 맞지 않아요.")
                    st.warning(msg)
                    return
                if act == "삭제":
                    ws.delete_rows(row)
                    st.session_state["fb_flash"] = "의견을 삭제했어요."
                else:
                    ws.update(range_name=f"C{row}:F{row}", values=[[str(FB_SAT.index(sat) + 1), str(FB_VISIT.index(visit) + 1),
                                                                   mine.loc[mine["글번호"] == pid, "사용방식"].iloc[0], fb_clean(txt, 300)]])
                    ws.update(range_name=f"J{row}", values=[[rc.rc_now().strftime("%Y-%m-%d %H:%M")]])
                    st.session_state["fb_flash"] = "의견을 수정했어요."
                st.session_state["fb_tries"] = 0
                fb_rows.clear()
            except Exception as e:
                st.error(f"처리하지 못했습니다({type(e).__name__}). 잠시 뒤 다시 시도해 주세요.")
                return
            st.rerun()                                        # 목록을 새로 그린다(예외 처리 밖에서 호출)


SOURCES_DEFAULT = [
    ["관광지 사진", "한국관광공사 TourAPI(국문 관광정보 서비스)", "공공누리 제1유형·제3유형(출처표시). 제3유형 사진은 자르거나 바꾸지 않고 원래 비율로 보여 줍니다."],
    ["관광지 상세 정보", "한국관광공사 TourAPI · 비짓제주 · 관광공사 반려동물 동반여행 정보", "운영시간·입장료·편의시설(확인 날짜는 각 관광지 상세 정보에 표시)"],
    ["관광수요", "티맵 내비게이션 관광지 도착 수", "후보 선정·관광수요 여유 점수"],
    ["여행자 특성", "2024·2025 제주 방문관광객 실태조사", "활동 선호 예측 모델 학습(앱에서는 재학습 없음)"],
    ["날씨·기상특보", "Open-Meteo · 기상청 기상특보(공공데이터포털)", "방문일 예보·현재 날씨·특보"],
    ["교통·지도", "네이버 Directions API · OpenStreetMap", "자동차 경로·현재 교통 · 지도 바탕(© OpenStreetMap contributors)"]]


def icard(title, body_html):
    st.markdown(f'<div class="icard"><div class="t">{esc(title)}</div>{body_html}</div>', unsafe_allow_html=True)


def paras(text):
    return "".join(f"<p>{esc(x)}</p>" for x in str(text).split("\n\n") if x.strip())


def page_about():
    hero("서비스 소개", "만든 이유, 이용 방법, 추천 방식, 데이터 출처, 개인정보 처리 방식을 안내합니다.")
    S = load_summary() or {}
    t1, t2, t3, t4 = st.tabs(["서비스 소개", "데이터·출처", "개인정보", "평가"])
    with t1:
        for h, body in S.get("소개", []):
            icard(h, paras(body))
    with t2:
        src = S.get("자료출처") if isinstance(S.get("자료출처"), list) else SOURCES_DEFAULT
        icard("사진·자료 출처와 이용 조건",
              '<ul class="src">' + "".join(f"<li><b>{esc(a)}</b> {esc(b)}<span>{esc(c)}</span></li>" for a, b, c in src) + "</ul>"
              + '<p class="note">관광지 사진: 한국관광공사 TourAPI(공공누리 제1·3유형). 각 사진에도 출처와 유형을 표시합니다. '
                '공공기관이 이 서비스를 후원하거나 특별한 관계가 있다는 뜻은 아닙니다.</p>')
        st.markdown('<div class="wsub">사용한 데이터</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(S.get("데이터API", [])), hide_index=True, use_container_width=True)
        with st.expander("서버 설정 상태(관리용)"):
            st.markdown("**API 상태(이 서버의 설정 여부만 표시, 키 값은 표시하지 않음)**")
            st.dataframe(pd.DataFrame([
                ("네이버 Directions", "설정됨" if secret("NAVER_CLIENT_ID") and secret("NAVER_CLIENT_SECRET") else "설정 안 됨 → 분석 기준 시간 사용"),
                ("공공데이터포털(기상청 특보)", "설정됨" if secret("TOUR_API_KEY") else "설정 안 됨 → 특보 '조회 실패(인증키 없음)'"),
                ("Open-Meteo", "인증키 필요 없음")], columns=["API", "상태"]), hide_index=True, use_container_width=True)
            miss = missing_files(CORE_FILES)
            st.markdown("**앱 필요 파일**")
            st.dataframe(pd.DataFrame([(f, "있음" if f not in miss else "없음") for f in CORE_FILES], columns=["파일", "상태"]),
                         hide_index=True, use_container_width=True)
            if not miss:
                st.caption(f"데이터 버전 {load_core()['D']['version']} · 37단원 상세 정보 확인 날짜는 추천 카드의 상세 정보에 표시합니다.")
    with t3:
        icard("개인정보는 이렇게 다뤄요", "<ul>" + "".join(f"<li>{esc(n)}</li>" for n in S.get("개인정보", [])) + "</ul>")
    with t4:
        with st.container(key="wizcard"):
            page_feedback()


# ─────────────────────────────────────────────────────────────
# 8. 실행
# ─────────────────────────────────────────────────────────────
with st.container(key="topnav"):
    _a = st
    _a.markdown('<a class="brand" href="./" target="_self" title="처음 화면으로"><span class="logo">' + svg_icon(ICON["logo"], 20) + '</span>'   # 로고를 누르면 홈
                '<span class="nm"><small>JEJU SMART TRAVEL 2.0</small><span>제주 숨은 여행지 찾기</span></span></a>',
                unsafe_allow_html=True)    # 링크 안에는 span만(div를 넣으면 Streamlit이 링크를 풀어 모양이 깨짐)
PAGES = {"홈": page_home, "관광지 추천": page_recommend, "서비스 소개 및 평가": page_about}
_icons = {"홈": ":material/home:", "관광지 추천": ":material/travel_explore:", "서비스 소개 및 평가": ":material/info:"}
_urls = {"홈": "home", "관광지 추천": "recommend", "서비스 소개 및 평가": "about"}
try:                                                                # 웹사이트처럼 화면 맨 위 머리줄의 메뉴(Streamlit 기본 기능)
    _pages = {t: st.Page(f, title=t, icon=_icons[t], url_path=_urls[t], default=(t == "홈")) for t, f in PAGES.items()}
    _pg = st.navigation(list(_pages.values()), position="top")
except (TypeError, AttributeError):                                 # 상단 메뉴를 지원하지 않는 버전이면 구획 버튼 메뉴
    _pg = None
if _pg is not None:
    _goto = st.session_state.pop("_goto", None)
    if _goto in _pages and _goto != _pg.title:
        st.switch_page(_pages[_goto])
    st.session_state["menu"] = _pg.title
    _pg.run()
else:
    _seg = getattr(st, "segmented_control", None)
    st.session_state.pop("_goto", None)
    _m = (_seg("메뉴", MENU, key="menu", label_visibility="collapsed") if _seg else
          st.radio("메뉴", MENU, key="menu", horizontal=True, label_visibility="collapsed"))
    PAGES[_m or "홈"]()
st.markdown('<div class="foot">제주 숨은 여행지 찾기 2.0 · JEJU SMART TRAVEL 2.0<br>'
            '2026 제주 관광 데이터 활용사례 공모전 출품작 · 추천은 데이터 기반 후보이며 운영·안전 정보는 방문 전 공식 안내를 확인하세요.<br>'
            '관광지 사진·정보: 한국관광공사 TourAPI(공공누리) · 날씨: Open-Meteo · 지도: OpenStreetMap</div>', unsafe_allow_html=True)
