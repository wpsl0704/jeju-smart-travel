"""recommend_core.py — 제주 대체 관광지 추천 공통 모듈 (노트북 37단원 검증과 Streamlit 앱이 같은 함수를 사용)
저장된 파일만 읽는다. API 호출 없음. 학습 모델·가중치(0.25/0.25/0.5)·경로 거리·추천 점수 계산은 바꾸지 않는다.
읽는 파일: 35_app_후보쌍.csv, 35_app_설정.json, 37_관광지_환경및편의시설.csv, 37_관광지_분류기준.json,
          37_상황별_추천설정.json, 37-2_상세정보_구조화.csv
원칙: 확인되지 않은 값은 '미확인'으로 두고, 필수 조건(무료만·예산·필수 편의시설)을 충족한 것으로 보지 않는다.
v2(37-2 (6)): rc_load(base, "v2")로 반려동물 동반여행·비짓제주 태그를 반영한 _v2 파일을 읽는다(기본값 v1은 이전 검증 기록 재현용).
v3(37-2 (7)): 어르신·접근성 정보를 보완한 _v3 파일. rc_load(base, "v3") 또는 "auto"(가장 최신 버전).
37-7 (3) 개정: 입장료(시설 연령 기준·이용권별·예산 3종), 기상특보(특보/특보 없음/조회 실패, KST, 예비특보 날짜·시간대,
  폭풍해일 해안 제한, 여행 자제 안내 우선), 반려동물 조건 필터, 도착 예정 시각·관람 가능 시간·사전 예약, 입력 검사, 모델 연결.
API를 부르는 함수는 rc_kma_get(특보 현황)뿐이다. 캐시는 부르는 쪽에서 관리한다 —
  노트북: 저장된 원본(37_raw·new_api.sqlite)을 재현용으로 다시 읽음 / 앱: st.cache_data(ttl=RC_APP_TTL)로 짧게 보관하고,
  조회시각이 오래된 결과는 rc_weather_info가 '조회 실패(오래된 조회 결과)'로 바꿔 쓰지 않는다.
앱(app_v2.py) 연결 개정 — recommend_core_v3.py 원본은 그대로 두고 이 파일만 고쳤다. 추천 점수·가중치·후보·모델은 그대로다.
  · 예외 처리: 운영시간 규칙이 빈 경우, 거리·예산의 무한대·참/거짓 값, 특보 조회시각 누락, 건조·황사 특보,
    반려동물 이동장 부정 표현·크기 제한 표현, 예산을 충족한 이용권 표시, 모델 입력 인원과 일행 인원, 예측 확률 검사
  · 앱 기능 연결: 활동 직접 선택 점수(rc_activity_proba)·선택 활동만 추천(activity_only), 편의시설 조건(rc_extra_options),
    방문일 예보 → 날씨 상황(37-3과 같은 기준: rc_wx_classify·rc_wx_summary·rc_wx_fetch)"""
import json, re, datetime as dt
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import holidays
    try:
        RC_HOL = holidays.KR(years=range(2025, 2031), language="ko")
    except (TypeError, NotImplementedError):
        RC_HOL = holidays.KR(years=range(2025, 2031))
except ImportError:
    RC_HOL = None

RC_NONE = "맑음·특이 없음"
RC_WX_UNKNOWN = "날씨 미확인"
# 기상청이 실제로 발표한 특보 → 37-3 날씨 상황 (발표 여부는 기상청 특보 API로 확인, 예보 판정과 따로 표시)
RC_KMA_MAP = {"강풍": ["강풍특보 수준"], "호우": ["호우특보 수준"], "대설": ["대설특보 수준"], "한파": ["한파특보 수준"],
              "태풍": ["강풍특보 수준", "호우특보 수준"], "폭염주의보": ["폭염특보 수준"], "폭염경보": ["폭염경보 수준"]}
RC_SEVERE = {"호우특보 수준": "호우", "강풍특보 수준": "강풍", "대설특보 수준": "대설"}
# 공식 통제 공지는 실내 여부와 관계없이 제외(37-3의 '실내 또는 ~' 규칙이 공지 있는 실내 시설을 통과시키던 문제 수정)
RC_NOTICE_ATTR = {"보통 비": "우천", "강한 비": "우천", "호우특보 수준": "우천", "강한 바람": "강풍", "강풍특보 수준": "강풍"}
RC_AGE_BAND = [("유아", 0, 2), ("어린이", 3, 12), ("청소년", 13, 18), ("성인", 19, 64), ("경로", 65, 200)]
RC_FEE_CAT = ["성인", "청소년", "어린이", "유아", "경로"]
RC_DET = ["사진URL", "사진URL_작은", "사진이용조건", "소개", "주소", "전화번호", "홈페이지",
          "운영시간_원문", "운영시간_상태", "상시개방", "운영시간_규칙", "운영시간_안내",
          "휴무_원문", "휴무_상태", "정기휴무_요일", "정기휴무_n번째", "휴무_고정일", "명절휴무", "공휴일이면_다음날휴무",
          "비정기휴무_안내", "입장료_원문", "입장료_상태", "무료입장"] + [f"요금_{k}" for k in RC_FEE_CAT] + \
         ["요금_연령기준", "무료조건", "요금_비고", "할인_안내", "사전예약", "확인날짜"]
RC_STAGES = [("수요 자료", "수요 자료 없음"), ("운영 필터", "운영제외사유"), ("거리", "거리제외사유"),
             ("날짜·시간", "운영시간제외사유"), ("날씨", "날씨제외사유"), ("동반자 조건", "동반제외사유"),
             ("요금", "요금제외사유")]


# ─────────────────────────────────────────────────────────────
# 1. 파일 읽기 (앱에서는 st.cache_data로 한 번만 읽는다)
# ─────────────────────────────────────────────────────────────
RC_SHOW = ["반려동물_조건", "반려동물_주의", "소요시간_비짓제주", "출처_반려동물", "출처_비짓제주", "출처_관광공사"]


def rc_load(base, version="v1"):
    """version: 'v1'(기본, 37-7 (4)·(5) 검증 기록과 같은 파일) / 'v2'(37-2 (6) 새 출처) /
    'v3'(37-2 (7) 어르신·접근성 보완 — 앱은 이것을 쓴다) / 'auto'(있는 것 중 가장 최신)"""
    base = Path(base)
    have = [v for v in ("v3", "v2") if (base / f"37_관광지_환경및편의시설_{v}.csv").exists()
            and (base / f"37_상황별_추천설정_{v}.json").exists()]
    if version == "auto":
        use = have[0] if have else "v1"
    elif version in ("v1", "v2", "v3"):
        use = version
    else:
        raise ValueError(f"version은 v1/v2/v3/auto: {version!r}")
    sfx = "" if use == "v1" else f"_{use}"
    pairs = pd.read_csv(base / "35_app_후보쌍.csv", encoding="utf-8-sig", dtype={"hubTatsCd": str, "출발코드": str})
    pairs["운영메모"] = pairs["운영메모"].fillna("")
    for m in range(1, 13):
        pairs[f"계절안내_{m}월"] = pairs[f"계절안내_{m}월"].fillna("")
    attr = pd.read_csv(base / f"37_관광지_환경및편의시설{sfx}.csv", encoding="utf-8-sig", dtype=str)
    for c in ["관광공사_매칭", "무장애정보"]:
        attr[c] = attr[c].eq("True")
    attr = attr.fillna({c: "미확인" for c in attr.columns if c in ("평탄산책로",)})
    det = pd.read_csv(base / "37-2_상세정보_구조화.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    det = det[["hubTatsCd"] + RC_DET].rename(columns={"확인날짜": "상세_확인날짜"})
    for c in ["상시개방", "공휴일이면_다음날휴무", "비정기휴무_안내"]:
        det[c] = det[c].eq("True")
    for k in RC_FEE_CAT:
        det[f"요금_{k}"] = pd.to_numeric(det[f"요금_{k}"], errors="coerce")
    for c, v in [("운영시간_규칙", "[]"), ("정기휴무_요일", "[]"), ("정기휴무_n번째", "[]"), ("휴무_고정일", "[]"),
                 ("무료조건", "[]"), ("운영시간_상태", "미확인"), ("휴무_상태", "미확인"), ("입장료_상태", "미확인"),
                 ("무료입장", "미확인")]:
        det[c] = det[c].replace("", v)
    clash = (set(det.columns) & set(attr.columns)) - {"hubTatsCd"}
    if clash:
        raise ValueError(f"속성 표와 상세 정보 표의 열 이름이 겹침: {clash}")
    conf37 = json.load(open(base / f"37_상황별_추천설정{sfx}.json", encoding="utf-8"))
    wx = conf37["날씨"]
    poi = attr.merge(det, on="hubTatsCd", how="left")
    for k, src in wx["속성출처"].items():
        poi[f"날씨_{k}"] = poi[src].map(wx["속성연결"][k]).fillna("미확인")
    return {"pairs": pairs, "poi": poi.set_index("hubTatsCd"),
            "conf35": json.load(open(base / "35_app_설정.json", encoding="utf-8")), "conf37": conf37,
            "cls": json.load(open(base / f"37_관광지_분류기준{sfx}.json", encoding="utf-8")), "version": use}


# ─────────────────────────────────────────────────────────────
# 2. 사용자 입력 정리
# ─────────────────────────────────────────────────────────────
def rc_age(v):
    """실제 나이(숫자) 또는 연령대 문자열 → 나이(숫자). '20대'~'50대'는 모두 성인 요금 구간이라 대표값을 쓰고,
    '19세 이하'·'60대 이상'처럼 요금 구간이 갈리는 연령대는 None(미확인)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.strip().isdigit()):
        return int(v)
    m = re.fullmatch(r"\s*(\d0)대\s*", str(v))
    return int(m.group(1)) + 5 if m and 20 <= int(m.group(1)) <= 50 else None


def rc_parse_date(d):
    if d is None or isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d))


def rc_parse_time(t):
    if t is None:
        return None
    if isinstance(t, (int, np.integer)):
        return int(t)
    if isinstance(t, dt.time):
        return t.hour * 60 + t.minute
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(t))         # '10:99', '12:-5', '9:5' 같은 형식은 막는다
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"시각 형식 오류: {t!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def rc_conditions(conf37, companions=(), intensity="상관없음", intensity_required=False, extra=None, ages=None,
                  party_ages=None):
    """37-4 동반자 조건 + (새로) 동반자 실제 나이: 가장 어린 사람 기준으로 최소 이용 연령을 확인"""
    cc = conf37["동반자"]
    base_age = {**cc["기준 나이"], **(ages or {})}
    raw = []
    for c in companions:
        for r in cc["동반자 조건"][c]:
            raw.append({"종류": r["종류"], "속성": r["속성"], "출처": c,
                        "허용": base_age[r["허용"]] if r["종류"] == "제외" else list(r["허용"])})
    known = [a for a in (party_ages or []) if a is not None]
    if known:
        raw.append({"종류": "제외", "속성": "최소연령", "허용": min(known), "출처": "동반자 나이"})
    if cc["활동 강도"].get(intensity):
        raw.append({"종류": "필수" if intensity_required else "선호", "속성": "활동강도",
                    "허용": cc["활동 강도"][intensity], "출처": f"활동 강도({intensity})"})
    opts = rc_extra_options(conf37)
    for name, kind in (extra or {}).items():
        e = opts[name]
        raw.append({"종류": kind, "속성": e["속성"], "허용": e["허용"], "출처": f"추가({name})"})
    out = {}
    for c in raw:
        key = (c["종류"], c["속성"])
        if key not in out:
            out[key] = {**c, "출처": [c["출처"]]}
            continue
        o = out[key]
        o["출처"].append(c["출처"])
        if c["종류"] == "필수":
            o["허용"] = [v for v in o["허용"] if v in c["허용"]]
        elif c["종류"] == "제외":
            o["허용"] = min(o["허용"], c["허용"])
        else:
            o["허용"] = [v for v in o["허용"] if v in c["허용"]] or o["허용"]
    must = {a for (k, a) in out if k == "필수"}
    conds = [o for (k, a), o in out.items() if not (k == "선호" and a in must)]
    for o in conds:
        o["출처"] = "·".join(dict.fromkeys(o["출처"]))
    return conds


# ─────────────────────────────────────────────────────────────
# 3. 단계별 판정 함수 (관광지 1곳 단위)
# ─────────────────────────────────────────────────────────────
def rc_ops(r, rule, conf, month, day=None, with_minor=None, unverified="제외", unknown="제외", year=None,
           user_minor=False):
    """35단원 운영 필터(rv_ops_filter와 같은 규칙) → (제외 사유 또는 None, 안내, 보조활동)"""
    st, act, sub = r["운영상태"], r["주활동"], r["보조활동"]
    note, why = [], None
    if act == "제외" or st in conf["exclude_status"]:
        why = "운영 중단·관광지 아님"
    if why is None and "운영월" in rule:
        if month in rule["운영월"]:
            pass
        elif month in rule.get("경계월", []):
            note.append("운영 시작·종료 시기라 개화·운영 여부를 확인하세요")
        else:
            why = "운영 기간 아님"
    if why is None and "장날" in rule:
        d1, d2 = rule["장날"]
        if day is None:
            note.append(f"5일장: 매월 {d1}·{d2}로 끝나는 날만 운영")
            if unknown == "제외":
                why = "방문 날짜 미상(장날 확인 불가)"
        elif day % 10 not in (d1 % 10, d2 % 10):
            why = "장날 아님"
    if why is None and "휴장기간" in rule:
        per_year = rule["휴장기간"]
        if year is not None and str(year) in per_year and day is not None:
            if any(tuple(s0) <= (month, day) <= tuple(e0) for s0, e0 in per_year[str(year)]):
                why = "정비 휴장 기간(공지 기준)"
        elif any(s0[0] <= month <= e0[0] for ps in per_year.values() for s0, e0 in ps):
            hist = ", ".join(f"{y}년 {s0[0]}/{s0[1]}~{e0[0]}/{e0[1]}" for y, ps in per_year.items() for s0, e0 in ps)
            note.append(f"정비 휴장 이력이 있는 달입니다({hist}). 방문 날짜의 운영 여부를 확인하세요")
            if unknown == "제외":
                why = "방문일 운영 여부 미상(정비 휴장 일정 미공지·날짜 미상)"
        if why is None and "안내" in rule:
            note.append(rule["안내"])
    if why is None and rule.get("성인전용"):
        if user_minor:
            why = "본인 연령 19세 이하(성인 전용)"
        elif with_minor:
            why = "미성년자 동반 불가(성인 전용)"
        elif with_minor is None:
            note.append("성인만 입장할 수 있습니다")
            if unknown == "제외":
                why = "동반자 연령 미상(성인 전용)"
    if why is None and "이용가능" in rule:
        if act in rule["제한활동"]:
            why = "주 활동이 제한됨(출입 제한)"
        else:
            if sub in rule["제한활동"]:
                sub = np.nan
            note.append(f"이용 가능: {rule['이용가능']} / 제한: {rule['이용제한']}")
    elif why is None and st == "출입제한":
        note.append(r["운영메모"])
    if why is None and st in conf["unverified_status"]:
        if unverified == "제외":
            why = "운영 상태 미확인"
        else:
            note.append("최근 운영 정보를 확인하지 못했습니다. 방문 전 운영 여부를 확인하세요")
    return why, " / ".join(n for n in note if isinstance(n, str) and n), sub


def rc_holiday_kind(d):
    if RC_HOL is None:
        return "미확인"
    name = RC_HOL.get(d) or ""
    if not name or re.search(r"대체|Alternative|Substitute", name, re.I):
        return None
    if not re.search(r"설날|추석|Korean New Year|Chuseok", name, re.I):
        return None
    return "연휴" if re.search(r"전날|다음날|연휴|preceding|second day|day before|day after", name, re.I) else "당일"


def rc_tm(s):
    h, m = map(int, s.split(":"))
    return h * 60 + m


def rc_open_window(row, d=None, minute=None):
    """37-2 (5) dt_open_status와 같은 규칙 → (운영 / 휴무 / 운영시간 외 / 입장 마감 후 / 미확인, 사유, 폐장 분)
    입장 마감은 '입장 마감 후' 판정에만 쓰고, 마지막 값(관람 가능 시간 계산용)은 그 시각에 적용되는 규칙의 폐장 시각(자정부터 분).
    일부 시설·구역만 운영 또는 휴무 정보가 있으면 '운영'으로 확정하지 않고 '미확인'으로 둔다."""
    notes, partial = [], []
    if d is not None:
        cs = row["휴무_상태"]
        if cs in ("미확인", "원문만"):
            return "미확인", "휴무일 정보 없음" if cs == "미확인" else f"휴무일 원문 확인 필요: {row['휴무_원문'][:40]}", None
        wd, nth = d.weekday(), (d.day - 1) // 7 + 1
        last = (d + dt.timedelta(days=7)).month != d.month
        weekly, nths = json.loads(row["정기휴무_요일"]), [tuple(x) for x in json.loads(row["정기휴무_n번째"])]
        fixed = [tuple(x) for x in json.loads(row["휴무_고정일"])]
        shift = bool(row["공휴일이면_다음날휴무"])
        if shift and RC_HOL is None:
            return "미확인", "정기 휴무일과 공휴일이 겹치는지 판단 불가(holidays 패키지 없음)", None
        is_hol = (lambda x: x in RC_HOL) if RC_HOL is not None else (lambda x: False)
        hit = (wd in weekly and not (shift and is_hol(d))) or (nth, wd) in nths or (last and (-1, wd) in nths) \
            or (d.month, d.day) in fixed
        if shift and not hit and not is_hol(d):
            p = d - dt.timedelta(days=1)
            while is_hol(p) and p.weekday() not in weekly:
                p -= dt.timedelta(days=1)
            hit = p.weekday() in weekly and is_hol(p) and p != d
        if hit and cs == "구조화":
            return "휴무", f"정기 휴무: {row['휴무_원문'][:40]}", None
        if hit:
            partial.append(f"일부 구역 휴무 가능: {row['휴무_원문'][:40]}")
        elif cs == "일부":
            partial.append(f"휴무 정보 일부만 확인: {row['휴무_원문'][:40]}")
        if row["명절휴무"]:
            hk = rc_holiday_kind(d)
            if hk == "미확인":
                return "미확인", "명절 휴무 판단 불가(holidays 패키지 없음)", None
            if hk and (row["명절휴무"] == "연휴" or hk == "당일"):
                return "휴무", f"명절 휴무: {row['휴무_원문'][:40]}", None
        if row["비정기휴무_안내"]:
            notes.append("비정기 휴무 안내 있음")
    if minute is not None:
        hs, rules = row["운영시간_상태"], json.loads(row["운영시간_규칙"])
        if hs in ("미확인", "원문만"):
            return "미확인", "운영시간 정보 없음" if hs == "미확인" else f"운영시간 원문 확인 필요: {row['운영시간_원문'][:40]}", None
        if row["상시개방"] and not rules:
            return "운영", " / ".join(notes + ["상시 개방"]), None
        if not rules:                                 # 구조화로 표시됐지만 해석된 시간 규칙이 없음 → 판단하지 않음
            return "미확인", f"운영시간 해석 규칙 없음: {row['운영시간_원문'][:40]}", None
        m = d.month if d is not None else None
        wd = d.weekday() if d is not None else None
        app = [r for r in rules if (r["월"] is None or (m is not None and m in r["월"]))
               and (r["요일"] is None or (wd is not None and wd in r["요일"]))]
        if hs == "일부" or not app:
            lo = max(rc_tm(r["시작"]) for r in rules)
            hi = min(rc_tm(r["입장마감"] or r["종료"]) for r in rules)   # 입장 가능 범위(공통)
            close = min(rc_tm(r["종료"]) for r in rules)                 # 폐장(공통)
            if lo <= minute < hi:
                if hs == "일부":                       # 일부 시설·구역 운영시간만 확인 → 전체 운영으로 확정하지 않음
                    return "미확인", " / ".join(notes + partial + [f"일부 시설 운영시간만 확인: {row['운영시간_원문'][:40]}"]), close
                if partial:
                    return "미확인", " / ".join(notes + partial), close
                return "운영", " / ".join(notes + ["모든 운영시간 규칙에서 공통으로 열린 시간"]), close
            return "미확인", f"해당 날짜에 적용되는 운영시간을 특정할 수 없음: {row['운영시간_원문'][:40]}", None
        res = []
        for r in app:
            start, end, lastin = rc_tm(r["시작"]), rc_tm(r["종료"]), r["입장마감"]
            if minute < start or minute >= end:
                res.append(("운영시간 외", f"운영 {r['시작']}~{r['종료']}", None))
            elif lastin and minute >= rc_tm(lastin):
                res.append(("입장 마감 후", f"입장 마감 {lastin}", None))
            else:
                res.append(("운영", "", end))
        if not any(x[0] == "운영" for x in res):
            return res[0]
        close = max(x[2] for x in res if x[0] == "운영")
        if row["운영시간_안내"]:
            notes.append(row["운영시간_안내"])
        if partial:
            return "미확인", " / ".join(notes + partial), close
        return "운영", " / ".join(notes), close
    if partial:
        return "미확인", " / ".join(notes + partial), None
    return "운영", " / ".join(notes), None


def rc_open_status(row, d=None, minute=None):
    """(이전 형식 유지) → (판정, 사유)"""
    return rc_open_window(row, d, minute)[:2]


def rc_age_free(a, rules):
    for r in rules:
        k, v = r["종류"], r["값"]
        if (k == "개월미만" and 12 * a + 11 < v) or (k == "개월이하" and 12 * a + 11 <= v) or \
                (k == "세이하" and a <= v) or (k == "세미만" and a < v) or (k == "세이상" and a >= v):
            return True
    return False


RC_FEE_LABEL = {"성인": r"성인|일반|어른|대인", "청소년": r"청소년|중\s*·?\s*고생|중고생|중학생|고등학생",
                "어린이": r"어린이|소인|초등학생|아동", "유아": r"유아|미취학", "경로": r"경로|노인|어르신"}
RC_SCHOOL = {"초등": (7, 12), "중학": (13, 15), "고등": (16, 18), "중·고": (13, 18), "중고": (13, 18), "미취학": (0, 6)}
RC_MONEY = r"\d{1,3}(?:,\d{3})+|\d{3,6}"
RC_DISC_WORD = r"장애인|국가유공자|유공자|도민|기초생활|수급자|다자녀|군인|경로우대|임산부|단체"


def rc_band_text(s):
    """괄호 안 연령 문구 → (최소 나이, 최대 나이, 근거). 개월·학년 기준은 만 나이로 환산(추정)한다. 해석 못 하면 None."""
    s = s.replace(" ", "").replace("만", "")
    yr = lambda v, u: int(v) // 12 if u == "개월" else int(v)
    m = re.search(r"(\d+)(세|개월)?~(\d+)(세|개월)(이하|미만|까지)?", s)
    if m:
        u1, u2 = m.group(2) or m.group(4), m.group(4)
        hi = yr(m.group(3), u2) - (1 if m.group(5) == "미만" and u2 == "세" else 0)
        return (yr(m.group(1), u1), hi, "개월 기준을 나이로 환산(추정)" if "개월" in (u1, u2) else "시설 기준")
    m = re.search(r"(\d+)(세|개월)~(초등|중학|고등|중·고|중고)", s)
    if m:
        return (yr(m.group(1), m.group(2)), RC_SCHOOL[m.group(3)][1], "학년 기준을 나이로 환산(추정)")
    m = re.search(r"(\d+)(세|개월)(이상|부터)", s)
    if m:
        return (yr(m.group(1), m.group(2)), 200, "개월 기준을 나이로 환산(추정)" if m.group(2) == "개월" else "시설 기준")
    m = re.search(r"(\d+)(세|개월)(이하|미만)", s)
    if m:
        hi = yr(m.group(1), m.group(2)) - (1 if m.group(3) == "미만" and m.group(2) == "세" else 0)
        return (0, hi, "개월 기준을 나이로 환산(추정)" if m.group(2) == "개월" else "시설 기준")
    for k, (a, b) in RC_SCHOOL.items():
        if k in s:
            return (a, b, "학년 기준을 나이로 환산(추정)")
    return None


def rc_fee_parse(raw):
    """입장료 원문 → 이용권별 요금표. [개인]·[단체]처럼 대괄호로 나뉜 원문에서 단체·도민·외국인·야간은 뺀다.
    결과: [{"이용권", "요금": {구분: 금액}, "연령": {구분: (최소, 최대, 근거)}}], 할인·무료 대상 문구"""
    t = str(raw or "").replace("：", ":")
    if not re.search(RC_MONEY, t):
        return [], []
    parts = re.split(r"\[([^\]]+)\]", t)
    blocks = [("기본", parts[0])] + list(zip(parts[1::2], parts[2::2]))
    out = []
    sep = r"\s*(?:[/,·]|\s및\s)\s*"
    pair = rf"((?:[가-힣]+\s*(?:\([^)]*\))?{sep})*[가-힣]+\s*(?:\([^)]*\))?)\s*[:\-]?\s*({RC_MONEY})\s*원"
    for hdr, body in blocks:
        if re.search(r"단체|도민|외국인|야간", hdr):
            continue
        body = re.split(r"단체\s*\(", body)[0]
        fee, band = {}, {}
        for grp, amt in re.findall(pair, body):
            for lab in re.split(sep, grp):
                lab = lab.strip()
                m = re.match(r"([가-힣]+)\s*(?:\(([^)]*)\))?", lab)
                if not m:
                    continue
                for cat, pat in RC_FEE_LABEL.items():
                    if re.fullmatch(pat, m.group(1)) and cat not in fee:
                        fee[cat] = int(amt.replace(",", ""))
                        if m.group(2):
                            b = rc_band_text(m.group(2))
                            if b:
                                band[cat] = b
        if fee:
            name = "개인" if hdr == "기본" or re.search(r"개인|일반", hdr) else hdr.strip()
            if out and name == "개인" and out[-1]["이용권"] == "개인":
                out[-1]["요금"].update({k: v for k, v in fee.items() if k not in out[-1]["요금"]})
                out[-1]["연령"].update({k: v for k, v in band.items() if k not in out[-1]["연령"]})
            else:
                out.append({"이용권": name, "요금": fee, "연령": band})
    disc = sorted(set(re.findall(RC_DISC_WORD, t)) - {"단체"})
    return out, disc


def rc_person_cat(a, band):
    """나이 → (요금 구분, 근거). 시설이 정한 연령 구간을 먼저 쓰고, 없으면 일반 연령 구분(예상)."""
    hit = [c for c, (lo, hi, _) in band.items() if lo <= a <= hi]
    if len(hit) == 1:
        return hit[0], band[hit[0]][2]
    if len(hit) > 1:
        return None, "시설 연령 구간이 겹침"
    if band and a > max(hi for _, hi, _ in band.values()) and a < 65 and "성인" not in band:
        return "성인", "시설 기준"                      # 시설이 정한 어린이·청소년 구간보다 나이가 많고 경로 나이 전 → 성인
    cat = next(c for c, lo, hi in RC_AGE_BAND if lo <= a <= hi)
    if cat in band:                                   # 시설 기준상 이 구분이 아닌데 일반 구분으로는 해당 → 판단 불가
        return None, f"{a}세가 시설 연령 구간 밖"
    return cat, "일반 연령 구분"


def rc_fee_detail(row, ages):
    """일행 나이 → 이용권별 요금. 반환: {"상태", "이용권": [{이름, 총액, 1인평균, 개인최대, 내역, 상태}], "안내"}.
    상태: 확인(무료) / 확인(시설 연령 기준) / 예상 요금(…) / 계산 불가(…). 금액을 모르면 무료로 보지 않는다."""
    base = {"상태": "", "이용권": [], "안내": ""}
    if row["무료입장"] == "무료":
        return {**base, "상태": "확인(무료)", "이용권": [{"이름": "무료", "총액": 0, "1인평균": 0, "개인최대": 0,
                                                       "내역": "무료", "상태": "확인(무료)"}]}
    if row["무료입장"] == "미확인" or row["입장료_상태"] not in ("구조화", "일부"):
        return {**base, "상태": "계산 불가(요금 미확인)"}
    if not ages or any(a is None for a in ages):
        return {**base, "상태": "계산 불가(일행 나이 미입력)"}
    tickets, disc = rc_fee_parse(row.get("입장료_원문", ""))
    if not tickets:                                   # 원문 해석 실패 → 37-2 (5)에서 구조화한 값(첫 이용권)
        tickets = [{"이용권": "개인", "연령": {}, "요금": {k: int(row[f"요금_{k}"]) for k in RC_FEE_CAT
                                                    if not pd.isna(row[f"요금_{k}"])}}]
    free = json.loads(row["무료조건"])
    single = str(row.get("요금_비고", "")).startswith("연령 구분 없는")
    res = []
    for tk in tickets:
        tot, parts, each, st = 0, [], [], "확인(시설 연령 기준)"
        for a in ages:
            if rc_age_free(a, free):
                parts.append(f"{a}세 무료")
                each.append(0)
                continue
            if single:
                cat, basis = "성인", "시설 기준"
            else:
                cat, basis = rc_person_cat(a, tk["연령"])
            if cat is None:
                st = f"계산 불가({basis})"
                break
            v = tk["요금"].get(cat)
            if v is None:
                st = f"계산 불가({a}세 {cat} 요금 미확인)"
                break
            if basis != "시설 기준":
                st = f"예상 요금({basis})"
            tot += v
            each.append(v)
            parts.append(f"{a}세 {cat} {v:,}원")
        if st.startswith("계산 불가"):
            res.append({"이름": tk["이용권"], "총액": None, "1인평균": None, "개인최대": None, "내역": "", "상태": st})
        else:
            res.append({"이름": tk["이용권"], "총액": tot, "1인평균": tot / len(ages), "개인최대": max(each),
                        "내역": ", ".join(parts), "상태": st})
    ok = [r for r in res if r["총액"] is not None]
    if not ok:
        state = res[0]["상태"]
    elif any(r["상태"].startswith("확인") for r in ok):
        state = "확인(시설 연령 기준)"
    else:
        state = ok[0]["상태"]
    note = []
    if len(res) > 1:
        note.append(f"이용권 {len(res)}종: " + ", ".join(f"{r['이름']} {r['총액']:,}원" if r["총액"] is not None
                                                     else f"{r['이름']} 계산 불가" for r in res))
    if disc:
        note.append(f"할인·무료 대상({'·'.join(disc)})은 증빙이 필요해 계산에 넣지 않음")
    return {"상태": state, "이용권": res, "안내": " / ".join(note)}


def rc_fee(row, ages):
    """(이전 형식 유지) → (가장 저렴한 이용권 총액 또는 None, 상태, 내역)"""
    f = rc_fee_detail(row, ages)
    ok = sorted([r for r in f["이용권"] if r["총액"] is not None], key=lambda r: r["총액"])
    if not ok:
        return None, f["상태"], ""
    r = ok[0]
    st = r["상태"] + (f" / {r['이름']} 기준" if len(f["이용권"]) > 1 else "")
    return r["총액"], st, r["내역"]


def rc_budget_check(fee, n, budget_total=None, budget_per_person=None, budget_max_person=None):
    """예산 3종(일행 전체·1인 평균·개인별 최대) 중 준 것만 확인 → 제외 사유 또는 None.
    이용권 중 하나라도 모든 예산을 지키면 통과. 요금을 계산할 수 없으면 제외(무료로 보지 않음)."""
    return rc_budget_pick(fee, n, budget_total, budget_per_person, budget_max_person)[0]


def rc_budget_pick(fee, n, budget_total=None, budget_per_person=None, budget_max_person=None):
    """→ (제외 사유 또는 None, 화면에 보여 줄 이용권). 예산이 없으면 총액이 가장 낮은 이용권,
    예산이 있으면 모든 예산을 지키는 이용권 중 총액이 가장 낮은 것 — 예산 판정과 표시 이용권이 항상 같다."""
    ok = sorted([r for r in fee["이용권"] if r["총액"] is not None], key=lambda r: r["총액"])
    if budget_total is None and budget_per_person is None and budget_max_person is None:
        return None, (ok[0] if ok else None)
    if not ok:
        return f"입장료 {fee['상태']}", None
    why = []
    for r in ok:
        w = []
        if budget_total is not None and r["총액"] > budget_total:
            w.append(f"일행 {r['총액']:,}원 > {budget_total:,}원")
        if budget_per_person is not None and r["1인평균"] > budget_per_person:
            w.append(f"1인 평균 {r['1인평균']:,.0f}원 > {budget_per_person:,}원")
        if budget_max_person is not None and r["개인최대"] > budget_max_person:
            w.append(f"개인 최대 {r['개인최대']:,}원 > {budget_max_person:,}원")
        if not w:
            return None, r
        why.append(", ".join(w))
    return "예산 초과(" + why[0] + ")", None


def rc_wx_check(row, situations, wx):
    """날씨 상황 목록 → (통과, 제외 사유, 우선, 안내, 판단 근거)"""
    rules = {r["상황"]: r for r in wx["규칙"]}

    def match(cond, mode):
        vals = [(row[f"날씨_{k}"], allow) for k, allow in cond.items()]
        known = [v in allow for v, allow in vals if v != "미확인"]
        unk = any(v == "미확인" for v, _ in vals)
        if mode == "any":
            return True if any(known) else (None if unk else False)
        return False if not all(known) else (None if unk else True)

    why, note, pri, basis = [], [], 0, []
    for s in situations:
        r = rules.get(s)
        if r is None:
            continue
        a = RC_NOTICE_ATTR.get(s)
        if a and row[a] == "통제 공지 있음":                    # 공식 운영 조건: 실내여도 제외
            why.append(f"[{s}] {a} 시 통제 공지 있음")
            continue
        if a:
            basis.append(f"{a} 영향: " + ("미확인" if row[a] == "미확인" else f"{row[a]}(실내외 유형으로 추정, 운영 공지 아님)"))
        if "남김" in r and match(r["남김"], "any") is not True:
            unk = [k for k in r["남김"] if k != "실내외" and row[f"날씨_{k}"] == "미확인"]
            why.append(f"[{s}] 실내외 {row['실내외']}" + "".join(f", {k} 미확인" for k in unk))
        if "제외대상" in r:
            m = match(r["제외대상"], "all")
            if m is True:
                why.append(f"[{s}] " + ", ".join(f"{k} {row[f'날씨_{k}']}" for k in r["제외대상"]))
            elif m is None:
                note.append(f"{s}: {r['미확인']}")
        if "대상" in r and match(r["대상"], "any") is True:
            pri = 1
    return not why, " / ".join(why), pri, " / ".join(dict.fromkeys(note)), " / ".join(dict.fromkeys(basis))


def rc_cp(row, conds):
    """37-4 cp_check와 같은 규칙"""
    why, note, ok, n, unk = [], [], 0, 0, 0
    for c in conds:
        v = str(row.get(c["속성"], "미확인"))
        if v == "nan":
            v = "미확인"
        if c["종류"] == "필수":
            if v in c["허용"]:
                if v.startswith("일부"):
                    note.append(f"{c['속성']} {v}")
            else:
                why.append(f"[{c['출처']}] {c['속성']} {v} (필수: {'/'.join(c['허용'])})")
        elif c["종류"] == "제외":
            if v == "미확인":
                note.append(f"{c['속성']} 미확인(연령 제한 확인 필요)")
            elif int(v) > c["허용"]:
                why.append(f"[{c['출처']}] {c['속성']} {v}세 이상 이용 (기준 {c['허용']}세)")
        else:
            n += 1
            ok += v in c["허용"]
            unk += v == "미확인"
    return {"동반통과": not why, "동반제외사유": " / ".join(why), "선호충족": ok, "선호수": n,
            "선호미확인": unk, "확인필요": " / ".join(note)}


RC_KMA_LAND = r"강풍|호우|대설|폭염|한파|태풍|건조|황사|폭풍해일"
RC_JEJU = r"제주도|제주|서귀포|한라산|추자도"


RC_KST = ZoneInfo("Asia/Seoul")
RC_INFO_WARN = {"건조": "{w}: 산불 위험이 높습니다. 야외에서 불씨·화기 사용을 하지 마세요(추천 조건은 바꾸지 않음).",
                "황사": "{w}: 미세먼지가 많습니다. 야외 활동을 줄이고 마스크를 준비하세요(추천 조건은 바꾸지 않음)."}
RC_APP_TTL = {"특보": 600, "예보": 1800}            # 앱에서 이 시간(초)이 지난 조회 결과는 쓰지 않는다
RC_SLOT = {"새벽": (0, 6), "아침": (6, 9), "오전": (6, 12), "낮": (9, 18), "오후": (12, 18), "저녁": (18, 21), "밤": (18, 24)}
RC_COAST_NAME = r"해변|해수욕장|해안|포구|항구|바닷가|등대|갯바위|방파제|주상절리|코지|큰엉|해녀|바당|섬$|도$"
RC_COAST_TEXT = r"해안|해변|바닷가|해수욕장|포구|방파제|갯바위"


def rc_now():
    return dt.datetime.now(RC_KST)


def rc_today():
    """오늘 날짜(한국 시간 기준). 서버가 UTC로 돌아도 KST 날짜를 쓴다."""
    return rc_now().date()


def rc_kma_get(service_key, timeout=8):
    """앱용 특보 현황 조회 → {"상태": "성공"/"실패", "item", "조회시각"(KST), "오류"}.
    응답이 없거나 형식이 다르면 '실패'(특보 없음으로 보지 않음). NO_DATA는 '성공'이면서 item 없음(특보 없음).
    오류 문구에는 요청 주소(인증키 포함)를 넣지 않는다."""
    import requests
    from urllib.parse import quote
    now = rc_now().isoformat(timespec="seconds")
    if not service_key:
        return {"상태": "실패", "item": None, "조회시각": now, "오류": "인증키 없음"}
    key = service_key if "%" in service_key else quote(service_key, safe="")
    url = (f"https://apis.data.go.kr/1360000/WthrWrnInfoService/getPwnStatus?serviceKey={key}"
           "&dataType=JSON&pageNo=1&numOfRows=10")
    try:
        js = requests.get(url, timeout=timeout).json()
        head = js["response"]["header"]
        if head.get("resultCode") == "03":
            return {"상태": "성공", "item": None, "조회시각": now, "오류": ""}
        if head.get("resultCode") != "00":
            return {"상태": "실패", "item": None, "조회시각": now, "오류": f"응답 코드 {head.get('resultCode')}"}
        it = js["response"]["body"]["items"]["item"]
        return {"상태": "성공", "item": it[0] if isinstance(it, list) else it, "조회시각": now, "오류": ""}
    except Exception as e:
        return {"상태": "실패", "item": None, "조회시각": now, "오류": type(e).__name__}


def rc_kma_fetch(service_key, timeout=8):
    """(이전 형식 유지) item 또는 None"""
    return rc_kma_get(service_key, timeout)["item"]


def rc_age_s(iso, now=None):
    if not iso:
        return None
    t = dt.datetime.fromisoformat(str(iso))
    if t.tzinfo is None:
        t = t.replace(tzinfo=RC_KST)
    return ((now or rc_now()) - t).total_seconds()


def rc_kma_time(tm):
    """'202611291000' → KST datetime 또는 None"""
    s = re.sub(r"\D", "", str(tm or ""))
    try:
        return dt.datetime.strptime(s[:12], "%Y%m%d%H%M").replace(tzinfo=RC_KST) if len(s) >= 12 else None
    except ValueError:
        return None


def rc_kma_parse(item, visit_date=None):
    """기상청 특보 현황(getPwnStatus) 1건 → 제주 육상 발효 특보, 예비특보(날짜·시간대), 발표 시각(KST).
    t6 = 발효 중 특보, t7 = 예비특보. 바다 구역(앞바다·먼바다)만 걸린 특보는 제외한다.
    예비특보의 연도는 발표 시각(tmFc)에서 정하고, visit_date를 주면 그 날짜(연·월·일 모두 같음)만 남긴다."""
    out = {"발효": [], "예비": [], "예비_상세": [], "발표시각": str(item.get("tmFc", "")) if item else ""}
    if not item:
        return out
    tmfc = rc_kma_time(item.get("tmFc"))
    for line in re.split(r"[\r\n]+", str(item.get("t6", ""))):
        m = re.match(r"\s*o\s*([가-힣]+(?:주의보|경보))\s*:\s*(.*)", line)
        if m and re.search(RC_KMA_LAND, m.group(1)):
            land = re.sub(r"[가-힣]*(?:앞바다|먼바다)[^,)]*", "", m.group(2))
            if re.search(RC_JEJU, land):
                out["발효"].append(m.group(1))
    kind = None
    for line in re.split(r"[\r\n]+", str(item.get("t7", ""))):
        h = re.match(r"\s*\(\d+\)\s*([가-힣]+)\s*예비특보", line)
        if h:
            kind = h.group(1)
            continue
        m = re.match(r"\s*o\s*(\d{1,2})월\s*(\d{1,2})일\s*([^:]*):\s*(.*)", line)
        if not (kind and m and re.search(RC_JEJU, re.sub(r"[가-힣]*(?:앞바다|먼바다)[^,)]*", "", m.group(4)))):
            continue
        mo, dy, slot = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        yr = tmfc.year if tmfc else (visit_date.year if visit_date else rc_today().year)
        if tmfc and mo < tmfc.month:                      # 12월 발표 → 1월 예비특보
            yr += 1
        try:
            day = dt.date(yr, mo, dy)
        except ValueError:
            continue
        hh = re.search(r"(\d{1,2})\s*시?\s*~\s*(\d{1,2})\s*시", slot)
        word = next((w for w in RC_SLOT if w in slot), None)
        win = (int(hh.group(1)), int(hh.group(2))) if hh else (RC_SLOT[word] if word else None)
        if visit_date is None or day == visit_date:
            out["예비"].append(f"{kind} 예비특보 {day.month}월 {day.day}일 {slot}".strip())
            out["예비_상세"].append({"종류": kind, "날짜": day, "시간대": slot, "시간": win})
    out["발효"] = list(dict.fromkeys(out["발효"]))
    return out


def rc_coast(row):
    """해안 관광지 여부(분석자 분류) — 이름·소개 문구에 해안 지명·시설어가 있으면 '해안', 없으면 '미확인'.
    좌표로 해안선 거리를 잰 값이 아니므로 '해안 아님'으로 판정하지 않는다."""
    nm, intro = str(row.get("hubTatsNm", "")), str(row.get("소개", ""))
    if re.search(RC_COAST_NAME, nm):
        return "해안", f"이름: {nm}"
    m = re.search(rf"[^.]{{0,20}}(?:{RC_COAST_TEXT})[^.]{{0,20}}", intro)
    return ("해안", f"소개: {m.group(0).strip()}") if m else ("미확인", "")


def rc_weather_info(situations=None, source="예보 판정", kma_warnings=(), kma_status=None, visit_date=None,
                     kma_result=None, kma_max_age=None, wx_fetched_at=None, wx_max_age=None, visit_time=None,
                    today=None):
    """날씨 입력 정리 → (적용할 상황 목록, 상태, 안내 목록, 특보 정보).
    - 날씨를 모르면 맑음으로 두지 않는다(상태 '날씨 미확인').
    - 특보 조회 상태를 '특보 있음 / 예비특보 / 특보 없음 / 조회 실패 / 조회 안 함'으로 나눈다.
    - kma_result(rc_kma_get 결과)의 조회시각이 kma_max_age(초)보다 오래되면 쓰지 않고 '조회 실패(오래된 조회 결과)'.
      예보도 wx_fetched_at이 wx_max_age(초)보다 오래되면 '날씨 미확인'. 노트북 재현은 max_age=None(저장 원본 사용).
    - 오늘(KST, today로 바꿀 수 있음 — 저장 원본 재현용) 방문이면 발효 특보를, 방문일 예비특보가 있으면 예비특보를 적용한다(안전 우선).
    - 경보·태풍·폭풍해일·호우/강풍/대설 특보 수준이면 '여행 자제' 안내를 맨 앞에 둔다."""
    pre, kinfo = [], {"상태": "조회 안 함", "발효": [], "예비": [], "발표시각": "", "조회시각": "", "여행자제": False,
                      "폭풍해일": False}
    if kma_result is None and kma_status is not None:
        kma_result = {"상태": "성공", "item": kma_status, "조회시각": "", "오류": ""}
    kp = None
    if kma_result is not None:
        kinfo["조회시각"] = kma_result.get("조회시각", "")
        age = rc_age_s(kinfo["조회시각"]) if kma_max_age is not None else None
        if kma_result.get("상태") != "성공":
            kinfo["상태"] = f"조회 실패({kma_result.get('오류') or '응답 없음'})"
        elif kma_max_age is not None and age is None:     # 언제 조회했는지 모르면 최신 결과로 쓰지 않는다
            kinfo["상태"] = "조회 실패(조회시각 없음)"
        elif age is not None and age > kma_max_age:
            kinfo["상태"] = f"조회 실패(오래된 조회 결과 {age / 60:.0f}분 전)"
        else:
            kp = rc_kma_parse(kma_result.get("item"), visit_date)
            kinfo.update({"발표시각": kp["발표시각"], "예비": kp["예비_상세"]})
            kinfo["상태"] = "특보 있음" if kp["발효"] else ("예비특보 있음" if kp["예비"] else "특보 없음")
        if kinfo["상태"].startswith("조회 실패"):
            pre.append("기상특보를 확인하지 못했습니다(" + kinfo["상태"] + "). 특보가 없다는 뜻이 아니니 "
                       "기상청 날씨누리에서 특보를 확인하세요.")
    kma = [w for w in (kma_warnings or []) if w]
    today = today or rc_today()
    if kp:
        if visit_date is None or visit_date == today:
            kma = list(dict.fromkeys(kma + kp["발효"]))
        elif kp["발효"]:
            pre.append(f"지금 제주에 {', '.join(kp['발효'])} 발효 중(방문일 {visit_date} 특보는 아님 — 방문 전 다시 확인)")
        vm = rc_parse_time(visit_time)
        for x in kp["예비_상세"]:
            w = x["시간"]
            hit = "" if (w is None or vm is None) else (" — 방문 시각이 이 시간대에 포함" if w[0] * 60 <= vm < w[1] * 60
                                                      else " — 방문 시각은 이 시간대 밖(전후 변동 가능)")
            pre.append(f"기상청 예비특보: {x['종류']} {x['날짜'].month}월 {x['날짜'].day}일 {x['시간대']}{hit}")
            kma.append(f"{x['종류']}(예비특보)")
    kinfo["발효"] = [w for w in kma if "예비특보" not in w]
    info_only = [w for w in kma if re.search(r"건조|황사", w)]   # 추천 규칙이 없는 특보: 안내만 한다
    for w in info_only:
        pre.append(RC_INFO_WARN["건조" if "건조" in w else "황사"].format(w=w))
    from_kma = []
    for w in kma:
        key = next((k for k in RC_KMA_MAP if k in w), None)
        if key:
            from_kma += RC_KMA_MAP[key]
    surge = any("폭풍해일" in w for w in kma)
    if surge:
        from_kma.append("폭풍해일특보 수준")
    kinfo["폭풍해일"] = surge
    kinfo["특보상황"] = list(dict.fromkeys(from_kma))         # 실제 특보에서 온 상황(예보와 겹쳐도 따로 보관)
    kinfo["안내특보"] = info_only                             # 건조·황사: 추천 조건은 바꾸지 않고 안내만
    if situations is not None and wx_max_age is not None:
        age = rc_age_s(wx_fetched_at)
        if age is None or age > wx_max_age:
            pre.append("날씨 예보 조회 결과가 없거나 오래되어 쓰지 않았습니다.")
            situations = None
    if situations is None and not from_kma:
        head = [f"기상청 특보(제주): {', '.join(kma)}"] if kma else []
        return [], RC_WX_UNKNOWN, head + pre + ["날씨 정보를 확인하지 못했습니다. 맑은 날로 가정하지 않았으니 방문 전 날씨를 확인하세요."], kinfo
    if situations is None:
        pre.append("방문일 예보는 확인하지 못해 기상청 특보만 반영했습니다.")
    sits = list(dict.fromkeys([s for s in (situations or []) if s != RC_NONE] + from_kma)) or [RC_NONE]
    notes = []
    if kma:
        notes.append(f"기상청 특보(제주): {', '.join(kma)}" + (f" — 발표 {kp['발표시각']}" if kp and kp["발표시각"] else ""))
    notes += pre
    if situations is not None and source and any(s != RC_NONE for s in situations):
        notes.append(f"날씨 판정 출처: {source}" + (" — 기상청 특보 발표 여부와는 별개" if source != "기상청 특보" else ""))
    severe = [RC_SEVERE[s] for s in sits if s in RC_SEVERE]
    if surge:
        severe.append("폭풍해일")
    if severe or any(("경보" in w or "태풍" in w) and w not in info_only for w in kma):
        kinfo["여행자제"] = True
        notes.insert(0, f"[여행 자제 권고] {'·'.join(dict.fromkeys(severe)) or '기상'} 위험 수준입니다. 관광을 미루거나 "
                        "숙소 등 안전한 곳에 머무는 것을 먼저 검토하세요. 아래 추천은 실내 등 안전 조건이 확인된 곳만 보여 주며, "
                        "이동 자체의 안전을 보장하지 않습니다.")
    if surge:
        notes.insert(1, "폭풍해일 특보: 해안으로 분류된 곳은 모두 빼고, 해안 여부를 모르는 곳은 실내 시설만 남겼습니다. "
                        "해안도로·저지대 이동을 피하세요.")
    if "폭염경보 수준" in sits:
        notes.append("폭염 경보 수준입니다. 한낮 야외 활동을 피하세요.")
    return sits, "특이 없음" if sits == [RC_NONE] else "확인", notes, kinfo


def rc_weather_state(situations=None, source="예보 판정", kma_warnings=(), kma_status=None, visit_date=None, **kw):
    """(이전 형식 유지) → (적용할 상황 목록, 상태, 안내 목록)"""
    return rc_weather_info(situations, source, kma_warnings, kma_status, visit_date, **kw)[:3]


RC_PET_SIZE = ["소형", "중형", "대형"]


def rc_pet_check(row, pet):
    """반려동물 정보(종류·무게·크기·이동장·맹견 여부) → (제외 사유 또는 None, 확인 필요 안내).
    관광공사 반려동물 동반여행 원문(동반 구분·가능 동물·필요 사항·기타)에 적힌 조건만 쓴다.
    사용자가 값을 입력하지 않은 항목은 제외하지 않고 '확인 필요'로 안내한다."""
    if pet is None:
        return None, ""
    txt = " ".join(str(row.get(c, "")) for c in ["반려동물_조건", "반려동물_주의", "반려동물_근거"])
    txt = "" if txt.strip() in ("", "nan nan nan") else txt
    why, note = [], []
    w, size, kind = pet.get("무게kg"), pet.get("크기"), pet.get("종류")
    m = re.search(r"(\d+(?:\.\d+)?)\s*kg\s*(이하|미만)", txt, re.I)
    if m:
        lim = float(m.group(1))
        if w is None:
            note.append(f"몸무게 {m.group(0)}만 동반 가능(몸무게 미입력)")
        elif w > lim or (m.group(2) == "미만" and w >= lim):
            why.append(f"몸무게 제한 {m.group(0)} (입력 {w:g}kg)")
    one = r"(?:소형|중형|대형)\s*(?:견|반려견|동물)?"            # '소형견·중형견 동반 가능'처럼 나열한 크기는 모두 허용
    found = re.findall(rf"((?:{one}\s*(?:·|,|/|및|과|와|또는)\s*)*{one})\s*(만|까지|이하)?\s*(?:동반\s*)?"
                       r"(?:가능|입장(?!\s*(?:불가|제한|금지)))", txt)
    found = [(x, k) for g, k in found for x in re.findall(r"소형|중형|대형", g)]
    sz = [a for a, _ in found]
    if sz:
        if any(k in ("까지", "이하") for _, k in found):
            allow = RC_PET_SIZE[:max(RC_PET_SIZE.index(x) for x in sz) + 1]
        else:
            allow = list(dict.fromkeys(sz))
        if size is None:
            note.append(f"{'·'.join(dict.fromkeys(sz))}만 동반 가능(크기 기준은 시설 문의, 크기 미입력)")
        elif size not in allow:
            why.append(f"{'·'.join(dict.fromkeys(sz))}만 동반 가능(입력 {size})")
    ban = set()
    for g in re.findall(r"((?:[소중대]형?\s*[·,/]\s*)*[소중대]형)\s*(?:견|반려견)?\s*(?:은|는)?\s*(?:동반\s*|입장\s*)?(?:불가|제한|금지|제외)", txt):
        ban |= {RC_PET_SIZE["소중대".index(ch)] for ch in re.findall(r"[소중대]", g)}
    if size in ban:
        why.append(f"{size}견 동반 불가")
    dog_only = re.search(r"반려견|강아지|견종|애견", txt) and not re.search(r"고양이|반려묘|모든\s*반려동물", txt)
    if dog_only and kind not in (None, "개"):
        why.append(f"반려견 기준으로만 안내됨(입력 {kind})")
    elif dog_only and kind is None:
        note.append("반려견 기준 안내(동물 종류 미입력)")
    if re.search(r"맹견[^.\n]{0,10}(?:불가|제한|금지)", txt):
        if pet.get("맹견"):
            why.append("맹견 동반 불가")
        elif pet.get("맹견") is None:
            note.append("맹견 동반 불가(해당 여부 미입력)")
    carrier_need = False
    for seg in re.split(r"[.\n/]|,\s", txt):                 # 문장 단위로 보고 '없이·불필요'가 붙은 문장은 요구로 보지 않는다
        if re.search(r"이동장|케이지|켄넬|캐리어|펫\s*유모차|이동가방", seg) and \
                re.search(r"필수|반드시|이용\s*시|넣어|안에|준비|필요", seg) and \
                not re.search(r"없이|불필요|필요\s*(?:없|하지\s*않)|안\s*넣어도|않아도", seg):
            carrier_need = True
    if carrier_need:
        if pet.get("이동장") is False:
            why.append("이동장(케이지) 필요")
        elif pet.get("이동장") is None:
            note.append("이동장(케이지) 필요(준비 여부 미입력)")
    io = row.get("실내외", "미확인")
    if re.search(r"실내[^.\n]{0,12}(?:불가|금지|제한)", txt):
        if io == "실내":
            why.append("실내 시설인데 실내 동반 불가")
        else:
            note.append("실내 구역은 동반 불가" + ("" if io == "야외" else f"(실내외 {io})"))
    if row.get("반려동물") == "일부(구역 한정)":
        note.append("일부 구역만 동반 가능")
    if not txt and row.get("반려동물") in ("가능", "일부(구역 한정)"):
        note.append("동반 조건(무게·크기·이동장) 정보 없음 — 방문 전 확인")
    return (" / ".join(why) or None), " / ".join(note)


def rc_stay_min(s):
    """비짓제주 소요시간 문구 → 최소 소요 분(예: '1~2시간' → 60). 해석 못 하면 None"""
    s = str(s or "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:~\s*\d+(?:\.\d+)?)?\s*시간", s)
    if m:
        return int(float(m.group(1)) * 60)
    m = re.search(r"(\d+)\s*(?:~\s*\d+)?\s*분", s)
    return int(m.group(1)) if m else None


# ─────────────────────────────────────────────────────────────
# 4. 추천
# ─────────────────────────────────────────────────────────────
def rc_recommend(D, proba, month=None, visit_date=None, visit_time=None, origin=None,
                 situations=None, wx_source="예보 판정", kma_warnings=(), kma_status=None,
                 companions=(), intensity="상관없음", intensity_required=False, extra=None,
                 user_age=None, companion_ages=None, with_minor=None,
                 max_km=None, free_only=False, budget_per_person=None,
                 ops=None, open_unknown="안내", k=None,
                 depart_time=None, pet=None, budget_total=None, budget_max_person=None, reservation="안내",
                 kma_result=None, kma_max_age=None, wx_fetched_at=None, wx_max_age=None, min_stay=30, today=None,
                 activity_only=None, poi_situations=None, preference="모델", party_band=None):
    """출발지별 TOP-k와 단계별 후보 수·제외 사유, 전체 안내를 돌려준다.
    새 입력을 주지 않으면 37-5 결과와 같다(37-7 (4) 재현 검증).
    open_unknown: 방문 날짜·시각을 줬는데 운영 여부가 '미확인'인 곳 → '안내'(남기고 표시) 또는 '제외'.
    visit_time: 관광지에 있고 싶은 시각(이동 시간 미반영) / depart_time: 출발 시각 → 출발지별 도착 예정 = 출발 + 자동차 이동 시간.
      도착 예정 시각이 입장 마감 이후면 '입장 마감 후', 폐장 min_stay분 전보다 늦으면 '관람 가능 시간 부족'으로 제외.
    pet: {"종류": "개"/"고양이"/..., "무게kg", "크기": 소형/중형/대형, "이동장": True/False, "맹견": True/False} — 원문 조건으로 제외.
    budget_total(일행 전체) / budget_per_person(1인 평균) / budget_max_person(개인별 최대): 준 것만 모두 확인.
    reservation: 사전 예약이 필요한 곳 → '안내' 또는 '제외'.
    kma_result: rc_kma_get 결과(조회시각 포함). kma_max_age·wx_max_age(초)를 주면 오래된 조회 결과는 쓰지 않는다.
    today: '오늘' 날짜(기본 KST 오늘). 노트북에서 저장된 특보 원본을 조회한 날 기준으로 재현할 때만 쓴다.
    poi_situations: {hubTatsCd: 그 관광지 좌표의 방문일 예보 상황 목록 또는 None}. 주면 날씨 규칙을 관광지마다 그곳 예보로 적용한다
      (기상청 특보는 모든 관광지에 함께 적용). 값이 None이거나 없는 관광지는 situations(출발지 예보)를 쓴다.
      주지 않으면(None) 37단원 검증과 같이 모든 관광지에 situations 하나를 적용한다.
    activity_only: 활동 목록을 주면 주 활동이나 보조 활동이 그중 하나인 관광지만 남긴다(활동 선택 추천의 '선택 활동만').
    proba 검사: 길이·NaN·음수·합계(1)를 확인해 이상하면 ValueError."""
    conf, c37 = D["conf35"], D["conf37"]
    rc_validate(D, month, visit_date, visit_time, depart_time, origin, situations, companions, intensity, extra,
                user_age, companion_ages, max_km,
                [("일행 예산", budget_total), ("1인 예산", budget_per_person), ("개인별 최대 예산", budget_max_person)], pet, k)
    if open_unknown not in ("안내", "제외") or reservation not in ("안내", "제외"):
        raise ValueError("입력 오류: open_unknown·reservation은 '안내' 또는 '제외'")
    w, k = conf["weights"], k or conf["top_k"]
    if preference == "모델":
        rc_check_proba(proba, len(conf["classes"]))
    elif preference == "직접선택":
        rc_check_choice(proba, len(conf["classes"]))
    else:
        raise ValueError("입력 오류: preference는 '모델' 또는 '직접선택'")
    stages = RC_STAGES
    if activity_only is not None:
        acts = list(activity_only)
        bad = [a for a in acts if a not in conf["classes"]]
        if not acts or bad:
            raise ValueError(f"입력 오류: 선택 활동은 {conf['classes']} 중 1개 이상: {bad or acts}")
        stages = RC_STAGES + [("활동 선택", "활동제외사유")]
    ops = {**c37["기존추천"]["운영필터_기본"], **(ops or {})}
    vd, minute = rc_parse_date(visit_date), rc_parse_time(visit_time)
    dep = rc_parse_time(depart_time)
    month = vd.month if vd is not None else month
    ua = rc_age(user_age)
    ua_exact = ua if (isinstance(user_age, (int, np.integer)) and not isinstance(user_age, bool)) or \
        (isinstance(user_age, str) and user_age.strip().isdigit()) else None   # '30대' 같은 연령대 대표값은 요금에 쓰지 않음
    cages = [rc_age(a) for a in (companion_ages or [])]
    if companion_ages is not None:
        with_minor = any(a is not None and a < 19 for a in cages)
    user_minor = (ua is not None and ua < 19) or (user_age in conf["minor_age_values"])
    party = [ua_exact] + cages
    fee_party, party_msg = party, ""
    if party_band is not None:                        # 여행 인원과 나이를 넣은 일행 수가 다르면 일행 입장료를 계산하지 않는다
        party_msg = rc_party_check(party_band, len(party))
        if party_msg:
            if any(b is not None for b in (budget_total, budget_per_person, budget_max_person)):
                raise ValueError(f"입력 오류: {party_msg} — 예산을 쓰려면 여행 인원과 나이 입력을 맞춰 주세요")
            fee_party = [None]
    sits, wx_state, notices, kinfo = rc_weather_info(situations, wx_source, kma_warnings, kma_status, vd, kma_result,
                                                     kma_max_age, wx_fetched_at, wx_max_age,
                                                     visit_time if depart_time is None else depart_time,
                                                     rc_parse_date(today))
    conds = rc_conditions(c37, companions, intensity, intensity_required, extra, party_ages=party)
    if poi_situations is not None and wx_max_age is not None:     # 예보가 오래됐으면 관광지별 예보도 쓰지 않는다
        age = rc_age_s(wx_fetched_at)
        if age is None or age > wx_max_age:
            poi_situations = None
    kma_sits = list(kinfo.get("특보상황", []))               # 기상청 특보에서 온 상황(모든 관광지 공통, 예보와 겹쳐도 유지)
    info_tag = (" · " + ", ".join(kinfo["안내특보"]) + " 발효") if kinfo.get("안내특보") else ""
    org_label = (", ".join(s for s in sits if s != RC_NONE) or ("맑음·특이 없음" if sits else "날씨 미확인")) + info_tag

    d = D["pairs"] if origin is None else D["pairs"][D["pairs"]["출발관광지"].eq(origin)]
    base_origins = d["출발관광지"].unique()
    d = d.copy()
    d["수요 자료 없음"] = np.where(d[f"수요여유_{month}월"].isna(), "이 달 수요 자료 없음(역전)", None)

    # 관광지 단위 판정 (출발지와 무관) — 154곳만 계산해 후보 쌍에 붙인다
    P = D["poi"]
    u = d.drop_duplicates("hubTatsCd")
    rules = conf["ops_rules"]
    rows = []
    for r in u.to_dict("records"):
        c = r["hubTatsCd"]
        p = P.loc[c] if c in P.index else None
        why, note, sub = rc_ops(r, rules.get(r["hubTatsNm"], {}), conf, month, vd.day if vd else None, with_minor,
                                ops["unverified"], ops["unknown"], vd.year if vd else None, user_minor)
        x = {"hubTatsCd": c, "운영제외사유": why, "운영안내": note, "보조활동_운영": sub}
        if p is None:
            x.update({"운영판정": "미확인", "운영판정사유": "상세 정보 없음", "날씨통과": False, "날씨제외사유": "속성 정보 없음",
                      "적용날씨_관광지": org_label, "날씨근거": "출발지 예보",
                      "날씨우선": 0, "날씨안내": "", "날씨판단근거": "", "예상입장료": None, "요금상태": "계산 불가(요금 미확인)",
                      "요금내역": "", "무료입장": "미확인", "요금정보": {"상태": "계산 불가(요금 미확인)", "이용권": [], "안내": ""},
                      "반려제외사유": None, "반려확인": "", "해안구분": "미확인", "해안근거": "", "예약필요": False,
                      **rc_cp({}, conds)})
            rows.append(x)
            continue
        if vd is not None or minute is not None:
            x["운영판정"], x["운영판정사유"], x["입장가능마감"] = rc_open_window(p, vd, minute)
        else:
            x["운영판정"], x["운영판정사유"], x["입장가능마감"] = "판단 안 함", "", None
        sits_p, wlab, wsrc = sits, org_label, "출발지 예보"
        if poi_situations is not None and poi_situations.get(c) is not None:
            sits_p = list(dict.fromkeys([s for s in poi_situations[c] if s != RC_NONE] + kma_sits)) or [RC_NONE]
            wlab, wsrc = (", ".join(s for s in sits_p if s != RC_NONE) or "맑음·특이 없음") + info_tag, "관광지 예보"
        wp, wwhy, wpri, wnote, wbasis = rc_wx_check(p, sits_p, c37["날씨"])
        x.update({"날씨통과": wp, "날씨제외사유": wwhy, "날씨우선": wpri, "날씨안내": wnote, "날씨판단근거": wbasis,
                  "적용날씨_관광지": wlab, "날씨근거": wsrc, "_위험": [RC_SEVERE[s] for s in sits_p if s in RC_SEVERE and s not in sits]})
        x.update(rc_cp(p.to_dict(), conds))
        fd = rc_fee_detail(p, fee_party)
        bwhy, tk = rc_budget_pick(fd, len(fee_party), budget_total, budget_per_person, budget_max_person)
        if tk is None:                                    # 예산을 넘으면 비교용으로 최저 총액 이용권을 보여 준다
            tk = rc_budget_pick(fd, len(fee_party))[1]
        x.update({"예상입장료": tk["총액"] if tk else None,
                  "요금상태": (tk["상태"] + (f" / {tk['이름']} 기준" if len(fd["이용권"]) > 1 else "")) if tk else fd["상태"],
                  "요금내역": tk["내역"] if tk else "", "요금이용권": tk["이름"] if tk else "",
                  "요금안내": fd["안내"], "무료입장": p["무료입장"], "요금정보": fd})
        pw, pn = rc_pet_check(p, pet) if "반려동물" in companions else (None, "")
        x.update({"반려제외사유": pw, "반려확인": pn})
        x["해안구분"], x["해안근거"] = rc_coast({**p.to_dict(), "hubTatsNm": r["hubTatsNm"]})
        x["예약필요"] = bool(re.search(r"필수|필요|예약제", str(p.get("사전예약", ""))))
        rows.append(x)
    U = pd.DataFrame(rows).set_index("hubTatsCd")
    risky = sorted({w for v in U.get("_위험", pd.Series(dtype=object)).dropna() for w in v})
    if risky:
        notices = notices + [f"일부 후보 관광지 위치에 {'·'.join(risky)} 수준 예보가 있습니다. 그 관광지는 실내 등 조건이 확인된 곳만 "
                             "남겼으니 이동 전 현지 날씨를 확인하세요."]
    U = U.drop(columns=["_위험"], errors="ignore")
    d = d.join(U, on="hubTatsCd", rsuffix="_poi")
    d["보조활동"] = d["보조활동_운영"]
    d["거리제외사유"] = None
    if max_km is not None:
        d["거리제외사유"] = np.where(d["자동차거리_km"] > max_km, f"자동차 거리 {max_km}km 초과", None)
    d["도착예정"] = None
    if dep is not None:                                   # 출발지마다 이동 시간이 달라 쌍 단위로 다시 판정
        arr = (dep + np.ceil(d["자동차시간_분"].astype(float))).astype(int)
        memo = {}
        res = []
        for c, a in zip(d["hubTatsCd"], arr):
            if c not in P.index:
                res.append(("미확인", "상세 정보 없음", None))
                continue
            if (c, a) not in memo:
                memo[(c, a)] = rc_open_window(P.loc[c], vd, a % (24 * 60)) if a < 24 * 60 else ("운영시간 외", "자정 이후 도착", None)
            res.append(memo[(c, a)])
        d["운영판정"], d["운영판정사유"], d["입장가능마감"] = [list(v) for v in zip(*res)]
        d["도착예정"] = [f"{a // 60:02d}:{a % 60:02d}" if a < 24 * 60 else "자정 이후" for a in arr]
        arr_min = arr
    else:
        arr_min = pd.Series(minute, index=d.index) if minute is not None else None
    oh = d["운영판정"]
    d["운영시간제외사유"] = np.where(oh.isin(["휴무", "운영시간 외", "입장 마감 후"]), oh + ": " + d["운영판정사유"],
                              np.where(oh.eq("미확인") & (open_unknown == "제외"), "운영 여부 미확인: " + d["운영판정사유"], None))
    d["관람가능분"] = None
    if arr_min is not None:
        left = pd.to_numeric(d["입장가능마감"], errors="coerce") - np.asarray(arr_min, dtype=float)
        d["관람가능분"] = left
        short = oh.eq("운영") & left.lt(min_stay)
        d["운영시간제외사유"] = np.where(d["운영시간제외사유"].isna() & short,
                                  "관람 가능 시간 부족: 폐장까지 " + left.fillna(0).astype(int).astype(str) + f"분(기준 {min_stay}분)",
                                  d["운영시간제외사유"])
    if reservation == "제외":
        d["운영시간제외사유"] = np.where(d["운영시간제외사유"].isna() & d["예약필요"].fillna(False).astype(bool),
                                  "사전 예약 필요(예약 없이 방문 선택)", d["운영시간제외사유"])
    d["날씨제외사유"] = np.where(d["날씨통과"], None, d["날씨제외사유"])
    if kinfo["폭풍해일"]:                                 # 해안 = 제외, 해안 여부 미확인 = 실내만 남김
        sw = np.where(d["해안구분"].eq("해안"), "[폭풍해일] 해안 관광지(" + d["해안근거"].astype(str) + ")",
                      np.where(d["hubTatsCd"].map(P["실내외"]).ne("실내"), "[폭풍해일] 해안 여부 미확인·실내 아님", None))
        d["날씨제외사유"] = [" / ".join(x for x in (a, b) if isinstance(x, str) and x) or None
                         for a, b in zip(d["날씨제외사유"], sw)]
    d["동반제외사유"] = np.where(d["동반통과"], None, d["동반제외사유"])
    if pet is not None:
        d["동반제외사유"] = [" / ".join(x for x in (a, f"[반려동물] {b}" if isinstance(b, str) else None)
                                    if isinstance(x, str) and x) or None
                         for a, b in zip(d["동반제외사유"], d["반려제외사유"])]
    fee_why = [None] * len(d)
    if free_only or any(b is not None for b in (budget_total, budget_per_person, budget_max_person)):
        n = len(fee_party)
        for i, (fr, fd) in enumerate(zip(d["무료입장"], d["요금정보"])):
            if free_only and fr != "무료":
                fee_why[i] = "무료 아님" if fr == "유료" else "입장료 미확인(무료 여부 모름)"
            elif not free_only:
                fee_why[i] = rc_budget_check(fd, n, budget_total, budget_per_person, budget_max_person)
    d["요금제외사유"] = fee_why
    if activity_only is not None:
        hit = d["주활동"].isin(acts) | d["보조활동_운영"].isin(acts)
        d["활동제외사유"] = np.where(hit, None, "선택한 활동이 아님(" + d["주활동"].astype(str) + ")")

    # 점수 (35·37과 동일)
    rel = pd.Series(np.asarray(proba, dtype=float), index=conf["classes"])
    rel = rel / rel.max()
    main, sub, sw = d["주활동"].map(rel).fillna(0), d["보조활동"].map(rel), conf["sub_activity_weight"]
    d["선호점수"] = np.where(sub.notna(), 100 * (main + sw * sub.fillna(0)) / (1 + sw), 100 * main)
    d["수요여유점수"] = d[f"수요여유_{month}월"]
    d["추천점수"] = w["distance"] * d["거리점수"] + w["demand"] * d["수요여유점수"] + w["preference"] * d["선호점수"]

    alive = pd.Series(True, index=d.index)
    cnt = lambda m: d[m].groupby(d.loc[m, "출발관광지"]).size().reindex(base_origins, fill_value=0)
    st = pd.DataFrame({"전체 후보": cnt(alive)})
    for name, col in stages:
        drop = alive & d[col].notna()
        reason = d.loc[drop].groupby("출발관광지")[col].agg(
            lambda s: "; ".join(f"{a} {b}곳" for a, b in s.str.split(" / ").explode().value_counts().head(2).items()))
        alive = alive & d[col].isna()
        st[f"{name} 후"] = cnt(alive)
        st[f"{name} 제외 사유"] = reason.reindex(base_origins).fillna("")
    ok = d[alive].sort_values(["출발관광지", "날씨우선", "추천점수", "자동차거리_km", "hubTatsCd"],
                              ascending=[True, False, False, True, True], kind="mergesort").copy()
    win = c37["정렬"]["창크기"]
    ok["기본순서"] = ok.groupby("출발관광지").cumcount()
    ok["선호창"] = (ok["기본순서"] < win).astype(int)
    ok["선호키"] = np.where(ok["선호창"].eq(1), ok["선호충족"], -1)
    ok = ok.sort_values(["출발관광지", "선호창", "날씨우선", "선호키", "추천점수", "자동차거리_km", "hubTatsCd"],
                        ascending=[True, False, False, False, False, True, True], kind="mergesort")
    keep, lim = [], conf["near_limit_km"]
    for _, g in ok.groupby("출발관광지", sort=False):
        chosen, xs, ys = [], [], []
        for i, x, y in zip(g.index, g["mapX"], g["mapY"]):
            if chosen and (rc_hav(x, y, np.array(xs), np.array(ys)) < lim).any():
                continue
            chosen.append(i)
            xs.append(x)
            ys.append(y)
            if len(chosen) == k:
                break
        keep += chosen
    top = ok.loc[keep].copy()
    top["추천순위"] = top.groupby("출발관광지").cumcount() + 1
    extra_cols = [c for c in RC_DET + RC_SHOW if c in P.columns and c not in top.columns] + ["상세_확인날짜"]
    top = top.join(P[list(dict.fromkeys(extra_cols))], on="hubTatsCd")
    for c in RC_SHOW:
        if c not in top.columns:
            top[c] = ""
        top[c] = top[c].fillna("")
    top = top.drop(columns=["요금정보"])
    quiet = r"^(상시 개방|모든 운영시간 규칙에서 공통으로 열린 시간)$"
    op_note = [" / ".join(x for x in str(v).split(" / ") if x and not re.match(quiet, x)) for v in top["운영판정사유"]]
    pet_note = np.where("반려동물" in companions,
                        ("반려동물: " + top["반려동물_조건"] + np.where(top["반려동물_주의"].ne(""), " (" + top["반려동물_주의"] + ")", "")).where(top["반려동물_조건"].ne(""), ""),
                        "")
    if pet is not None:
        pet_note = [" / ".join(x for x in (a, f"반려동물 확인 필요: {b}" if b else "") if x) for a, b in zip(pet_note, top["반려확인"])]
    extra_note = [" / ".join(x for x in (f"도착 예정 {a}" if isinstance(a, str) else "",
                                         f"폐장까지 약 {int(m)}분" if pd.notna(m) and m < 120 else "",
                                         "사전 예약 필요" if rv else "", fa if isinstance(fa, str) else "") if x)
                  for a, m, rv, fa in zip(top["도착예정"], pd.to_numeric(top["관람가능분"], errors="coerce"),
                                          top["예약필요"].fillna(False), top["요금안내"] if "요금안내" in top else [""] * len(top))]
    top["안내문구"] = [" / ".join(x for x in a if isinstance(x, str) and x) for a in zip(
        top["운영안내"], top[f"계절안내_{month}월"], op_note, top["날씨안내"], top["확인필요"], pet_note, extra_note,
        np.where(top["운영판정"].eq("미확인"), "운영 여부 미확인 — 방문 전 확인하세요", ""))]
    st["추천"] = cnt(d.index.isin(top.index))
    st["상태"] = np.where(st["추천"].eq(0), "추천 불가", np.where(st["추천"] < k, f"{k}곳 미만", "정상"))
    st["사유"] = [rc_reason_text(r, stages) for _, r in st.iterrows()]
    none_org = list(st.index[st["추천"].eq(0)])
    if none_org:
        notices = notices + [f"추천할 수 있는 곳이 없는 출발지 {len(none_org)}곳: " + ", ".join(none_org[:5])
                             + (" 등" if len(none_org) > 5 else "") + " — 조건을 줄이거나 다른 날짜·출발지를 고르세요(사유는 단계표 참고)."]
    info = {"데이터버전": D.get("version", "v1"), "날씨상태": wx_state, "적용날씨": sits, "관광지별날씨": poi_situations is not None, "안내": notices, "조건": conds, "방문월": month,
            "특보": kinfo, "여행자제": kinfo["여행자제"], "추천없음": none_org,
            "시각기준": "도착 예정(출발 시각 + 자동차 이동 시간)" if dep is not None else
                    ("방문 예정 시각(이동 시간 미반영)" if minute is not None else "시각 미입력"),
            "일행나이": party, "일행인원확인": party_msg, "입력": {"방문날짜": str(vd) if vd else None, "방문시각": visit_time, "출발시각": depart_time,
                                  "최대거리": max_km, "무료만": free_only, "일행예산": budget_total, "1인예산": budget_per_person,
                                  "개인최대예산": budget_max_person, "반려동물": pet, "사전예약": reservation,
                                  "운영미확인": open_unknown, **ops}}
    return top, st, info


# ─────────────────────────────────────────────────────────────
# 5. 입력 검사
# ─────────────────────────────────────────────────────────────
RC_COMPANIONS = ["어르신", "영유아", "어린이", "휠체어", "임산부", "반려동물"]
RC_AGE_LABELS = ("19세 이하", "60대 이상", "미상")
# 설정 파일 '추가 조건'에 없는 편의시설: 속성 파일에 있는 열이고, 허용값은 설정 파일의 동반자 조건에서 그대로 가져온다
RC_EXTRA_ATTR = {"실내 관광지": "실내외", "장애인 화장실": "장애인화장실", "휠체어 접근": "휠체어",
                 "유모차 이동": "유모차_이동", "평탄한 산책로": "평탄산책로"}


def rc_extra_options(conf37):
    """편의시설 조건 이름 → {속성, 허용}. 설정 파일 '추가 조건' + 동반자 조건에 정의된 속성(허용값도 설정 그대로)."""
    cc = conf37["동반자"]
    out = {k: dict(v) for k, v in cc["추가 조건"].items()}
    found = {}
    for rules in cc["동반자 조건"].values():
        for r in rules:
            if r["종류"] in ("필수", "선호") and r["속성"] not in found:
                found[r["속성"]] = list(r["허용"])
    found.setdefault("실내외", ["실내"])
    for name, attr in RC_EXTRA_ATTR.items():
        if name not in out and attr in found:
            out[name] = {"속성": attr, "허용": found[attr]}
    return out


def rc_validate(D, month=None, visit_date=None, visit_time=None, depart_time=None, origin=None, situations=None,
                companions=(), intensity="상관없음", extra=None, user_age=None, companion_ages=None, max_km=None,
                budgets=(), pet=None, k=None):
    """입력 검사 → 문제가 있으면 ValueError(한국어 메시지). 화면에서 잘못 고른 값이 추천 결과를 조용히 바꾸지 않게 한다."""
    err = []
    try:
        vd = rc_parse_date(visit_date)
    except (ValueError, TypeError):
        err.append(f"방문 날짜 형식 오류: {visit_date!r} (예: 2026-12-05)")
        vd = None
    if vd is None and month is None and not err:
        err.append("방문 월 또는 방문 날짜가 필요합니다")
    if month is not None and (not isinstance(month, (int, np.integer)) or not 1 <= int(month) <= 12):
        err.append(f"방문 월은 1~12: {month!r}")
    if vd is not None and month is not None and int(month) != vd.month:
        err.append(f"방문 월({month})과 방문 날짜({vd})의 월이 다름")
    for nm, t in [("방문 예정 시각", visit_time), ("출발 시각", depart_time)]:
        if t is None:
            continue
        try:
            v = rc_parse_time(t)
            if not 0 <= v < 24 * 60:
                raise ValueError
        except (ValueError, TypeError):
            err.append(f"{nm} 형식 오류: {t!r} (예: 10:30)")
    if visit_time is not None and depart_time is not None:
        err.append("방문 예정 시각과 출발 시각 중 하나만 입력하세요")
    if origin is not None and origin not in set(D["pairs"]["출발관광지"]):
        err.append(f"출발지를 찾을 수 없음: {origin!r}")
    allowed_wx = {r["상황"] for r in D["conf37"]["날씨"]["규칙"]} | {RC_NONE}
    bad = [s for s in (situations or []) if s not in allowed_wx]
    if bad:
        err.append(f"알 수 없는 날씨 상황: {bad}")
    bad = [c for c in companions if c not in D["conf37"]["동반자"]["동반자 조건"]]
    if bad:
        err.append(f"알 수 없는 동반 조건: {bad}")
    if intensity not in D["conf37"]["동반자"]["활동 강도"]:
        err.append(f"알 수 없는 활동 강도: {intensity!r}")
    bad = [e for e in (extra or {}) if e not in rc_extra_options(D["conf37"])]
    bad += [f"{e}={v}" for e, v in (extra or {}).items() if v not in ("필수", "선호")]
    if bad:
        err.append(f"알 수 없는 추가 조건: {bad}")
    for a in [user_age] + list(companion_ages or []):
        if a is None:
            continue
        if isinstance(a, str):
            t = a.strip()
            if re.fullmatch(r"\d{1,3}", t) and int(t) <= 120:
                continue
            if t in RC_AGE_LABELS or re.fullmatch(r"[2-5]0대", t):  # 모델 입력의 연령대(요금 계산에는 쓰지 않음)
                continue
            err.append(f"나이는 0~120의 정수: {a!r}")
        elif isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or not 0 <= int(a) <= 120:
            err.append(f"나이는 0~120의 정수: {a!r}")
    num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) \
        and np.isfinite(float(v))
    if max_km is not None and not (num(max_km) and max_km > 0):
        err.append(f"최대 거리는 0보다 큰 숫자: {max_km!r}")
    for nm, b in budgets:
        if b is not None and not (num(b) and b >= 0):
            err.append(f"{nm}은 0 이상의 숫자: {b!r}")
    if pet is not None:
        if "반려동물" not in companions:
            err.append("반려동물 정보를 넣었으면 동반 조건에 '반려동물'을 고르세요")
        if pet.get("무게kg") is not None and not (isinstance(pet["무게kg"], (int, float)) and 0 < pet["무게kg"] < 150):
            err.append(f"반려동물 몸무게 오류: {pet['무게kg']!r}")
        if pet.get("크기") not in (None, *RC_PET_SIZE):
            err.append(f"반려동물 크기는 {RC_PET_SIZE} 중 하나: {pet.get('크기')!r}")
    if k is not None and not (isinstance(k, (int, np.integer)) and 1 <= k <= 10):
        err.append(f"추천 개수는 1~10: {k!r}")
    if err:
        raise ValueError("입력 오류: " + " / ".join(err))


# ─────────────────────────────────────────────────────────────
# 6. 모델 (27단원 모델 파일과 35단원 입력 정의를 그대로 사용 — 모델·가중치는 바꾸지 않음)
# ─────────────────────────────────────────────────────────────
def rc_model_load(base):
    """→ (모델, 입력정의, 클래스). 모델 입력 열 순서와 클래스 순서가 설정과 다르면 ValueError."""
    import joblib
    base = Path(base)
    conf = json.load(open(base / "35_app_설정.json", encoding="utf-8"))
    spec = json.load(open(base / "35_app_입력정의.json", encoding="utf-8"))
    bundle = joblib.load(base / conf.get("model_file", "27_활동선호예측_모델.joblib"))
    model = bundle["final_model"]
    if list(getattr(model, "feature_names_in_", spec["features"])) != list(spec["features"]):
        raise ValueError("모델 입력 열 순서가 입력 정의와 다름")
    if list(bundle["classes"]) != list(conf["classes"]):
        raise ValueError("모델 클래스 순서가 설정과 다름")
    return model, spec, list(conf["classes"])


def rc_make_X(inp, spec):
    """사용자 입력(dict) → 모델 입력 1행 (35단원 app_make_X와 같은 규칙). 허용되지 않은 값·모순은 ValueError."""
    comp = set(inp.get("동반", []))
    alone = "혼자" in comp
    people = bool(comp & {"가족", "친구·연인", "직장동료", "기타동반"})
    n = inp.get("인원구간")
    hit = {"R1": alone and n not in (None, "1명", "미상"), "R2": n == "1명" and not alone, "R3": alone and people,
           "R4": not comp, "R5": bool(inp.get("미성년자동반")) and not people,
           "R6": "계절" in inp and "방문월" in inp and inp["계절"] != spec["season_from_month"][str(int(inp["방문월"]))]}
    block = [k for k, v in hit.items() if v and spec["rules"][k]["처리"] == "차단"]
    if block:
        raise ValueError("입력 모순: " + ", ".join(f"{k} {spec['rules'][k]['설명']}" for k in block))
    inp = dict(inp)
    if "방문월" in inp:
        inp["계절"] = spec["season_from_month"][str(int(inp["방문월"]))]
    row = {}
    for c, allowed in spec["cat_cols"].items():
        v = str(inp.get(c, "미상"))
        if v not in allowed:
            raise ValueError(f"{c}: 허용되지 않은 값 '{v}'")
        row[c] = v
    bad = comp - set(spec["bin_cols"].values())
    if bad:
        raise ValueError(f"동반: 허용되지 않은 값 {sorted(bad)}")
    for col, name in spec["bin_cols"].items():
        row[col] = int(name in comp)
    X = pd.DataFrame([row])[spec["features"]]
    X[list(spec["cat_cols"])] = X[list(spec["cat_cols"])].astype(str)
    X[list(spec["bin_cols"])] = X[list(spec["bin_cols"])].astype(int)
    return X


def rc_predict(model, spec, inp):
    """사용자 입력 → 활동 선호 확률(클래스 순서) numpy 배열. 확률이 비정상이면 ValueError."""
    p = model.predict_proba(rc_make_X(inp, spec))[0]
    return rc_check_proba(p, len(spec.get("classes", p)))


def rc_check_proba(p, n):
    """모델 예측 확률 검사: 길이 n, 유한, 0~1, 합계 1(±1e-6)"""
    a = np.asarray(p, dtype=float)
    if a.shape != (n,):
        raise ValueError(f"입력 오류: 예측 확률 개수 {a.shape} ≠ 활동 {n}개")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError(f"입력 오류: 예측 확률이 비정상(NaN·음수·1 초과): {np.round(a, 4).tolist()}")
    if abs(a.sum() - 1) > 1e-6:
        raise ValueError(f"입력 오류: 예측 확률 합계 {a.sum():.6f} ≠ 1")
    return a


def rc_check_choice(p, n):
    """직접 선택 점수 검사: 길이 n, 모두 0 또는 1, 1이 하나 이상(모델 확률이 아님)"""
    a = np.asarray(p, dtype=float)
    if a.shape != (n,):
        raise ValueError(f"입력 오류: 선택 점수 개수 {a.shape} ≠ 활동 {n}개")
    if not np.isin(a, (0.0, 1.0)).all() or a.sum() < 1:
        raise ValueError(f"입력 오류: 직접 선택 점수는 0 또는 1이고 1개 이상 선택: {a.tolist()}")
    return a


def rc_activity_proba(classes, selected):
    """활동 선택 추천의 선호 값: 고른 활동 1, 나머지 0. rc_recommend는 p ÷ 최고 p로 바꿔 쓰므로
    선호점수 = 고른 활동 100점, 안 고른 활동 0점(보조 활동은 기존과 같이 가중 0.5). 모델 확률이 아니다."""
    sel = [a for a in selected]
    bad = [a for a in sel if a not in classes]
    if not sel or bad:
        raise ValueError(f"입력 오류: 활동은 {list(classes)} 중 1개 이상: {bad or sel}")
    return np.array([1.0 if c in sel else 0.0 for c in classes])


RC_PARTY_BAND = {"1명": (1, 1), "2명": (2, 2), "3~4명": (3, 4), "5~9명": (5, 9), "10명 이상": (10, 10 ** 6)}


def rc_party_check(band, n_people):
    """모델 입력 '인원구간'과 실제 일행 수(본인 + 나이를 넣은 동반자)가 맞는지 → 문제 문장 또는 ''"""
    if band not in RC_PARTY_BAND:
        return f"알 수 없는 인원구간: {band!r}"
    lo, hi = RC_PARTY_BAND[band]
    return "" if lo <= n_people <= hi else f"여행 인원 '{band}'과 나이를 입력한 일행 {n_people}명이 맞지 않습니다"


def rc_party_band(n_people):
    return next(b for b, (lo, hi) in RC_PARTY_BAND.items() if lo <= n_people <= hi)


def rc_hav(x1, y1, x2, y2):
    x1, y1, x2, y2 = map(np.radians, [x1, y1, x2, y2])
    a = np.sin((y2 - y1) / 2) ** 2 + np.cos(y1) * np.cos(y2) * np.sin((x2 - x1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def rc_reason_text(r, stages=None):
    """출발지 1곳의 단계별 후보 감소를 문장으로 (추천이 없거나 부족할 때 화면에 표시)"""
    prev, parts = r["전체 후보"], []
    for name, _ in (stages or RC_STAGES):
        cur = r[f"{name} 후"]
        if cur < prev:
            parts.append(f"{name}에서 {prev - cur}곳 제외({r[f'{name} 제외 사유']})")
        prev = cur
    return f"후보 {r['전체 후보']}곳 → " + " → ".join(parts) + f" → 추천 {r.get('추천', 0)}곳" if parts else \
        f"후보 {r['전체 후보']}곳 → 추천 {r.get('추천', 0)}곳"


# ─────────────────────────────────────────────────────────────
# 7. 방문일 예보 → 날씨 상황 (37-3 노트북과 같은 기준·같은 함수. 앱이 쓰도록 옮김)
#    기준 확인일 2026-11-27 — 기상청 특보 발표기준(육상)·단기예보 예보용어. 값은 바꾸지 않았다.
# ─────────────────────────────────────────────────────────────
RC_WX_OFFICIAL = {
    "강풍주의보": {"풍속_ms": 14, "순간풍속_ms": 20}, "강풍경보": {"풍속_ms": 21, "순간풍속_ms": 26},
    "호우주의보": {"3시간_mm": 60, "12시간_mm": 110}, "호우경보": {"3시간_mm": 90, "12시간_mm": 180},
    "대설주의보": {"24시간_cm": 5}, "대설경보": {"24시간_cm": 20},
    "폭염주의보": {"일최고체감_C": 33, "지속일": 2}, "폭염경보": {"일최고체감_C": 35, "지속일": 2},
    "한파주의보": {"아침최저_C": -12, "지속일": 2}, "한파경보": {"아침최저_C": -15, "지속일": 2},
}
RC_WX_TERMS = {
    "강수_mm_h": [(3, "약한 비"), (15, "보통 비"), (np.inf, "강한 비")],
    "신적설_cm_h": [(1, "보통 눈"), (np.inf, "많은 눈")],
    "풍속_ms": [(4, "약한 바람"), (9, "약간 강한 바람"), (np.inf, "강한 바람")],
}
RC_WX_TOUR_HOURS = (9, 18)
RC_WX_MORNING = (3, 9)
RC_WX_MAX_DAYS = 16
RC_WX_HOURLY = ["precipitation", "snowfall", "wind_speed_10m", "wind_gusts_10m", "apparent_temperature", "temperature_2m"]
# 직접 선택(가정) — 37-3 WX_PRESETS와 같은 값. 관측값이 아니다.
RC_WX_PRESETS = {
    "맑음": {},
    "약한 비": {"최대시간강수_mm": 2, "3시간최대_mm": 5, "12시간최대_mm": 8},
    "비(보통 비)": {"최대시간강수_mm": 8, "3시간최대_mm": 20, "12시간최대_mm": 40},
    "강한 비(호우 수준)": {"최대시간강수_mm": 25, "3시간최대_mm": 65, "12시간최대_mm": 120},
    "강한 바람": {"최대풍속_ms": 10, "최대순간풍속_ms": 15},
    "강풍(특보 수준)": {"최대풍속_ms": 15, "최대순간풍속_ms": 22},
    "폭염(특보 수준)": {"체감최고_C": [34, 34]},
    "한파(특보 수준)": {"아침최저_C": [-13, -13]},
    "눈": {"최대시간신적설_cm": 0.5, "24시간신적설_cm": 2},
    "눈(대설 수준)": {"최대시간신적설_cm": 1.2, "24시간신적설_cm": 6},
}


def rc_wx_term(kind, v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v <= 0:
        return None
    return next(lab for lim, lab in RC_WX_TERMS[kind] if v < lim)


def rc_wx_classify(s):
    """방문일 날씨 요약 dict → 날씨 상황 목록(37-3 wx_classify와 같음)."""
    o, hit = RC_WX_OFFICIAL, []
    rain = rc_wx_term("강수_mm_h", s.get("최대시간강수_mm", 0))
    if s.get("3시간최대_mm", 0) >= o["호우주의보"]["3시간_mm"] or s.get("12시간최대_mm", 0) >= o["호우주의보"]["12시간_mm"]:
        hit.append("호우특보 수준")
    elif rain:
        hit.append(rain)
    if s.get("최대풍속_ms", 0) >= o["강풍주의보"]["풍속_ms"] or s.get("최대순간풍속_ms", 0) >= o["강풍주의보"]["순간풍속_ms"]:
        hit.append("강풍특보 수준")
    elif rc_wx_term("풍속_ms", s.get("최대풍속_ms", 0)) == "강한 바람":
        hit.append("강한 바람")
    snow_h = rc_wx_term("신적설_cm_h", s.get("최대시간신적설_cm", 0))
    if s.get("24시간신적설_cm", 0) >= o["대설주의보"]["24시간_cm"] or snow_h == "많은 눈":
        hit.append("대설특보 수준")
    elif snow_h:
        hit.append("눈")
    days = s.get("체감최고_C", [])
    if len(days) >= 2 and min(days[:2]) >= o["폭염경보"]["일최고체감_C"]:
        hit.append("폭염경보 수준")
    elif len(days) >= 2 and min(days[:2]) >= o["폭염주의보"]["일최고체감_C"]:
        hit.append("폭염특보 수준")
    lows = s.get("아침최저_C", [])
    if len(lows) >= 2 and max(lows[:2]) <= o["한파주의보"]["아침최저_C"]:
        hit.append("한파특보 수준")
    return hit or [RC_NONE]


def rc_wx_summary(hourly, day):
    """Open-Meteo 시간별 예보(dict 또는 DataFrame) → 방문일 요약(37-3 wx_summary와 같음). 그날 자료가 없으면 None."""
    h = pd.DataFrame(hourly).copy()
    h["time"] = pd.to_datetime(h["time"])
    d = h[h["time"].dt.date.eq(day)]
    if d.empty:
        return None
    tour = d[d["time"].dt.hour.between(*RC_WX_TOUR_HOURS)]
    nxt = h[h["time"].dt.date.eq(day + dt.timedelta(days=1))]
    hi = lambda x: x[x["time"].dt.hour.between(*RC_WX_TOUR_HOURS)]["apparent_temperature"].max()
    lo = lambda x: x[x["time"].dt.hour.between(*RC_WX_MORNING)]["temperature_2m"].min()
    out = {
        "최대시간강수_mm": float(tour["precipitation"].max()),
        "관광시간강수합_mm": float(tour["precipitation"].sum()),
        "3시간최대_mm": float(d["precipitation"].rolling(3, min_periods=1).sum().max()),
        "12시간최대_mm": float(d["precipitation"].rolling(12, min_periods=1).sum().max()),
        "최대시간신적설_cm": float(d["snowfall"].max()),
        "24시간신적설_cm": float(d["snowfall"].sum()),
        "최대풍속_ms": float(tour["wind_speed_10m"].max()),
        "최대순간풍속_ms": float(tour["wind_gusts_10m"].max()),
        "체감최고_C": [float(hi(d))] + ([float(hi(nxt))] if len(nxt) else []),
        "아침최저_C": [float(lo(d))] + ([float(lo(nxt))] if len(nxt) else []),
    }
    if any(isinstance(v, float) and np.isnan(v) for v in out.values()):
        return None                                       # 시간별 값이 빠진 날은 판정하지 않는다
    return out


def rc_wx_fetch(lat, lon, timeout=6, retries=1):
    """Open-Meteo 시간별 예보(최대 16일) 조회 → {"상태": 성공/실패, "hourly", "조회시각"(KST), "오류"}. 재시도 1회.
    파일에 쓰지 않는다(앱은 st.cache_data(ttl)로만 보관)."""
    import requests, time
    params = {"latitude": round(float(lat), 4), "longitude": round(float(lon), 4), "hourly": ",".join(RC_WX_HOURLY),
              "wind_speed_unit": "ms", "timezone": "Asia/Seoul", "forecast_days": RC_WX_MAX_DAYS}
    err = ""
    for i in range(retries + 1):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=timeout)
            if r.status_code == 200:
                return {"상태": "성공", "hourly": r.json()["hourly"], "조회시각": rc_now().isoformat(timespec="seconds"), "오류": ""}
            err = f"HTTP {r.status_code}"
        except Exception as e:                            # 네트워크·형식 오류
            err = type(e).__name__
        if i < retries:
            time.sleep(0.4)
    return {"상태": "실패", "hourly": None, "조회시각": rc_now().isoformat(timespec="seconds"), "오류": err}


def rc_wx_fetch_many(coords, timeout=8, retries=1):
    """여러 좌표의 Open-Meteo 시간별 예보를 한 번의 요청으로 → 좌표 순서대로 rc_wx_fetch와 같은 형식의 목록.
    coords: [(lat, lon), ...]. 실패하면 모두 '실패'."""
    import requests, time
    coords = [(round(float(a), 4), round(float(b), 4)) for a, b in coords]
    if not coords:
        return []
    params = {"latitude": ",".join(str(a) for a, _ in coords), "longitude": ",".join(str(b) for _, b in coords),
              "hourly": ",".join(RC_WX_HOURLY), "wind_speed_unit": "ms", "timezone": "Asia/Seoul", "forecast_days": RC_WX_MAX_DAYS}
    err = ""
    for i in range(retries + 1):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=timeout)
            if r.status_code == 200:
                js = r.json()
                js = js if isinstance(js, list) else [js]
                if len(js) == len(coords):
                    now = rc_now().isoformat(timespec="seconds")
                    return [{"상태": "성공", "hourly": j["hourly"], "조회시각": now, "오류": ""} for j in js]
                err = f"응답 개수 {len(js)} ≠ 요청 {len(coords)}"
            else:
                err = f"HTTP {r.status_code}"
        except Exception as e:
            err = type(e).__name__
        if i < retries:
            time.sleep(0.4)
    now = rc_now().isoformat(timespec="seconds")
    return [{"상태": "실패", "hourly": None, "조회시각": now, "오류": err} for _ in coords]


def rc_wx_for_visit(fetched, visit_date, today=None):
    """예보 조회 결과 + 방문일 → {"상황"(None이면 미확인), "상태", "요약"}. 예보 범위(오늘~15일 뒤) 밖이면 만들지 않는다."""
    today = today or rc_today()
    if not (today <= visit_date < today + dt.timedelta(days=RC_WX_MAX_DAYS)):
        return {"상황": None, "상태": f"예보 범위 밖(오늘부터 {RC_WX_MAX_DAYS}일 이내만 조회)", "요약": None}
    if not fetched or fetched.get("상태") != "성공":
        return {"상황": None, "상태": f"예보 조회 실패({(fetched or {}).get('오류', '응답 없음')})", "요약": None}
    s = rc_wx_summary(fetched["hourly"], visit_date)
    if s is None:
        return {"상황": None, "상태": "방문일 예보 자료 없음", "요약": None}
    return {"상황": rc_wx_classify(s), "상태": "Open-Meteo 예보", "요약": s}
