"""basic_core.py — 기본 추천(기존 app_test.py 방식)의 계산 부분만 함수로 옮긴 모듈.

app_test.py의 규칙을 그대로 따른다. 값·순서·예외 처리를 바꾸지 않았다.
- 후보: 제주_자동차거리_TOP3_최종.csv (출발관광지별 후보, 같은 목적지 중복 제거)
- 최근 RECENT_MONTHS개월 도착 기록이 없는 후보 제외(제주_관광지_관측기간.csv가 있을 때만)
- 점수: 접근성 점수 × 이동시간 가중치 + 수요여유점수_자동차 × (1 − 이동시간 가중치)
  · 모든 후보의 현재 교통 이동시간을 받았고 후보가 2곳 이상이며 시간이 서로 다를 때만 현재 교통으로 접근성 점수를 다시 계산
  · 그 밖에는 기존 거리점수_자동차를 사용
- 코난비치·코난해변은 한 곳으로 처리
신규 개인 맞춤 추천(recommend_core.py)과는 후보·분석 기준이 달라 섞지 않는다.
"""
from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd
import requests

RECENT_MONTHS = 3
WEIGHT_OPTIONS = {
    "⚖️ 균형 추천 (이동시간 50% · 수요 50%)": 0.5,
    "🚗 이동시간 우선 (이동시간 60% · 수요 40%)": 0.6,
    "🌿 수요 분산 우선 (이동시간 40% · 수요 60%)": 0.4,
}
OUTDOOR_TYPES = ["해수욕장", "폭포/계곡", "골프장", "오름", "명산", "관광농원", "목장"]
FILES = {
    "후보": "제주_자동차거리_TOP3_최종.csv",
    "경로": "제주_TOP3_실제도로경로.geojson",
    "좌표": "제주_중심관광지.csv",
    "관측기간": "제주_관광지_관측기간.csv",
}


def load_candidates(base):
    return pd.read_csv(base / FILES["후보"], encoding="utf-8-sig")


def load_routes(base):
    with open(base / FILES["경로"], "r", encoding="utf-8") as f:
        return json.load(f)


def load_locations(base):
    loc = pd.read_csv(base / FILES["좌표"], encoding="utf-8-sig")
    loc["mapX"] = pd.to_numeric(loc["mapX"], errors="coerce")
    loc["mapY"] = pd.to_numeric(loc["mapY"], errors="coerce")
    return loc.dropna(subset=["hubTatsNm", "mapX", "mapY"]).drop_duplicates(subset=["hubTatsNm"])


def load_observation(base):
    path = base / FILES["관측기간"]
    if not path.exists():
        return None
    ob = pd.read_csv(path, encoding="utf-8-sig")
    ob["최근관측월"] = pd.to_numeric(ob["최근관측월"], errors="coerce")
    return ob.dropna(subset=["최근관측월"]).drop_duplicates(subset=["관광지명"]).set_index("관광지명")


def month_index(yyyymm):
    yyyymm = int(yyyymm)
    return (yyyymm // 100) * 12 + (yyyymm % 100) - 1


def candidates_for(df, selected, observation):
    """출발지 후보 → (후보 표, 제외한 이름 목록). app_test.py 328~357행과 같은 처리."""
    c = df[df["출발관광지"] == selected].copy()
    c = c.drop_duplicates(subset=["목적지명_정리"], keep="first").copy()
    excluded = []
    if observation is not None and not observation.empty:
        data_end = month_index(observation["최근관측월"].max())
        last_seen = c["목적지명_정리"].map(observation["최근관측월"])
        months_since = last_seen.map(lambda v: data_end - month_index(v) if pd.notna(v) else 0)
        stale = months_since >= RECENT_MONTHS
        excluded = c.loc[stale, "목적지명_정리"].astype(str).tolist()
        c = c.loc[~stale].copy()
    return c, excluded


def traffic_jobs(candidates, selected, locations):
    """현재 교통 조회할 (후보 index → 출발·도착 좌표). 좌표가 없는 후보는 조회하지 않는다."""
    tl = locations.set_index("hubTatsNm")
    if selected not in tl.index:
        return {}
    s = tl.loc[selected]
    jobs = {}
    for idx, cand in candidates.iterrows():
        name = str(cand["목적지명_정리"])
        if name in tl.index:
            g = tl.loc[name]
            jobs[idx] = (float(s["mapX"]), float(s["mapY"]), float(g["mapX"]), float(g["mapY"]))
    return jobs


def naver_driving_minutes(start_lon, start_lat, goal_lon, goal_lat, client_id, client_secret, timeout=4):
    """네이버 Directions(trafast) 1건 → 분. 키가 없거나 실패하면 None (app_test.py와 같음)."""
    if not client_id or not client_secret:
        return None
    try:
        r = requests.get("https://maps.apigw.ntruss.com/map-direction/v1/driving",
                         headers={"x-ncp-apigw-api-key-id": client_id, "x-ncp-apigw-api-key": client_secret},
                         params={"start": f"{start_lon},{start_lat}", "goal": f"{goal_lon},{goal_lat}", "option": "trafast"},
                         timeout=timeout)
        r.raise_for_status()
        data = r.json()
        routes = data.get("route", {}).get("trafast", [])
        if data.get("code") == 0 and routes:
            return routes[0]["summary"]["duration"] / 60000
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass
    return None


def naver_many(coord_list, client_id, client_secret, max_workers=4):
    """여러 건을 동시에 조회(동시 호출 수 제한). 순서는 입력과 같다."""
    if not client_id or not client_secret or not coord_list:
        return [None] * len(coord_list)
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(coord_list)))) as ex:
        return list(ex.map(lambda a: naver_driving_minutes(*a, client_id, client_secret), coord_list))


def score(candidates, live_minutes, distance_weight):
    """현재 교통 이동시간(index → 분 또는 None) → 점수·순서. app_test.py 370~436행과 같은 계산.
    반환: (정렬된 후보, 현재 교통으로 점수를 계산했는지)"""
    c = candidates.copy()
    c["실시간이동시간_분"] = None
    for idx, m in (live_minutes or {}).items():
        if idx in c.index:
            c.at[idx, "실시간이동시간_분"] = m
    times = pd.to_numeric(c["실시간이동시간_분"], errors="coerce")
    c["실시간접근성점수"] = c["거리점수_자동차"].copy()
    used_live = bool(times.notna().all() and len(times) >= 2 and times.max() > times.min())
    if used_live:
        valid = times.notna()
        c.loc[valid, "실시간접근성점수"] = ((times.max() - times[valid]) / (times.max() - times.min())) * 100
    c["선택가중치점수"] = c["실시간접근성점수"] * distance_weight + c["수요여유점수_자동차"] * (1 - distance_weight)
    c = c.sort_values("선택가중치점수", ascending=False)
    c["중복제거용이름"] = c["목적지명_정리"].replace({"코난비치": "코난해변"})
    c = c.drop_duplicates(subset=["중복제거용이름"], keep="first")
    return c, used_live


def route_for(route_data, selected, destination):
    """저장된 실제 도로 경로(geojson) 중 출발지·목적지가 같은 첫 경로 또는 None"""
    for f in route_data.get("features", []):
        p = f.get("properties", {})
        if p.get("출발관광지") == selected and p.get("목적지명_정리") == destination:
            return f
    return None
