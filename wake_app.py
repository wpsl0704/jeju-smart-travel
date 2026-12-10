"""Streamlit Community Cloud 앱이 잠들지 않도록 주기적으로 접속해서 깨우는 스크립트.
GitHub Actions에서 실행됩니다 (.github/workflows/wake.yml).
기존 앱(app_test.py)과 신규 앱(app_v2.py)은 주소가 달라서 따로 잠드므로 둘 다 깨웁니다.
"""
import os
import time

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

# 깨울 앱 주소 목록. 새 앱 주소를 두 번째 줄에 넣으세요.
APP_URLS = [
    "https://jeju-smart-travel-ikvcjnnzr8geqdsxx7wnrx.streamlit.app/",
    "https://jeju-smart-travel-gnwoo9btejzhfc82xyybgw.streamlit.app/",
]
# GitHub 저장소 변수 STREAMLIT_APP_URLS(쉼표로 구분)가 있으면 그것을 씁니다.
if os.getenv("STREAMLIT_APP_URLS"):
    APP_URLS = [u.strip() for u in os.environ["STREAMLIT_APP_URLS"].split(",") if u.strip()]
APP_URLS = [u for u in APP_URLS if u.startswith("https://")]


def make_driver():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,900")
    return webdriver.Chrome(options=options)


def wake(url):
    driver = make_driver()
    try:
        driver.get(url)
        time.sleep(10)
        # 잠든 상태면 "Yes, get this app back up!" 버튼이 보임
        buttons = driver.find_elements(By.XPATH, "//button[contains(., 'get this app back up')]")
        if buttons:
            print(f"[잠듦 → 깨우기] {url}")
            buttons[0].click()
            time.sleep(60)  # 다시 켜질 때까지 대기
            print(f"[깨우기 완료] {url}")
        else:
            print(f"[이미 깨어 있음] {url}")
            time.sleep(20)  # 접속 상태를 잠시 유지
    except Exception as e:  # 한 앱이 실패해도 다른 앱은 계속 깨운다
        print(f"[실패] {url}: {e}")
    finally:
        driver.quit()


if not APP_URLS:
    print("깨울 앱 주소가 없습니다. APP_URLS에 https:// 로 시작하는 주소를 넣으세요.")
for u in APP_URLS:
    wake(u)
