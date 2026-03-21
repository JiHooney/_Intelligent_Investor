#!/usr/bin/env python3
"""
analyze_stock.py
─────────────────────────────────────────────────────────────────────────────
주식 종목 가치투자 체크리스트 자동 분석기

사용법:
    python analyze_stock.py AAPL        # 미국 주식 (티커 그대로)
    python analyze_stock.py 005930.KS   # 한국 주식 (종목코드.KS 또는 .KQ)
    c:/Users/hoeey/study/.venv/Scripts/python.exe analyze_stock.py AAPL

환경변수:
    ANTHROPIC_API_KEY   Claude AI 자동채점 사용 시 필수

자동 계산 항목 (yfinance 실시간 데이터):
    - 시가총액 Gate, 매출액 추세, 당기순이익, 부채비율, ROE, FCF, ROIC, 내재가치(DCF)

수동/AI 선택 항목:
    - 업종 추세, 사업 이해도, 연관 산업, 경제적 해자,
      경영진 자질, 배당정책, 장기 경쟁력
      → 항목마다 [1] 수동입력  [2] AI 자동계산 선택 가능
"""

import os
import re
import sys
import math
from dataclasses import dataclass, field
from pathlib import Path

# .env 파일 자동 로드 (python-dotenv)
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    load_dotenv(dotenv_path=_env_path, override=False)
except ImportError:
    pass  # dotenv 없어도 환경변수 직접 설정이면 동작함

try:
    import yfinance as yf
except ImportError:
    print("[오류] yfinance가 설치되지 않았습니다. pip install yfinance 를 실행하세요.")
    sys.exit(1)

try:
    import anthropic as _anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False

# Claude 클라이언트 (API 키 있을 때만 초기화)
_claude: '_anthropic.Anthropic | None' = None

def _get_claude():
    global _claude
    if not _ANTHROPIC_AVAILABLE:
        return None
    if _claude is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            return None
        _claude = _anthropic.Anthropic(api_key=api_key)
    return _claude


# ─── 상수 ──────────────────────────────────────────────────────────────────

WEIGHTS = {
    "시장환경":        0.08,
    "사업성/해자":     0.25,
    "재무지표":        0.25,
    "경영진/자본배분": 0.07,
    "내재가치/안전마진": 0.35,
}

# DCF 기본 가정 (기업 데이터 부족 시 fallback)
DCF_GROWTH_RATE_DEFAULT   = 0.05
DCF_TERMINAL_RATE         = 0.03
DCF_DISCOUNT_RATE_DEFAULT = 0.10
DCF_YEARS                 = 5


# ─── 유틸리티 ───────────────────────────────────────────────────────────────

def div(ch: str = '─', width: int = 58) -> str:
    return ch * width

def bar(score: float, max_s: int = 5) -> str:
    filled = max(0, min(5, round(score)))
    return '█' * filled + '░' * (max_s - filled)

def safe(val, default=0.0):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return val

def ask_score(prompt: str) -> float:
    """0~5 점수를 직접 입력받는다."""
    while True:
        try:
            v = float(input(f"  {prompt} [0~5]: ").strip())
            if 0 <= v <= 5:
                return v
            print("  → 0~5 사이 숫자를 입력하세요.")
        except (ValueError, KeyboardInterrupt):
            return 0.0


def choose_score(item_name: str, criteria: str, fd: 'FinData',
                 extra_context: str = "") -> tuple[float, str]:
    """
    수동입력 / AI 자동계산 중 선택하여 점수와 근거를 반환.
    Claude API 키가 없으면 자동으로 수동입력 모드로 전환.
    """
    claude = _get_claude()
    ai_available = claude is not None

    print(f"\n  ▶ {item_name}")
    print(f"    기준: {criteria}")

    if ai_available:
        print("    [1] 수동입력   [2] AI 자동계산")
        while True:
            choice = input("    선택 (1/2): ").strip()
            if choice in ("1", "2"):
                break
            print("    → 1 또는 2를 입력하세요.")
    else:
        print("    (AI 사용 불가 – ANTHROPIC_API_KEY 미설정, 수동입력 모드)")
        choice = "1"

    if choice == "1":
        score = ask_score(f"{item_name} 점수")
        return score, "수동 입력"
    else:
        return _ai_score(item_name, criteria, fd, extra_context, claude)


def _build_company_context(fd: 'FinData') -> str:
    """Claude 에게 전달할 기업 기본 컨텍스트 문자열 생성"""
    rev  = [f"{v/1e9:.1f}B" for v in fd.revenues[:4]]   if fd.revenues   else ["N/A"]
    ni   = [f"{v/1e9:.1f}B" for v in fd.net_incomes[:4]] if fd.net_incomes else ["N/A"]
    fcf  = [f"{v/1e9:.1f}B" for v in fd.fcfs[:4]]        if fd.fcfs        else ["N/A"]
    return (
        f"기업명: {fd.name} ({fd.ticker})\n"
        f"시장: {'미국' if fd.market == 'US' else '한국'}\n"
        f"시가총액: {fd.market_cap:.1f}조 원\n"
        f"현재 주가: {fd.currency} {fd.current_price:.2f}\n"
        f"매출 추세(최근→과거): {rev}\n"
        f"순이익 추세: {ni}\n"
        f"FCF 추세: {fcf}\n"
        f"ROE: {fd.roe:.1f}%  |  ROIC: {fd.roic:.1f}%  |  부채비율: {fd.debt_ratio:.1f}%\n"
    )


def _ai_score(item_name: str, criteria: str, fd: 'FinData',
              extra_context: str, claude) -> tuple[float, str]:
    """Claude API를 호출해 항목 점수(0~5)와 근거를 반환"""
    company_ctx = _build_company_context(fd)

    prompt = f"""당신은 가치투자 전문 애널리스트입니다.
아래 기업 정보를 바탕으로 주어진 평가 항목에 대해 0~5점(정수 또는 소수 첫째 자리)으로 점수를 매기고 근거를 서술하세요.

## 기업 정보
{company_ctx}
{extra_context}

## 평가 항목
항목명: {item_name}
평가 기준: {criteria}

## 응답 형식 (반드시 준수)
SCORE: <숫자>\nREASON: <한국어로 2~4문장의 사실 근거>

점수 기준: 5=매우 우수 / 4=우수 / 3=보통 / 2=미흡 / 1=매우 미흡 / 0=해당없음 또는 심각한 결함
재무제표 수치, 업종 특성, 시장 포지션 등 구체적 사실에 근거하여 평가하세요."""

    print(f"    🤖 Claude가 분석 중...", end="", flush=True)
    try:
        response = claude.messages.create(
            model="claude-opus-4-5",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        print(" 완료")

        # SCORE: 추출
        score_match = re.search(r"SCORE:\s*([0-9](?:\.[0-9])?)", text)
        reason_match = re.search(r"REASON:\s*(.+)", text, re.DOTALL)

        score  = float(score_match.group(1))  if score_match  else 3.0
        reason = reason_match.group(1).strip() if reason_match else text
        score  = max(0.0, min(5.0, score))

        print(f"    점수: {score:.1f}/5")
        print(f"    근거: {reason[:120]}{'...' if len(reason) > 120 else ''}")
        return score, f"AI: {reason}"

    except Exception as e:
        print(f" 실패 ({e})")
        print("    수동 입력으로 전환합니다.")
        score = ask_score(f"{item_name} 점수")
        return score, "수동 입력 (AI 실패 후 대체)"

def growth_score(values: list) -> float:
    """3~5년 데이터에서 성장 추세를 0~5 점수로 변환"""
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if len(vals) < 2:
        return 0.0
    increasing = sum(1 for i in range(1, len(vals)) if vals[i] > vals[i-1])
    ratio = increasing / (len(vals) - 1)
    # 100% 증가 → 5, 50% → 2.5, 0% → 0
    return round(ratio * 5, 1)


# ─── 데이터 수집 ────────────────────────────────────────────────────────────

@dataclass
class FinData:
    ticker:       str   = ""
    name:         str   = ""
    market:       str   = ""          # US / KR
    currency:     str   = "USD"
    market_cap:   float = 0.0         # 원화 환산 조원 단위
    current_price: float = 0.0

    revenues:     list  = field(default_factory=list)   # 연도별 매출 (최근→과거)
    net_incomes:  list  = field(default_factory=list)
    total_assets: list  = field(default_factory=list)
    total_debts:  list  = field(default_factory=list)
    equities:     list  = field(default_factory=list)
    fcfs:         list  = field(default_factory=list)   # FCF = CFO - CapEx
    roe:          float = 0.0
    roic:         float = 0.0
    debt_ratio:   float = 0.0         # 부채비율 (%)
    shares:       float = 0.0
    fcf_latest:   float = 0.0
    ebit:         float = 0.0
    tax_rate:     float = 0.25


def fetch(ticker_str: str) -> FinData:
    print(f"\n  데이터 수집 중: {ticker_str} ...")
    t = yf.Ticker(ticker_str)
    info = t.info or {}

    fd = FinData()
    fd.ticker   = ticker_str.upper()
    fd.name     = info.get("longName") or info.get("shortName") or ticker_str
    fd.currency = info.get("currency", "USD")
    fd.market   = "KR" if ticker_str.upper().endswith((".KS", ".KQ")) else "US"

    # 시가총액 → 원화 조원 단위
    mc_raw = safe(info.get("marketCap"))
    if fd.market == "KR":
        fd.market_cap = mc_raw / 1e12           # 원 → 조원
    else:
        krw_per_usd = 1350.0                    # 고정 환율 (실시간 필요 시 수정)
        fd.market_cap = mc_raw * krw_per_usd / 1e12

    fd.current_price = safe(info.get("currentPrice") or info.get("regularMarketPrice"))
    fd.shares        = safe(info.get("sharesOutstanding"))

    # 재무제표
    try:
        inc = t.financials          # 손익계산서 (연간)
        bal = t.balance_sheet
        cf  = t.cashflow

        def col_list(df, row_keys):
            """여러 가능한 행 이름 중 첫 번째 매칭된 행의 값 리스트 반환 (최신→과거)"""
            if df is None or df.empty:
                return []
            for key in row_keys:
                matched = [k for k in df.index if key.lower() in k.lower()]
                if matched:
                    return [safe(v) for v in df.loc[matched[0]].values.tolist()]
            return []

        fd.revenues     = col_list(inc, ["Total Revenue", "Revenue"])
        fd.net_incomes  = col_list(inc, ["Net Income"])
        fd.total_assets = col_list(bal, ["Total Assets"])
        fd.total_debts  = col_list(bal, ["Total Debt", "Long Term Debt"])
        fd.equities     = col_list(bal, ["Stockholders Equity", "Total Stockholder Equity"])
        cap_ex          = col_list(cf,  ["Capital Expenditure", "Capital Expenditures"])
        cfo             = col_list(cf,  ["Operating Cash Flow", "Total Cash From Operating Activities"])
        fd.ebit         = safe(col_list(inc, ["EBIT", "Operating Income"])[0] if col_list(inc, ["EBIT", "Operating Income"]) else 0)

        # FCF 계산
        if cfo and cap_ex:
            fd.fcfs = [safe(c) - abs(safe(k)) for c, k in zip(cfo, cap_ex)]
        elif cfo:
            fd.fcfs = cfo

        fd.fcf_latest = fd.fcfs[0] if fd.fcfs else 0.0

        # ROE
        ni  = fd.net_incomes[0] if fd.net_incomes else 0.0
        eq  = fd.equities[0]    if fd.equities    else 1.0
        fd.roe = (ni / eq * 100) if eq else 0.0

        # 부채비율 = 총부채 / 자기자본 * 100
        debt = fd.total_debts[0] if fd.total_debts else 0.0
        fd.debt_ratio = (debt / eq * 100) if eq else 0.0

        # ROIC = EBIT*(1-t) / (총자산 - 유동부채)
        ta = fd.total_assets[0] if fd.total_assets else 1.0
        cl = safe(bal.loc[[k for k in bal.index if "Current Liabilities" in k][0]].values[0]
                  if any("Current Liabilities" in k for k in bal.index) else 0)
        invested = max(ta - cl, 1)
        fd.roic = (fd.ebit * (1 - fd.tax_rate) / invested * 100) if invested else 0.0

        fd.tax_rate = max(0, min(0.5, 1 - (ni / fd.ebit) if fd.ebit else 0.25))

    except Exception as e:
        print(f"  ⚠️  재무제표 일부 수집 실패: {e}")

    return fd



# ─── DCF 변수 자동 추정 ─────────────────────────────────────────────────────

def estimate_fcf_growth_rate(fd: FinData) -> float:
    """
    과거 FCF 데이터로 연평균 성장률(CAGR)을 추정.
    FCF가 부족하면 매출 성장률 사용. 
    추정 불가 시 기본값 반환.
    """
    # 1순위: FCF 기반 CAGR
    rate = _calc_cagr(fd.fcfs)
    if rate is not None:
        return rate

    # 2순위: 매출 기반 CAGR
    rate = _calc_cagr(fd.revenues)
    if rate is not None:
        return rate

    # 3순위: 순이익 기반 CAGR
    rate = _calc_cagr(fd.net_incomes)
    if rate is not None:
        return rate

    return DCF_GROWTH_RATE_DEFAULT


def _calc_cagr(values: list) -> float | None:
    """
    리스트에서 CAGR 계산.
    yfinance 데이터는 [최신, ..., 과거] 순서.
    음수→양수 전환 등 예외 처리 포함.
    """
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if len(vals) < 2:
        return None

    latest = vals[0]    # 가장 최근
    oldest = vals[-1]   # 가장 과거
    n_years = len(vals) - 1

    # 둘 다 양수여야 CAGR 계산 가능
    if latest <= 0 or oldest <= 0:
        # 대안: 양수인 연도들만으로 평균 성장률 계산
        growth_rates = []
        for i in range(len(vals) - 1):
            newer, older = vals[i], vals[i + 1]
            if older > 0 and newer > 0:
                growth_rates.append((newer / older) - 1)
        if growth_rates:
            avg = sum(growth_rates) / len(growth_rates)
            return _cap_growth(avg)
        return None

    cagr = (latest / oldest) ** (1 / n_years) - 1
    return _cap_growth(cagr)


def _cap_growth(rate: float) -> float:
    """
    성장률을 합리적 범위로 제한.
    - 최소: -5% (역성장도 반영하되 극단 방지)
    - 최대: 25% (지나친 낙관 방지)
    """
    return max(-0.05, min(0.25, rate))


def estimate_discount_rate(fd: FinData) -> float:
    """
    할인율(WACC 대용) 추정.
    - 기본 무위험 수익률 + 리스크 프리미엄
    - 부채비율, ROE 변동성 등을 고려한 간이 추정
    """
    risk_free = 0.043   # 미국 10년 국채 수익률 (~4.3%)

    # 기업 규모별 리스크 프리미엄
    if fd.market_cap >= 100:        # 100조 이상 (메가캡)
        size_premium = 0.04
    elif fd.market_cap >= 10:       # 10조 이상 (대형)
        size_premium = 0.05
    elif fd.market_cap >= 1:        # 1조 이상 (중형)
        size_premium = 0.06
    else:                           # 소형
        size_premium = 0.08

    # 부채비율에 따른 추가 리스크
    if fd.debt_ratio > 200:
        debt_premium = 0.03
    elif fd.debt_ratio > 100:
        debt_premium = 0.02
    elif fd.debt_ratio > 50:
        debt_premium = 0.01
    else:
        debt_premium = 0.0

    # 수익성 불안정 시 추가 리스크
    profit_premium = 0.0
    if fd.net_incomes:
        negatives = sum(1 for ni in fd.net_incomes if ni < 0)
        if negatives > 0:
            profit_premium = 0.02 * negatives

    wacc = risk_free + size_premium + debt_premium + profit_premium

    # 합리적 범위 제한 (7% ~ 20%)
    return max(0.07, min(0.20, wacc))


def estimate_dcf_params(fd: FinData) -> dict:
    """
    기업의 과거 재무 데이터를 분석해 DCF 파라미터를 자동 추정.
    반환: {'growth_rate', 'discount_rate', 'terminal_rate', 'years', 'details'}
    """
    growth = estimate_fcf_growth_rate(fd)
    discount = estimate_discount_rate(fd)

    # 터미널 성장률: 할인율보다 반드시 낮아야 함
    terminal = min(DCF_TERMINAL_RATE, discount - 0.02)

    # 성장률이 할인율보다 높으면 → 성장률을 약간 보수적으로 조정
    # (DCF에서 growth > discount는 수학적으로 문제없지만 비현실적일 수 있음)
    if growth >= discount:
        growth = discount - 0.01

    details = (
        f"추정 FCF 성장률: {growth*100:.1f}% | "
        f"할인율(WACC): {discount*100:.1f}% | "
        f"영구성장률: {terminal*100:.1f}%"
    )

    return {
        'growth_rate': growth,
        'discount_rate': discount,
        'terminal_rate': terminal,
        'years': DCF_YEARS,
        'details': details,
    }

# ─── 자동 채점 로직 ─────────────────────────────────────────────────────────

def score_revenue(fd: FinData) -> tuple[float, str]:
    s = growth_score(list(reversed(fd.revenues)))
    note = f"매출 추세: {[f'{v/1e9:.1f}B' for v in fd.revenues[:4]]}"
    return s, note

def score_net_income(fd: FinData) -> tuple[float, str]:
    s = growth_score(list(reversed(fd.net_incomes)))
    note = f"순이익 추세: {[f'{v/1e9:.1f}B' for v in fd.net_incomes[:4]]}"
    return s, note

def score_total_assets(fd: FinData) -> tuple[float, str]:
    s = growth_score(list(reversed(fd.total_assets)))
    note = f"자산 추세: {[f'{v/1e9:.1f}B' for v in fd.total_assets[:4]]}"
    return s, note

def score_debt_ratio(fd: FinData) -> tuple[float, str]:
    dr = fd.debt_ratio
    if   dr < 50:   s = 5.0
    elif dr < 100:  s = 4.0
    elif dr < 150:  s = 3.0
    elif dr < 200:  s = 2.0
    elif dr < 300:  s = 1.0
    else:           s = 0.0
    return s, f"부채비율: {dr:.1f}%"

def score_roe(fd: FinData) -> tuple[float, str]:
    roe = fd.roe
    if   15 <= roe <= 30: s = 5.0
    elif 10 <= roe < 15 or 30 < roe <= 40: s = 4.0
    elif  5 <= roe < 10: s = 3.0
    elif  0 <= roe <  5: s = 2.0
    elif roe < 0:         s = 0.0
    else:                 s = 1.0
    return s, f"ROE: {roe:.1f}%"

def score_fcf(fd: FinData) -> tuple[float, str]:
    pos = sum(1 for f in fd.fcfs[:5] if f > 0)
    total = min(len(fd.fcfs), 5)
    s = (pos / total * 5) if total else 0.0
    note = f"FCF 플러스 비율: {pos}/{total}년, 최근: {fd.fcf_latest/1e9:.2f}B"
    return round(s, 1), note

def score_roic(fd: FinData) -> tuple[float, str]:
    r = fd.roic
    if   r >= 20: s = 5.0
    elif r >= 15: s = 4.0
    elif r >= 10: s = 3.0
    elif r >=  5: s = 2.0
    elif r >   0: s = 1.0
    else:         s = 0.0
    return s, f"ROIC: {r:.1f}%"

def score_dcf(fd: FinData) -> tuple[float, str]:
    """
    DCF 내재가치 평가.
    과거 재무제표를 기반으로 성장률·할인율을 자동 추정.
    """
    fcf = fd.fcf_latest
    if fcf <= 0 or fd.shares <= 0:
        return 0.0, "FCF is negative or share count is invalid"

    # ★ 핵심 변경: 기업별 파라미터 자동 추정
    params = estimate_dcf_params(fd)
    g = params['growth_rate']
    r = params['discount_rate']
    t = params['terminal_rate']
    n = params['years']

    if r <= t:
        return 0.0, "Discount rate must be greater than terminal growth rate"

    pv = 0.0

    # 명시적 예측 기간 (5년)
    for yr in range(1, n + 1):
        fcf_yr = fcf * (1 + g) ** yr
        pv += fcf_yr / (1 + r) ** yr

    # 터미널 밸류
    fcf_final = fcf * (1 + g) ** n
    terminal = fcf_final * (1 + t) / (r - t)
    pv += terminal / (1 + r) ** n

    equity_value = pv
    intrinsic = equity_value / fd.shares

    if intrinsic <= 0:
        return 0.0, "Intrinsic value is zero or negative"

    price = fd.current_price
    if price <= 0:
        return 0.0, "Current price is missing"

    margin_of_safety = (intrinsic - price) / intrinsic * 100

    # DCF는 0~10점 스케일로 세분화
    if margin_of_safety >= 30:
        s = 10.0
    elif margin_of_safety >= 20:
        s = 8.0
    elif margin_of_safety >= 10:
        s = 6.0
    elif margin_of_safety >= 0:
        s = 4.0
    elif margin_of_safety >= -20:
        s = 2.0
    else:
        s = 0.0

    note = (
        f"Intrinsic: {fd.currency} {intrinsic:,.2f} "
        f"/ Price: {fd.currency} {price:,.2f} "
        f"/ MOS: {margin_of_safety:.1f}% "
        f"| {params['details']}"
    )
    return s, note


# ─── Gate Check ─────────────────────────────────────────────────────────────

def gate_check(fd: FinData) -> bool:
    mc = fd.market_cap
    if fd.market == "KR":
        threshold = 0.5      # 5,000억 = 0.5조
        label = "5,000억 원"
    else:
        threshold = 10.0     # 10조 원
        label = "10조 원"

    print(div('═'))
    print("  [ 필수 불가결 조건 (Gate Check) ]")
    print(div('═'))
    print(f"  {fd.name} ({fd.ticker})")
    print(f"  시가총액: {mc:.2f}조 원 ({fd.market})")
    print(f"  조건: {label} 이상")
    passed = mc >= threshold
    print(f"  결과: {'✅ PASS' if passed else '🚫 FAIL'}")
    print()
    if not passed:
        print("  시가총액 조건 미충족 → 분석을 중단합니다.")
        print(div('═'))
    return passed


# ─── 전체 분석 ───────────────────────────────────────────────────────────────

def run_analysis(fd: FinData):
    print(div('═'))
    print(f"  [ {fd.name} ({fd.ticker}) 가치투자 체크리스트 분석 ]")
    print(div('═'))

    # (항목명, 점수, 근거, 항목 최대점수)
    results: dict[str, list[tuple[str, float, str, float]]] = {k: [] for k in WEIGHTS}

    # ── 섹션 1: 시장환경 ────────────────────────────────────────────────────
    print("\n[ 섹션 1 ] 시장환경  (가중치 8%)")
    print(div())
    s1, n1 = choose_score(
        "업종/섹터 추세",
        "해당 종목 업종 지수가 상승 또는 횡보 중인가 (장기 하락 업종은 감점)",
        fd,
        extra_context=f"섹터: {fd.ticker} 소속 업종 추세를 최근 1~2년 기준으로 평가하세요."
    )
    results["시장환경"].append(("업종/섹터 추세", s1, n1, 5.0))

    # ── 섹션 2: 사업성/해자 ─────────────────────────────────────────────────
    print("\n[ 섹션 2 ] 사업성/경제적 해자  (가중치 25%)")
    print(div())
    s2a, n2a = choose_score(
        "사업 내용",
        "성장성, 경쟁우위, 트렌드 부합 여부",
        fd
    )
    s2b, n2b = choose_score(
        "연관 산업",
        "신성장 산업(AI, 클린에너지, 바이오 등)과의 연결성",
        fd
    )
    s2c, n2c = choose_score(
        "이해 가능한 비즈니스",
        "핵심 수익구조를 10분 내 명확히 설명할 수 있는가 (버핏 기준)",
        fd
    )
    s2d, n2d = choose_score(
        "경제적 해자",
        "브랜드, 네트워크 효과, 전환비용, 원가우위 중 1개 이상 강력히 보유",
        fd
    )
    results["사업성/해자"] += [
        ("사업 내용",            s2a, n2a, 5.0),
        ("연관 산업",            s2b, n2b, 5.0),
        ("이해 가능한 비즈니스", s2c, n2c, 5.0),
        ("경제적 해자",          s2d, n2d, 5.0),
    ]

    # ── 섹션 3: 재무지표 (자동) ─────────────────────────────────────────────
    print("\n[ 섹션 3 ] 재무지표  (가중치 25%)")
    print(div())
    auto3 = [
        ("매출액 3년 추세",       *score_revenue(fd)),
        ("당기순이익 추세",       *score_net_income(fd)),
        ("자산총계 추세",         *score_total_assets(fd)),
        ("부채비율",              *score_debt_ratio(fd)),
        ("ROE",                   *score_roe(fd)),
        ("자유현금흐름 (FCF)",    *score_fcf(fd)),
        ("자본 효율성 (ROIC)",    *score_roic(fd)),
    ]
    for name, score, note in auto3:
        results["재무지표"].append((name, score, note, 5.0))
        print(f"  {bar(score)}  {score:.1f}/5  {name}")
        print(f"          └─ {note}")

    # ── 섹션 4: 경영진/자본배분 ─────────────────────────────────────────────
    print("\n[ 섹션 4 ] 경영진/자본배분  (가중치 7%)")
    print(div())
    s4a, n4a = choose_score(
        "자질/도덕성",
        "과거 자본배분 이력, 주주친화성, 위기 시 대응 능력",
        fd,
        extra_context="CEO 및 경영진의 자사주 매입, M&A 이력, 위기 대응 사례를 참고하세요."
    )
    s4b, n4b = choose_score(
        "배당정책",
        "배당의 일관성, 배당성향, 주주가치 환원 여부",
        fd
    )
    results["경영진/자본배분"] += [
        ("자질/도덕성", s4a, n4a, 5.0),
        ("배당정책",    s4b, n4b, 5.0),
    ]

    # ── 섹션 5: 내재가치/안전마진 ────────────────────────────────────────────
    print("\n[ 섹션 5 ] 내재가치/안전마진  (가중치 35%)")
    print(div())
    dcf_score, dcf_note = score_dcf(fd)
    print(f"  🤖 DCF 내재가치 자동 계산:")
    print(f"     {dcf_note}")
    print(f"     {bar(dcf_score, 10)}  {dcf_score:.1f}/10")
    s5b, n5b = choose_score(
        "장기 경쟁력",
        "10년 뒤에도 현재의 경쟁우위와 수익구조가 유지될 가능성",
        fd
    )
    results["내재가치/안전마진"] += [
        ("내재가치 평가 (DCF)", dcf_score, dcf_note, 10.0),
        ("장기 경쟁력",         s5b,       n5b, 5.0),
    ]

    # ── 총점 계산 ─────────────────────────────────────────────────────────
    print()
    print(div('═'))
    print("  [ 최종 결과 ]")
    print(div('═'))

    total = 0.0
    for section, weight in WEIGHTS.items():
        items = results[section]
        if not items:
            continue
        normalized_avg = sum((s / max_s) for _, s, _, max_s in items) / len(items)
        avg = normalized_avg * 5
        weighted = normalized_avg * weight * 100
        total += weighted
        print(f"\n  [{section}]  가중치 {weight*100:.0f}%  →  섹션평균 {avg:.2f}/5  →  가중점수 {weighted:.1f}점")
        for name, score, note, max_score in items:
            if note.startswith("AI:"):
                tag = "🤖 AI"
            elif note == "수동 입력" or "수동 입력" in note:
                tag = "👤 수동"
            else:
                tag = "🔢 자동"
            print(f"    [{tag}] {bar(score, int(max_score))} {score:.1f}/{max_score:.0f}  {name}")
            if note not in ("수동 입력",) and not note.startswith("수동 입력"):
                display = note.replace("AI: ", "")
                print(f"          └─ {display[:130]}{'...' if len(display) > 130 else ''}")

    print()
    print(div('═'))
    print(f"  총점: {total:.1f} / 100")
    print(div('─'))

    if   total >= 80: verdict = "고확신 가치투자 후보  →  목표 비중 내 분할매수 검토"
    elif total >= 70: verdict = "우수 후보  →  할인 구간 대기 후 진입 검토"
    elif total >= 60: verdict = "잠재력 있으나 확신 부족  →  신중히 관찰"
    elif total >= 50: verdict = "목표 달성 가능성 낮음  →  보류"
    else:             verdict = "가치주 부적합  →  투자 제외"

    print(f"  판정: {verdict}")
    print(div('═'))

    print("""
  점수 해석 기준:
    80점 이상   확실히 목표 달성 가능한 종목
    70~79점    목표 달성 잠재력이 높은 종목
    60~69점    잠재력은 있으나 확신 부족
    50~59점    목표 달성 가능성 낮음
    50점 미만   목표 달성 어려운 종목
""")


# ─── 진입점 ──────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        ticker = input("분석할 종목 티커를 입력하세요 (예: AAPL, 005930.KS): ").strip()
    else:
        ticker = sys.argv[1].strip()

    if not ticker:
        print("[오류] 티커를 입력하세요.")
        sys.exit(1)

    # API 키 안내
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    if has_key and _ANTHROPIC_AVAILABLE:
        print("  ✅ Claude AI 자동채점 사용 가능 (AI 자동계산 선택 옵션이 활성화됩니다)")
    else:
        print("  ℹ️  AI 자동채점 비활성화 – .env 파일에 API 키를 설정하면 AI 분석이 가능합니다.")
        print("      방법: 같은 폴더의 .env 파일을 열고 아래처럼 입력하세요.")
        print("          ANTHROPIC_API_KEY=sk-ant-여기에키입력")
    print()

    fd = fetch(ticker)

    if not gate_check(fd):
        sys.exit(0)

    run_analysis(fd)


if __name__ == "__main__":
    main()
