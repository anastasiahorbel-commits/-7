#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Релігійність німців: віра, приналежність, практика — за когортами (роком народження)
та хвилями опитування (EVS/WVS), а також прогноз-діапазон на 2036 рік.

ДАНІ (лише ті, що надані):
  • ZA7503_v3-0-0_sav.zip  — EVS Trends 1981–2017
  • F00011409-Trends_VS_1981_2022_sav_v4_1__1_.zip — WVS Trends 1981–2022
  Береться ТІЛЬКИ Німеччина (S003 == 276).

ПОКАЗНИКИ (усі бінарні, частка у %):
  • ВІРА        — вірить у Бога (F050 = «Так»)
  • ПРИНАЛЕЖНІСТЬ — належить до релігійної конфесії (F025 ≠ 0)
  • ПРАКТИКА    — відвідує богослужіння щонайменше раз на місяць (F028 ≤ 3)

ЗАПУСК:
  python germany_religiosity.py \
      --evs  /шлях/ZA7503_v3-0-0_sav.zip \
      --wvs  /шлях/F00011409-Trends_VS_1981_2022_sav_v4_1__1_.zip \
      --out  результати

Потрібні лише: numpy, pandas, matplotlib (+ поруч файл sav_reader.py).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import zipfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sav_reader as sr  # noqa: E402

# ----------------------------------------------------------------------------
# 0. КОНФІГУРАЦІЯ
# ----------------------------------------------------------------------------
GERMANY = 276                       # ISO-код Німеччини (S003)
MIN_AGE = 18                        # однакова вікова межа для всіх хвиль
MIN_CELL_N = 100                    # менше спостережень у клітинці когорта×хвиля — не показуємо (шум)
TARGET_YEAR = 2036
N_BOOT = 300                        # кількість bootstrap-повторів
SEED = 20261203
CI_LEVEL = (5, 95)                  # межі діапазону прогнозу (90%)
USE_SOURCE_EFFECT = False           # поправка на «ефект програми» EVS/WVS (за бектестом краще без неї; див. перевірку стійкості)

COHORT_EDGES = [1880, 1925, 1935, 1945, 1955, 1965, 1975, 1985, 2025]
COHORT_LABELS = ["до 1925", "1926–35", "1936–45", "1946–55",
                 "1956–65", "1966–75", "1976–85", "1986–2000"]

INDICATORS = {                      # ключ -> (назва, пояснення)
    "belief":   ("Віра",          "вірить у Бога"),
    "belong":   ("Приналежність", "належить до конфесії"),
    "practice": ("Практика",      "ходить на богослужіння ≥ 1 разу на місяць"),
}
EAST_NUMERIC = set([276012, 276013, 276014, 276015, 276016] + list(range(276020, 276035)))
EAST_NUTS1 = {"DE4", "DE8", "DED", "DEE", "DEG"}   # Бранденбург, Мекл.-Передня Померанія, Саксонія, С.-Ангальт, Тюрингія


# ----------------------------------------------------------------------------
# 1. ЗАВАНТАЖЕННЯ
# ----------------------------------------------------------------------------
def ensure_sav(path: str, cache_dir: str) -> str:
    """Якщо дано .zip — розпаковує .sav у cache_dir і повертає шлях до нього."""
    if not path.lower().endswith(".zip"):
        return path
    with zipfile.ZipFile(path) as z:
        sav = [n for n in z.namelist() if n.lower().endswith(".sav")]
        if not sav:
            raise FileNotFoundError(f"У {path} немає .sav")
        target = os.path.join(cache_dir, os.path.basename(sav[0]))
        if not os.path.exists(target):
            print(f"  розпаковую {os.path.basename(sav[0])} ...")
            z.extract(sav[0], cache_dir)
            extracted = os.path.join(cache_dir, sav[0])
            if extracted != target:
                os.replace(extracted, target)
        return target


def load_germany(path: str, source: str) -> pd.DataFrame:
    """Читає лише потрібні змінні та лише німецькі рядки з .sav."""
    meta = sr.read_sav_meta(path)
    up = {n.upper(): n for n in meta.names}          # регістронезалежні імена (S002VS / s002vs)

    def col(name):
        if name.upper() not in up:
            raise KeyError(f"У файлі {source} немає змінної {name}")
        return up[name.upper()]

    core = ["S002VS", "S003", "S020", "X002", "X003", "S017", "F050", "F025", "F028"]
    region_candidates = ["X048_EVS", "X048WVS", "X048A_N1", "X048H_N1"]
    region = [r for r in region_candidates if r.upper() in up]
    names = [col(c) for c in core] + [up[r.upper()] for r in region]
    s003 = col("S003")
    data, _ = sr.read_sav_columns(path, names, row_filter=lambda p: p[s003] == GERMANY,
                                  filter_columns=[s003], meta=meta)
    raw = pd.DataFrame({k.upper(): v for k, v in data.items()})
    out = pd.DataFrame({
        "SOURCE": source,
        "WAVE": raw["S002VS"], "YEAR": raw["S020"].astype(int),
        "BIRTH_RAW": raw["X002"], "AGE_RAW": raw["X003"], "W_RAW": raw["S017"],
        "F050": raw["F050"], "F025": raw["F025"], "F028": raw["F028"],
    })
    out["EAST"] = east_flag(raw, region)
    return out


def east_flag(raw: pd.DataFrame, region_cols: list) -> pd.Series:
    """1 = нові землі (колишня НДР), 0 = старі землі / Берлін, NaN = регіон невідомий."""
    east = pd.Series(np.nan, index=raw.index)
    for c in region_cols:
        v = raw[c.upper()]
        if v.dtype.kind in "fi":                       # числові коди регіону (EVS 1981–1999, WVS)
            ok = v > 0
            east[ok & east.isna()] = v[ok & east.isna()].isin(EAST_NUMERIC).astype(float)
        else:                                          # NUTS-1 (EVS 2008, 2017)
            s = v.astype(str).str.strip().str.upper()
            ok = s.str.startswith("DE")
            m = ok & east.isna()
            east[m] = s[m].isin(EAST_NUTS1).astype(float)
    return east


# ----------------------------------------------------------------------------
# 2. ГАРМОНІЗАЦІЯ ТА ЗВАЖУВАННЯ
# ----------------------------------------------------------------------------
def build_dataset(evs: pd.DataFrame, wvs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = pd.concat([evs, wvs], ignore_index=True)
    log = {"рядків Німеччини (усі)": len(df)}

    df = df[df["W_RAW"] > 0].copy()
    log["після відкидання нульових ваг"] = len(df)

    # рік народження: X002; якщо немає — рік опитування мінус вік
    birth = np.where(df["BIRTH_RAW"] > 0, df["BIRTH_RAW"],
                     np.where(df["AGE_RAW"] > 0, df["YEAR"] - df["AGE_RAW"], np.nan))
    age = np.where(df["AGE_RAW"] > 0, df["AGE_RAW"], df["YEAR"] - birth)
    df["BIRTH"], df["AGE"] = birth, age
    df = df[df["BIRTH"].notna() & (df["AGE"] >= MIN_AGE)].copy()
    log[f"після відбору віку ≥ {MIN_AGE} та відомого року народження"] = len(df)

    n_no_region = int(df["EAST"].isna().sum())
    df = df[df["EAST"].notna()].copy()
    log["відкинуто через невідомий регіон"] = n_no_region

    # показники: 1/0 або NaN
    df["belief"] = np.where(df["F050"].isin([0, 1]), df["F050"], np.nan)
    df["belong"] = np.where(df["F025"] == 0, 0.0, np.where(df["F025"] > 0, 1.0, np.nan))
    df["practice"] = np.where(df["F028"].between(1, 3), 1.0, np.where(df["F028"].between(4, 8), 0.0, np.nan))

    df["COHORT"] = pd.cut(df["BIRTH"], bins=COHORT_EDGES, labels=COHORT_LABELS, right=True)
    df["COHORT_IDX"] = df["COHORT"].cat.codes
    df["SURVEY"] = df["SOURCE"] + " " + df["YEAR"].astype(str)
    df["WVS"] = (df["SOURCE"] == "WVS").astype(float)
    df = df.reset_index(drop=True)
    return df, log


def poststratify(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """
    Виправляє частку Сходу у кожному опитуванні.

    Проблема: у WVS 1997 та 2006 східні землі складають ~50% вибірки, а ваги це не
    виправляють (у EVS ваги коректні: Схід ≈ 16–20%). Без корекції національні
    оцінки були б зміщені в бік секулярності.
    Цільова частка Сходу: береться з опитувань, де ваги коректні (частка < 30%),
    а для 1997 та 2006 — лінійна інтерполяція між сусідніми коректними опитуваннями.
    """
    shares = {}
    for s, g in df.groupby("SURVEY"):
        shares[s] = np.average(g["EAST"], weights=g["W_RAW"])
    year_of = df.groupby("SURVEY")["YEAR"].first().to_dict()
    ok = {s: v for s, v in shares.items() if v < 0.30}
    ok_years = np.array(sorted(year_of[s] for s in ok))
    ok_vals = np.array([ok[s] for s in sorted(ok, key=lambda s: year_of[s])])

    w = df["W_RAW"].copy()
    rows = []
    for s, g in df.groupby("SURVEY"):
        cur = shares[s]
        tgt = cur if s in ok else float(np.interp(year_of[s], ok_years, ok_vals))
        idx = g.index
        if 0 < cur < 1:
            fe, fw = tgt / cur, (1 - tgt) / (1 - cur)
            w.loc[idx] = np.where(g["EAST"] == 1, g["W_RAW"] * fe, g["W_RAW"] * fw)
        w.loc[idx] = w.loc[idx] / w.loc[idx].mean()          # кожне опитування має середню вагу 1
        rows.append({"SURVEY": s, "YEAR": year_of[s], "East share raw": cur, "East share target": tgt,
                     "reweighted": s not in ok})
    info = pd.DataFrame(rows).sort_values("YEAR").reset_index(drop=True)
    return w, info


# ----------------------------------------------------------------------------
# 3. ОПИСОВА СТАТИСТИКА: когорта × хвиля
# ----------------------------------------------------------------------------
def wshare(y: np.ndarray, w: np.ndarray):
    """Зважена частка, ефективний n (за Кішем) та 95% довірчий інтервал."""
    m = ~np.isnan(y)
    y, w = y[m], w[m]
    if len(y) == 0:
        return np.nan, 0, 0.0, np.nan, np.nan
    p = np.average(y, weights=w)
    neff = w.sum() ** 2 / (w ** 2).sum()
    se = np.sqrt(p * (1 - p) / neff)
    return p, len(y), neff, max(0, p - 1.96 * se), min(1, p + 1.96 * se)


def wave_labels(df: pd.DataFrame) -> dict:
    lab = {}
    for w, g in df.groupby("WAVE"):
        yrs = "/".join(str(y) for y in sorted(g["YEAR"].unique()))
        lab[int(w)] = f"Хвиля {int(w)}\n{yrs}"
    return lab


def cohort_wave_table(df: pd.DataFrame, ind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Повертає (% по когорті×хвилі, n по когорті×хвилі). Клітинки з n < MIN_CELL_N -> NaN."""
    pct = pd.DataFrame(index=COHORT_LABELS, columns=sorted(df["WAVE"].unique().astype(int)), dtype=float)
    nn = pct.copy()
    for (c, w), g in df.groupby(["COHORT", "WAVE"], observed=True):
        p, n, *_ = wshare(g[ind].to_numpy(float), g["W"].to_numpy(float))
        nn.loc[c, int(w)] = n
        pct.loc[c, int(w)] = 100 * p if n >= MIN_CELL_N else np.nan
    return pct, nn


def national_series(df: pd.DataFrame, ind: str, region: str | None = None) -> pd.DataFrame:
    rows = []
    d = df if region is None else df[df["EAST"] == (1 if region == "east" else 0)]
    for (yr, src, wv), g in d.groupby(["YEAR", "SOURCE", "WAVE"]):
        p, n, neff, lo, hi = wshare(g[ind].to_numpy(float), g["W"].to_numpy(float))
        if n >= MIN_CELL_N:
            rows.append({"YEAR": yr, "SOURCE": src, "WAVE": int(wv), "pct": 100 * p, "lo": 100 * lo,
                         "hi": 100 * hi, "n": n})
    return pd.DataFrame(rows).sort_values("YEAR").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. МОДЕЛІ (зважена логістична регресія, IRLS на numpy)
# ----------------------------------------------------------------------------
def fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-4, maxit: int = 60) -> np.ndarray:
    w = w / w.mean()
    beta = np.zeros(X.shape[1])
    pen = ridge * np.eye(X.shape[1])
    pen[0, 0] = 0.0                                    # інтерсепт не штрафуємо
    for _ in range(maxit):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        v = np.clip(p * (1 - p), 1e-9, None) * w
        z = eta + (y - p) / np.clip(p * (1 - p), 1e-9, None)
        new = np.linalg.solve(X.T @ (X * v[:, None]) + pen, X.T @ (v * z))
        if np.max(np.abs(new - beta)) < 1e-8:
            beta = new
            break
        beta = new
    return beta


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


# ----------------------------------------------------------------------------
# 4a. МОДЕЛІ: єдина схема коефіцієнтів
#   period : [1, t, схід, WVS]
#   apc    : [1, вік, вік², t, γ1..γ7, схід, WVS]     (вік + період + когорти)
#   cohort : [1, вік, вік², γ1..γ7, схід, WVS]         (вік + когорти, без періоду)
# t = (рік − 2000)/10, вік = (вік − 50)/10, γ — ефекти когорт відносно «до 1925»
# ----------------------------------------------------------------------------
NK = len(COHORT_LABELS)
COHORT_MID = np.array([1915, 1930.5, 1940.5, 1950.5, 1960.5, 1970.5, 1980.5, 1993.0])
LAST_OBSERVED_BIRTH = 2000


@dataclass
class Scenario:
    key: str
    name: str
    kind: str                # 'period' | 'apc' | 'cohort'
    recent_only: bool = False
    cohort_extrap: str = "plateau"   # 'trend' | 'plateau' — що робити з когортами, народженими після 2000
    structure: str = "S1"            # S1 — вікова структура 2017–18; S2 — «населення старіє»


BASE_SCENARIOS = [
    Scenario("A", "A · Лінійний тренд періоду (усі хвилі)", "period"),
    Scenario("B", "B · Лінійний тренд періоду (останні ~12 років)", "period", recent_only=True),
    Scenario("C", "C · Вік+період+когорти, усі тренди тривають", "apc", cohort_extrap="trend"),
    Scenario("D", "D · Лише зміна поколінь (без періодного тренду)", "cohort", cohort_extrap="plateau"),
]


def all_scenarios() -> list[Scenario]:
    """Сценарії A, B (не залежать від структури населення) та C, D × дві вікові структури."""
    out = []
    for sc in BASE_SCENARIOS:
        if sc.kind == "period":
            out.append(sc)
        else:
            for st, nm in (("S1", "структура 2018"), ("S2", "населення старіє")):
                out.append(Scenario(f"{sc.key}-{st}", f"{sc.name} [{nm}]", sc.kind,
                                    cohort_extrap=sc.cohort_extrap, structure=st))
    return out


def _cohort_dummies(idx):
    D = np.zeros((len(idx), NK - 1))
    for j in range(1, NK):
        D[:, j - 1] = (idx == j)
    return D


def design(kind: str, year, age, cohort_idx, east, wvs) -> np.ndarray:
    year, age = np.asarray(year, float), np.asarray(age, float)
    t, a = (year - 2000) / 10, (age - 50) / 10
    e = np.asarray(east, float)
    w = np.asarray(wvs, float) * float(USE_SOURCE_EFFECT)
    one = np.ones(len(t))
    if kind == "period":
        return np.column_stack([one, t, e, w])
    D = _cohort_dummies(np.asarray(cohort_idx))
    if kind == "apc":
        return np.column_stack([one, a, a ** 2, t, D, e, w])
    return np.column_stack([one, a, a ** 2, D, e, w])


def design_df(kind: str, d: pd.DataFrame) -> np.ndarray:
    return design(kind, d["YEAR"], d["AGE"], d["COHORT_IDX"].to_numpy(), d["EAST"].to_numpy(), d["WVS"].to_numpy())


def fit_scenario_model(sc: Scenario, d: pd.DataFrame, ind: str) -> np.ndarray:
    d = d[d[ind].notna()]
    if sc.kind == "period" and sc.recent_only:
        d = d[d["YEAR"] >= d["YEAR"].max() - 12]
    return fit_logit(design_df(sc.kind, d), d[ind].to_numpy(float), d["W"].to_numpy(float))


def unpack(kind: str, beta: np.ndarray) -> dict:
    if kind == "period":
        return dict(b0=beta[0], ba=0.0, ba2=0.0, bt=beta[1], gam=np.zeros(NK), be=beta[2], bw=beta[3])
    if kind == "apc":
        return dict(b0=beta[0], ba=beta[1], ba2=beta[2], bt=beta[3], gam=np.concatenate([[0.0], beta[4:4 + NK - 1]]),
                    be=beta[-2], bw=beta[-1])
    return dict(b0=beta[0], ba=beta[1], ba2=beta[2], bt=0.0, gam=np.concatenate([[0.0], beta[3:3 + NK - 1]]),
                be=beta[-2], bw=beta[-1])


def cohort_term(gam: np.ndarray, birth: np.ndarray, extrap: str) -> np.ndarray:
    """Ефект когорти за роком народження; для народжених після 2000 — тренд або плато."""
    idx = np.digitize(birth, COHORT_EDGES[1:-1])
    g = gam[idx].copy()
    if extrap == "trend":
        slope = np.polyfit(COHORT_MID[-3:], gam[-3:], 1)[0]
        late = birth > LAST_OBSERVED_BIRTH
        g[late] = gam[-1] + slope * (birth[late] - COHORT_MID[-1])
    return g


@dataclass
class Reference:
    """Стандарт для прогнозу: частка Сходу, частка WVS у останніх опитуваннях, вікова структура."""
    east_share: float
    wvs_share: float
    age_w: dict


def age_weights(df: pd.DataFrame, structure: str):
    """Вікова структура дорослого населення (18–95) для прогнозу."""
    last = df[df["YEAR"] >= df["YEAR"].max() - 1]
    ages = np.arange(MIN_AGE, 96)
    w1 = np.array([last.loc[last["AGE"].round() == a, "W"].sum() for a in ages], float)
    w1 = np.convolve(np.pad(w1, 2, mode="edge"), np.ones(5) / 5, mode="valid")   # легке згладжування
    w1 /= w1.sum()
    if structure == "S1":
        return ages, w1
    shift = TARGET_YEAR - int(round(last["YEAR"].mean()))
    w2 = np.zeros_like(w1)
    for i, a in enumerate(ages):
        src = a - shift
        w2[i] = w1[src - MIN_AGE] if src >= MIN_AGE else w1[: (36 - MIN_AGE)].mean()
    return ages, w2 / w2.sum()


def make_reference(df: pd.DataFrame) -> Reference:
    last = df[df["YEAR"] >= df["YEAR"].max() - 1]
    return Reference(
        east_share=float(np.average(last["EAST"], weights=last["W"])),
        wvs_share=float(np.average(last["WVS"], weights=last["W"])),
        age_w={st: age_weights(df, st) for st in ("S1", "S2")},
    )


def project(sc: Scenario, beta: np.ndarray, year: float, ref: Reference) -> float:
    """Національна частка (0..1) у році `year`: усереднення по віку, регіону та програмі."""
    u = unpack(sc.kind, beta)
    ages, w = ref.age_w[sc.structure]
    a, t = (ages - 50) / 10, (year - 2000) / 10
    base = u["b0"] + u["ba"] * a + u["ba2"] * a ** 2 + u["bt"] * t + cohort_term(u["gam"], year - ages, sc.cohort_extrap)
    p = 0.0
    for e, we in ((0, 1 - ref.east_share), (1, ref.east_share)):
        for v, wv in ((0, 1 - ref.wvs_share), (1, ref.wvs_share)):
            p = p + we * wv * sigmoid(base + e * u["be"] + v * u["bw"] * float(USE_SOURCE_EFFECT))
    return float(np.sum(w * p))


# ----------------------------------------------------------------------------
# 5. БЕКТЕСТ (перевірка прогнозної якості моделей на минулому)
# ----------------------------------------------------------------------------
def predict_respondents(sc: Scenario, beta, d: pd.DataFrame) -> np.ndarray:
    return sigmoid(design_df(sc.kind, d) @ beta)


def backtest(df: pd.DataFrame, origins=(1999, 2008)) -> pd.DataFrame:
    """Навчаємося на опитуваннях ≤ origin, прогнозуємо наступні (на реальному складі вибірки)."""
    rows = []
    for origin in origins:
        train, test = df[df["YEAR"] <= origin], df[df["YEAR"] > origin]
        for ind in INDICATORS:
            for sc in BASE_SCENARIOS:
                beta = fit_scenario_model(sc, train, ind)
                for (yr, src), g in test.groupby(["YEAR", "SOURCE"]):
                    gg = g[g[ind].notna()]
                    if len(gg) < MIN_CELL_N:
                        continue
                    obs = np.average(gg[ind], weights=gg["W"])
                    pred = np.average(predict_respondents(sc, beta, gg), weights=gg["W"])
                    rows.append({"origin": origin, "indicator": ind, "scenario": sc.key,
                                 "test_survey": f"{src} {yr}", "horizon_years": yr - origin,
                                 "observed_%": 100 * obs, "predicted_%": 100 * pred, "error_pp": 100 * (pred - obs)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 6. ПРОГНОЗ НА 2036: точкові оцінки сценаріїв + bootstrap + зважений діапазон
# ----------------------------------------------------------------------------
def scenario_weights(bt: pd.DataFrame) -> dict:
    """Вага базового сценарію ∝ 1/MAE² у бектесті; C та D діляться порівну між двома віковими структурами."""
    mae = bt.groupby("scenario")["error_pp"].agg(lambda x: np.mean(np.abs(x)))
    raw = {k: 1 / mae[k] ** 2 for k in mae.index}
    tot = sum(raw.values())
    base = {k: v / tot for k, v in raw.items()}
    out = {}
    for sc in all_scenarios():
        b = sc.key.split("-")[0]
        n_var = 1 if sc.kind == "period" else 2
        out[sc.key] = base[b] / n_var
    return out


def point_forecasts(df: pd.DataFrame, ref: Reference, year: int = TARGET_YEAR) -> pd.DataFrame:
    rows = []
    cache = {}
    for ind in INDICATORS:
        for sc in all_scenarios():
            ck = (ind, sc.kind, sc.recent_only)
            if ck not in cache:
                cache[ck] = fit_scenario_model(sc, df, ind)
            rows.append({"indicator": ind, "scenario": sc.key, "name": sc.name,
                         "point_%": 100 * project(sc, cache[ck], year, ref)})
    return pd.DataFrame(rows)


def scenario_paths(df: pd.DataFrame, ref: Reference, years) -> dict:
    """Траєкторії сценаріїв (повні дані) для графіка: {(ind, scenario): [pct по роках]}."""
    paths, cache = {}, {}
    for ind in INDICATORS:
        for sc in all_scenarios():
            ck = (ind, sc.kind, sc.recent_only)
            if ck not in cache:
                cache[ck] = fit_scenario_model(sc, df, ind)
            paths[(ind, sc.key)] = [100 * project(sc, cache[ck], y, ref) for y in years]
    return paths


def bootstrap_forecast(df: pd.DataFrame, n_boot: int, seed: int, year: int = TARGET_YEAR) -> np.ndarray:
    """
    Bootstrap: перевибірка респондентів всередині кожного опитування, повторне зважування
    (регіональна пост-стратифікація), повторне навчання всіх моделей.
    Повертає масив [n_boot, n_сценаріїв, n_показників] у %.
    """
    rng = np.random.default_rng(seed)
    scs, inds = all_scenarios(), list(INDICATORS)
    out = np.full((n_boot, len(scs), len(inds)), np.nan)
    groups = [g.index.to_numpy() for _, g in df.groupby("SURVEY")]
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])
        d = df.iloc[idx].reset_index(drop=True)
        d["W"], _ = poststratify(d)
        ref = make_reference(d)
        for j, ind in enumerate(inds):
            cache = {}
            for i, sc in enumerate(scs):
                ck = (sc.kind, sc.recent_only)
                if ck not in cache:
                    cache[ck] = fit_scenario_model(sc, d, ind)
                out[b, i, j] = 100 * project(sc, cache[ck], year, ref)
    return out


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs) -> np.ndarray:
    o = np.argsort(values)
    v, w = values[o], weights[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(np.asarray(qs) / 100, cw, v)


def summarise_forecast(point: pd.DataFrame, boot: np.ndarray, weights: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    scs, inds = all_scenarios(), list(INDICATORS)
    wv = np.array([weights[sc.key] for sc in scs])
    rows_s, rows_f = [], []
    for j, ind in enumerate(inds):
        pts = point[point["indicator"] == ind].set_index("scenario")["point_%"]
        for i, sc in enumerate(scs):
            lo, hi = np.nanpercentile(boot[:, i, j], CI_LEVEL)
            rows_s.append({"indicator": ind, "scenario": sc.key, "name": sc.name, "weight": wv[i],
                           "point_%": pts[sc.key], f"boot_p{CI_LEVEL[0]}_%": lo, f"boot_p{CI_LEVEL[1]}_%": hi})
        vals = boot[:, :, j].ravel()
        wts = np.tile(wv, boot.shape[0])
        ok = ~np.isnan(vals)
        lo, med, hi = weighted_quantiles(vals[ok], wts[ok], [CI_LEVEL[0], 50, CI_LEVEL[1]])
        rows_f.append({"indicator": ind, "label": INDICATORS[ind][0], "range_low_%": lo, "median_%": med,
                       "range_high_%": hi, "scenario_min_%": pts.min(), "scenario_max_%": pts.max()})
    return pd.DataFrame(rows_s), pd.DataFrame(rows_f)


# ----------------------------------------------------------------------------
# 7. ГРАФІКИ
# ----------------------------------------------------------------------------
IND_COLORS = {"belief": "#1b6ca8", "belong": "#2a9d8f", "practice": "#c8553d"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 160})


def plot_cohort_trajectories(df, tables, out):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), sharex=True)
    wl = wave_labels(df)
    waves = sorted(wl)
    cmap = plt.get_cmap("viridis")
    for ax, ind in zip(axes, INDICATORS):
        pct, _ = tables[ind]
        for k, c in enumerate(COHORT_LABELS):
            col = cmap(k / (len(COHORT_LABELS) - 1))
            y = pct.loc[c].to_numpy(float)
            ax.plot(waves, y, "-o", color=col, lw=2, ms=5, label=c)
        nat = []
        for w in waves:
            g = df[df["WAVE"] == w]
            p, n, *_ = wshare(g[ind].to_numpy(float), g["W"].to_numpy(float))
            nat.append(100 * p if n >= MIN_CELL_N else np.nan)
        ax.plot(waves, nat, "--", color="black", lw=3, label="Усі німці")
        ax.set_title(f"{INDICATORS[ind][0]}: {INDICATORS[ind][1]}", fontsize=12.5, weight="bold")
        ax.set_xticks(waves)
        ax.set_xticklabels([wl[w] for w in waves], fontsize=8.5)
        ax.set_ylabel("% респондентів")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 100 if ind != "practice" else 65)
    axes[0].legend(title="Рік народження", fontsize=8.5, ncol=1, loc="lower left")
    fig.suptitle("Німеччина: показники релігійності за когортами (роком народження) та хвилями EVS/WVS", fontsize=14, weight="bold")
    fig.text(0.5, 0.012, "Клітинки з n < %d не показано. Хвиля 1 (1981) — лише Західна Німеччина. Хвилі 5 і 7 об'єднують "
             "два опитування (EVS+WVS).\nХвиля 3 (1997, лише WVS) нижча за сусідні хвилі EVS в усіх когортах — імовірний "
             "ефект програми опитування, а не реальний спад." % MIN_CELL_N, ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(df, tables, out):
    wl = wave_labels(df)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    for ax, ind in zip(axes, INDICATORS):
        pct, nn = tables[ind]
        arr = pct.to_numpy(float)
        im = ax.imshow(arr, cmap="YlGnBu", aspect="auto", vmin=0, vmax=np.nanmax(arr) * 1.05)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if np.isnan(arr[i, j]):
                    ax.text(j, i, "—", ha="center", va="center", color="#999")
                else:
                    ax.text(j, i, f"{arr[i, j]:.0f}", ha="center", va="center", fontsize=10.5,
                            color="white" if arr[i, j] > 0.62 * np.nanmax(arr) else "#222")
        ax.set_xticks(range(arr.shape[1]))
        ax.set_xticklabels([wl[int(w)] for w in pct.columns], fontsize=8)
        ax.set_yticks(range(arr.shape[0]))
        ax.set_yticklabels(pct.index, fontsize=9.5)
        ax.set_title(f"{INDICATORS[ind][0]} (%)", fontsize=12.5, weight="bold")
        ax.set_ylabel("Когорта (рік народження)")
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("Когорта × хвиля: матриця показників релігійності (Німеччина)", fontsize=14, weight="bold")
    fig.text(0.5, 0.0, "«—» : клітинка порожня або n < %d. Хвиля 1 — лише Захід; хвиля 3 (1997, WVS) систематично нижча за сусідні хвилі EVS."
             % MIN_CELL_N, ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_forecast(df, nat_all, nat_west, paths, years, fc, out):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharex=True)
    sc_list = all_scenarios()
    styles = {"A": ("-", "#555"), "B": ("-.", "#888"), "C": ("-", "#b5651d"), "D": ("--", "#6a4c93")}
    for ax, ind in zip(axes, INDICATORS):
        col = IND_COLORS[ind]
        n, w = nat_all[ind], nat_west[ind]
        ax.plot(w["YEAR"], w["pct"], ":", color="#999", lw=1.6, marker="s", ms=3.5, label="лише Захід (спостер.)")
        ax.errorbar(n["YEAR"], n["pct"], yerr=[n["pct"] - n["lo"], n["hi"] - n["pct"]], fmt="o-", color=col, lw=2.2,
                    ms=6, capsize=3, label="Німеччина (спостереження, 95% ДІ)")
        for sc in sc_list:
            ls, c = styles[sc.key.split("-")[0]]
            ax.plot(years, paths[(ind, sc.key)], ls, color=c, lw=1.3, alpha=0.9)
        r = fc[fc["indicator"] == ind].iloc[0]
        ax.fill_between([2033, 2039], r["range_low_%"], r["range_high_%"], color=col, alpha=0.25)
        ax.vlines(2036, r["range_low_%"], r["range_high_%"], color=col, lw=5)
        ax.plot([2036], [r["median_%"]], "D", color="white", mec=col, mew=2, ms=7, zorder=5)
        ax.annotate(f"2036:\n{r['range_low_%']:.0f}–{r['range_high_%']:.0f}%", (2036, r["range_high_%"]),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=11.5, weight="bold", color=col)
        ax.set_title(f"{INDICATORS[ind][0]}: {INDICATORS[ind][1]}", fontsize=12.5, weight="bold")
        ax.set_xlim(1978, 2041)
        lo = min(w["pct"].min(), r["range_low_%"]) - 6
        hi = max(n["hi"].max(), r["range_high_%"]) + 9
        ax.set_ylim(max(0, lo), min(100, hi))
        ax.set_xlabel("Рік")
        ax.set_ylabel("%")
        ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#333", ls="-", marker="o", ms=5, label="Німеччина (спостереження, 95% ДІ)"),
               Line2D([], [], color="#555", ls="-", label="A: тренд періоду (усі хвилі)"),
               Line2D([], [], color="#888", ls="-.", label="B: тренд періоду (останні ~12 р.)"),
               Line2D([], [], color="#b5651d", ls="-", label="C: вік+період+когорти"),
               Line2D([], [], color="#6a4c93", ls="--", label="D: лише зміна поколінь"),
               Line2D([], [], color="#999", ls=":", marker="s", ms=4, label="лише Захід (спостер.)"),
               Line2D([], [], marker="D", color="white", mec="#333", mew=2, ms=7, label="медіана діапазону")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5, frameon=False)
    fig.suptitle("Прогноз на 2036 рік: діапазон значень (смуга на правому краї) і траєкторії сценаріїв",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_matrix(sc_summary, fc, now, out):
    inds = list(INDICATORS)
    scs = all_scenarios()
    lo_k, hi_k = f"boot_p{CI_LEVEL[0]}_%", f"boot_p{CI_LEVEL[1]}_%"
    rows = [("Зараз (2017–18, спостереження)", None)] + [(sc.name, sc.key) for sc in scs] + [("ПІДСУМКОВИЙ ДІАПАЗОН 2036", "FINAL")]
    fig, ax = plt.subplots(figsize=(13.5, 0.62 * len(rows) + 2.2))
    ax.set_xlim(0, 3)
    ax.set_ylim(len(rows), 0)
    ax.axis("off")
    for j, ind in enumerate(inds):
        vals = sc_summary[sc_summary["indicator"] == ind]["point_%"]
        vmin, vmax = min(vals.min(), now[ind]) - 3, max(vals.max(), now[ind]) + 3
        ax.text(j + 0.5, -0.55, INDICATORS[ind][0], ha="center", va="center", fontsize=13, weight="bold",
                color=IND_COLORS[ind])
        for i, (name, key) in enumerate(rows):
            if key is None:
                txt, v, bold = f"{now[ind]:.0f}%", now[ind], False
                face = "#f1f1f1"
            elif key == "FINAL":
                r = fc[fc["indicator"] == ind].iloc[0]
                txt, v, bold = f"{r['range_low_%']:.0f}–{r['range_high_%']:.0f}%", r["median_%"], True
                face = IND_COLORS[ind]
            else:
                r = sc_summary[(sc_summary["indicator"] == ind) & (sc_summary["scenario"] == key)].iloc[0]
                txt, v, bold = f"{r['point_%']:.0f}%  ({r[lo_k]:.0f}–{r[hi_k]:.0f})", r["point_%"], False
                t = (v - vmin) / (vmax - vmin)
                face = plt.get_cmap("YlGnBu")(0.15 + 0.7 * t)
            ax.add_patch(plt.Rectangle((j + 0.02, i + 0.04), 0.96, 0.92, color=face, ec="white"))
            dark = key == "FINAL" or (key is not None and (v - vmin) / (vmax - vmin) > 0.55)
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=11 if not bold else 13,
                    weight="bold" if bold else "normal", color="white" if dark else "#222")
    for i, (name, key) in enumerate(rows):
        ax.text(-0.03, i + 0.5, name, ha="right", va="center", fontsize=9.6, weight="bold" if key == "FINAL" else "normal")
    ax.set_xlim(-1.45, 3)
    fig.suptitle(f"Матриця прогнозу на {TARGET_YEAR}: точкова оцінка сценарію (90% bootstrap-інтервал) та підсумковий діапазон",
                 fontsize=12.5, weight="bold", y=0.995)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 8. ГОЛОВНА ПРОГРАМА
# ----------------------------------------------------------------------------
def main():
    global USE_SOURCE_EFFECT
    ap = argparse.ArgumentParser(description="Релігійність німців: когорти × хвилі та прогноз на 2036")
    ap.add_argument("--evs", required=True, help="ZA7503_v3-0-0_sav.zip (або розпакований .sav)")
    ap.add_argument("--wvs", required=True, help="F00011409-Trends_VS_1981_2022_sav_v4_1__1_.zip (або .sav)")
    ap.add_argument("--out", default="результати", help="тека для результатів")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="кількість bootstrap-повторів")
    ap.add_argument("--source-effect", action="store_true", help="додати поправку на «ефект програми» EVS/WVS")
    args = ap.parse_args()
    USE_SOURCE_EFFECT = bool(args.source_effect)
    os.makedirs(args.out, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="evs_wvs_")

    print("1/6 Завантаження даних (лише Німеччина)...")
    evs = load_germany(ensure_sav(args.evs, cache), "EVS")
    wvs = load_germany(ensure_sav(args.wvs, cache), "WVS")
    df, log = build_dataset(evs, wvs)
    df["W"], ps_info = poststratify(df)
    for k, v in log.items():
        print(f"   {k}: {v}")
    ps_info.to_csv(os.path.join(args.out, "00_poststratifikatsiya_regionu.csv"), index=False, encoding="utf-8-sig")
    (df.groupby(["WAVE", "SOURCE", "YEAR"]).agg(n=("W", "size"), vik_sered=("AGE", "mean"),
                                               narodzh_min=("BIRTH", "min"), narodzh_max=("BIRTH", "max"))
       .round(1).reset_index().to_csv(os.path.join(args.out, "00_opys_vybirky.csv"), index=False, encoding="utf-8-sig"))

    print("2/6 Таблиці когорта × хвиля...")
    tables = {ind: cohort_wave_table(df, ind) for ind in INDICATORS}
    long_rows = []
    for ind, (pct, nn) in tables.items():
        for c in pct.index:
            for w in pct.columns:
                long_rows.append({"показник": INDICATORS[ind][0], "когорта": c, "хвиля": int(w),
                                  "частка_%": pct.loc[c, w], "n": nn.loc[c, w]})
    pd.DataFrame(long_rows).to_csv(os.path.join(args.out, "01_kohorta_khvylya.csv"), index=False, encoding="utf-8-sig")
    nat_all = {ind: national_series(df, ind) for ind in INDICATORS}
    nat_west = {ind: national_series(df, ind, "west") for ind in INDICATORS}
    nat_east = {ind: national_series(df, ind, "east") for ind in INDICATORS}
    pd.concat([x.assign(показник=INDICATORS[i][0], регіон=r) for r, d in
               (("уся Німеччина", nat_all), ("Захід", nat_west), ("Схід", nat_east)) for i, x in d.items()]
              ).to_csv(os.path.join(args.out, "02_natsionalni_trendy.csv"), index=False, encoding="utf-8-sig")

    print("3/6 Бектест моделей...")
    bt = backtest(df)
    bt.to_csv(os.path.join(args.out, "03_bektest.csv"), index=False, encoding="utf-8-sig")
    weights = scenario_weights(bt)
    mae = bt.groupby("scenario")["error_pp"].agg(lambda x: np.mean(np.abs(x))).round(2)
    print("   середня абсолютна помилка бектесту (п.п.):", mae.to_dict())

    print(f"4/6 Прогноз на {TARGET_YEAR}: точкові оцінки сценаріїв...")
    ref = make_reference(df)
    point = point_forecasts(df, ref)
    print(f"5/6 Bootstrap ({args.n_boot} повторів)...")
    boot = bootstrap_forecast(df, args.n_boot, SEED)
    sc_summary, fc = summarise_forecast(point, boot, weights)
    sc_summary.to_csv(os.path.join(args.out, "04_prohnoz_stsenarii.csv"), index=False, encoding="utf-8-sig")
    fc.to_csv(os.path.join(args.out, "05_prohnoz_2036_diapazon.csv"), index=False, encoding="utf-8-sig")

    # перевірка стійкості: ефект програми EVS/WVS
    prev = USE_SOURCE_EFFECT
    USE_SOURCE_EFFECT = not prev
    alt = point_forecasts(df, ref)
    USE_SOURCE_EFFECT = prev
    sens = point.merge(alt, on=["indicator", "scenario", "name"], suffixes=("_основна", "_з_поправкою" if not prev else "_без_поправки"))
    sens.to_csv(os.path.join(args.out, "06_perevirka_stiykosti_efekt_prohramy.csv"), index=False, encoding="utf-8-sig")

    print("6/6 Графіки...")
    years = list(range(2018, TARGET_YEAR + 1))
    paths = scenario_paths(df, ref, years)
    now = {}
    last = df[df["YEAR"] >= df["YEAR"].max() - 1]
    for ind in INDICATORS:
        p, *_ = wshare(last[ind].to_numpy(float), last["W"].to_numpy(float))
        now[ind] = 100 * p
    plot_cohort_trajectories(df, tables, os.path.join(args.out, "fig1_kohorty_trajektorii.png"))
    plot_heatmaps(df, tables, os.path.join(args.out, "fig2_kohorta_khvylya_matrytsya.png"))
    plot_forecast(df, nat_all, nat_west, paths, years, fc, os.path.join(args.out, "fig3_prohnoz_2036.png"))
    plot_matrix(sc_summary, fc, now, os.path.join(args.out, "fig4_prohnoz_matrytsya_stsenariyiv.png"))

    print("\n================  ПІДСУМОК: прогноз на %d  ================" % TARGET_YEAR)
    for _, r in fc.iterrows():
        print(f"  {r['label']:<14} діапазон {r['range_low_%']:.1f}–{r['range_high_%']:.1f}%  "
              f"(медіана {r['median_%']:.1f}%; мін–макс сценаріїв {r['scenario_min_%']:.1f}–{r['scenario_max_%']:.1f}%; "
              f"зараз {now[r['indicator']]:.1f}%)")
    print(f"\nРезультати збережено у: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
