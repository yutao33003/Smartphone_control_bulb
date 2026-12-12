# -*- coding: utf-8 -*-
"""
datapreprocessing.py — 把 rawdata_*.csv 整理成 trainingdata.csv，並比較不同前處理方法

（對應老師 Step 2：將感測資料結合成一組手勢資料、排除雜訊、內插/刪除、進行前處理方法的比較）

執行：
    python datapreprocessing.py                 比較所有方法，自動選最好的一種輸出
    python datapreprocessing.py --method G      指定用方法 G 輸出
    python datapreprocessing.py --dir sim       處理 sim 資料夾（模擬資料測試用）

輸入（老師範例格式，沒有標題列）：
    rawdata_0.csv  rawdata_1.csv  rawdata_2.csv            （一個人錄）
    rawdata1_0.csv rawdata2_0.csv rawdata3_1.csv ...       （多人錄：rawdata<人>_<類別>.csv，全部一起訓練）
    每列 = [時間(毫秒), ax, ay, az, gx, gy, gz]
    底線後的數字 = 類別：0 = 螢幕朝下，1 = 螢幕朝上，2 = 其他（翻到一半、直立、明顯傾斜）
    （0、1 包含靜止，以及拿著走動、輕微晃動但螢幕仍朝下/朝上）

輸出：
    trainingdata.csv          訓練用（每列 60 個數值 + 1 個 label，和老師範例格式相同）
    testdata.csv              測試用（每段錄音最後 30% 的時間，模型沒看過）
    preprocess_method.json    記錄選用哪個方法（即時預測時要用同一個方法）
    preprocessing_comparison.csv  方法比較表
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

# ===============================================================
# 參數（訓練與即時預測共用）
# ===============================================================
LABELS = {0: 'down', 1: 'up', 2: 'other'}
CHANNELS = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']

WINDOW_SEC = 1.2        # 一組手勢資料涵蓋的時間（和老師範例相同）
TARGET_POINTS = 10      # 每組固定成 10 個時間點 → 10 × 6 = 60 個數值
SLIDE_STEP_SEC = 0.3    # 滑動視窗每次往前移多少秒（方法 G 使用）

SESSION_GAP_SEC = 3.0   # 兩筆資料相隔超過這麼久 → 視為「另一次錄製」，切成不同段
TRIM_SEC = 1.0          # 每段錄製頭尾各剪掉幾秒（剛按下執行、按 Ctrl+C 時手可能在動）
MIN_POINTS = 4          # 一組資料裡真實收到的點至少要幾個，否則刪除
MAX_GAP_SEC = 0.8       # 一組資料裡兩點最多可以隔多久沒資料，超過代表斷線 → 刪除
HAMPEL_HALF = 3         # Hampel 濾波：前後各參考幾個點
HAMPEL_K = 3.0          # Hampel 濾波：偏離中位數超過 K 倍 MAD 視為突波
HAMPEL_FLOOR = {'ax': 1.0, 'ay': 1.0, 'az': 1.0,        # 「正常波動」的最小值（加速度 m/s²）
                'gx': 30.0, 'gy': 30.0, 'gz': 30.0}     # （陀螺儀 度/秒）→ 靜止時的小抖動不會被當突波
TEST_RATIO = 0.3        # 每段錄製最後 30% 的時間拿來測試

# ===============================================================
# 要比較的前處理方法（每個方法都是在前一個的基礎上多加一步）
# ===============================================================
METHODS = {
    'A': dict(desc='老師範例原始做法（不清洗；點多就取前10點，點少用索引內插）',
              clean=False, outlier='none', smooth=False, resample='index', drop_bad=False, slide=False),
    'B': dict(desc='A ＋ 依「時間」內插重採樣成10點',
              clean=False, outlier='none', smooth=False, resample='time', drop_bad=False, slide=False),
    'C': dict(desc='B ＋ 刪除重複/頭尾 ＋ 刪除點太少或斷線的組',
              clean=True, outlier='none', smooth=False, resample='time', drop_bad=True, slide=False),
    'D': dict(desc='C ＋ 突波用 Hampel 找出後「內插」取代',
              clean=True, outlier='interp', smooth=False, resample='time', drop_bad=True, slide=False),
    'E': dict(desc='C ＋ 突波用 Hampel 找出後「刪除」',
              clean=True, outlier='delete', smooth=False, resample='time', drop_bad=True, slide=False),
    'F': dict(desc='D ＋ 中位數平滑（每3點取中位數）',
              clean=True, outlier='interp', smooth=True, resample='time', drop_bad=True, slide=False),
    'G': dict(desc='D ＋ 滑動視窗（每0.3秒切一組，樣本變多）',
              clean=True, outlier='interp', smooth=False, resample='time', drop_bad=True, slide=True),
}


# ===============================================================
# 1. 讀檔
# ===============================================================
def load_raw(path):
    """
    讀取一個 rawdata CSV（老師格式，無標題）。

    參數
    ----
    path : 檔案路徑

    回傳
    ----
    (df, n_bad)
        df : DataFrame，欄位 t（秒）, ax, ay, az, gx, gy, gz，已依時間排序
        n_bad : 欄位數不足或無法轉成數字、被刪除的列數
    """
    rows, n_bad = [], 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                n_bad += line.strip() != ''
                continue
            try:
                rows.append([float(v) for v in parts[:7]])
            except ValueError:
                n_bad += 1
    df = pd.DataFrame(rows, columns=['t'] + CHANNELS)
    df['t'] = df['t'] / 1000.0          # 毫秒 → 秒
    df = df.sort_values('t', kind='stable').reset_index(drop=True)
    return df, n_bad


def split_sessions(df):
    """
    把一個檔案切成好幾「段」。

    為什麼要切？老師的錄法是每執行一次 DataCollector 就「接在檔案後面」寫，
    所以同一個 rawdata_1.csv 裡可能有好幾次錄製，中間隔了幾分鐘。
    不切開的話，一組 1.2 秒的資料可能會橫跨兩次錄製，變成無意義的資料。

    回傳：list of DataFrame（每段一個）
    """
    if df.empty:
        return []
    cut = np.where(np.diff(df['t'].to_numpy()) > SESSION_GAP_SEC)[0] + 1
    bounds = [0, *cut.tolist(), len(df)]
    return [df.iloc[a:b].reset_index(drop=True) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


# ===============================================================
# 2. 排除雜訊
# ===============================================================
def hampel_mask(x, half=HAMPEL_HALF, k=HAMPEL_K, floor=1e-6):
    """
    Hampel 濾波：找出突波。

    參數
    ----
    x : 1D 陣列（單一軸）
    half : 前後各看幾點
    k : 門檻倍數（越小越嚴格）
    floor : 正常波動範圍的最小值。手機靜止時數值幾乎不動，MAD 會接近 0，
            沒有下限的話，連 0.1 的小抖動都會被當成突波。

    回傳
    ----
    布林陣列，True = 突波

    原理：用「附近點的中位數」當正常值，用 MAD（中位數絕對偏差，可想成用中位數算的標準差）
    當正常的波動範圍。偏離超過 k 倍就是突波。中位數不會被單一極端值拉偏，平均數會。
    """
    s = pd.Series(np.asarray(x, dtype=float))
    win = 2 * half + 1
    med = s.rolling(win, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(win, center=True, min_periods=1).median() * 1.4826
    return ((s - med).abs() > k * mad.clip(lower=floor)).to_numpy()


def clean_segment(seg, cfg, trim=True):
    """
    對一段連續資料做清洗（依方法設定決定做哪些步驟）。

    參數
    ----
    seg : 一段 DataFrame
    cfg : METHODS 裡的一個設定
    trim : 是否剪掉頭尾 TRIM_SEC（即時預測時不剪）

    回傳
    ----
    (seg, stats)  stats 記錄每一步刪了/修了幾點
    """
    stats = dict(dup=0, trim=0, spike=0)
    seg = seg.copy()
    if cfg['clean']:
        n = len(seg)
        seg = seg.drop_duplicates(subset='t', keep='last')
        stats['dup'] = n - len(seg)
        if trim and len(seg):
            t0, t1 = seg['t'].iloc[0] + TRIM_SEC, seg['t'].iloc[-1] - TRIM_SEC
            n = len(seg)
            seg = seg[(seg['t'] >= t0) & (seg['t'] <= t1)]
            stats['trim'] = n - len(seg)
    if cfg['outlier'] != 'none' and len(seg) >= 3:
        mask = np.zeros(len(seg), dtype=bool)
        for c in CHANNELS:
            m = hampel_mask(seg[c].to_numpy(), floor=HAMPEL_FLOOR[c])
            if cfg['outlier'] == 'interp':
                seg.loc[seg.index[m], c] = np.nan
            mask |= m
        stats['spike'] = int(mask.sum())
        if cfg['outlier'] == 'delete':
            seg = seg[~mask]
        else:                       # 用前後點依時間做線性內插補回
            seg = seg.set_index('t')
            seg[CHANNELS] = seg[CHANNELS].interpolate(method='index').bfill().ffill()
            seg = seg.reset_index()
    if cfg['smooth'] and len(seg) >= 3:
        seg[CHANNELS] = seg[CHANNELS].rolling(3, center=True, min_periods=1).median()
    return seg.reset_index(drop=True), stats


# ===============================================================
# 3. 組成「一組手勢資料」（10 點 × 6 值 = 60 個數值）
# ===============================================================
def window_ok(t, t0, t1):
    """一組資料可不可信：點數夠、中間沒有斷太久。回傳 True / False。"""
    if len(t) < MIN_POINTS:
        return False
    return float(np.max(np.diff(np.concatenate([[t0], t, [t1]])))) <= MAX_GAP_SEC


def resample_index(X, n=TARGET_POINTS):
    """
    老師範例的做法：點數 ≥ 10 → 直接取前 10 點（後面丟掉）；點數 < 10 → 依「第幾點」平均內插。
    缺點：沒考慮時間，點多時會丟掉後段；間隔不均時，內插出來的時間位置是錯的。
    """
    if len(X) >= n:
        return X[:n]
    if len(X) == 1:
        return np.tile(X, (n, 1))
    src, dst = np.linspace(0, 1, len(X)), np.linspace(0, 1, n)
    return np.column_stack([np.interp(dst, src, X[:, d]) for d in range(X.shape[1])])


def resample_time(t, X, t0, t1, n=TARGET_POINTS):
    """
    改良做法：在 t0~t1 之間「依時間」均勻取 n 個點，每點的值由前後真實點連線內插。
    點太多 → 等於降採樣（整段平均取樣，不會只取前面）；點太少 → 內插補點。
    """
    grid = np.linspace(t0, t1, n)
    return np.column_stack([np.interp(grid, t, X[:, d]) for d in range(X.shape[1])])


def make_windows(seg, cfg):
    """
    把一段清洗後的資料切成很多組，每組轉成 60 個數值。

    切法：
      - 不滑動（slide=False）：和老師範例一樣，從第一點開始收 1.2 秒，下一組從下一個點開始，不重疊
      - 滑動（slide=True）：每 0.3 秒切一組 1.2 秒的資料，組與組之間重疊 → 樣本數約 4 倍

    回傳
    ----
    (vectors, n_dropped)  vectors: list of 60 維陣列
    """
    t = seg['t'].to_numpy()
    X = seg[CHANNELS].to_numpy(dtype=float)
    out, dropped = [], 0
    if len(t) == 0:
        return out, dropped

    def emit(t0, t1, m):
        nonlocal dropped
        if cfg['drop_bad'] and not window_ok(t[m], t0, t1):
            dropped += 1
            return
        if m.sum() == 0:
            dropped += 1
            return
        if cfg['resample'] == 'index':
            W = resample_index(X[m])
        else:
            W = resample_time(t[m], X[m], t0, t1)
        out.append(W.flatten())

    if cfg['slide']:
        t0 = t[0]
        while t0 + WINDOW_SEC <= t[-1] + 1e-9:
            m = (t >= t0) & (t <= t0 + WINDOW_SEC)
            emit(t0, t0 + WINDOW_SEC, m)
            t0 += SLIDE_STEP_SEC
    else:
        i = 0
        while i < len(t):
            t0 = t[i]
            m = (t >= t0) & (t <= t0 + WINDOW_SEC)
            j = i + int(m.sum())
            if t0 + WINDOW_SEC <= t[-1] + 1e-9 or not cfg['drop_bad']:
                emit(t0, t0 + WINDOW_SEC, m)
            i = j
    return out, dropped


def realtime_vector(t, X, t_now, cfg):
    """
    即時預測用：取緩衝區最後 1.2 秒，做和訓練時「同一套」處理，回傳 60 維向量；不可信回傳 None。

    參數
    ----
    t : 緩衝區時間（秒）陣列
    X : 緩衝區數值 (n, 6)
    t_now : 現在時間（秒）
    cfg : 訓練時選用的方法設定
    """
    seg = pd.DataFrame(np.column_stack([t, X]), columns=['t'] + CHANNELS)
    seg, _ = clean_segment(seg, cfg, trim=False)
    tt = seg['t'].to_numpy()
    XX = seg[CHANNELS].to_numpy(dtype=float)
    t0, t1 = t_now - WINDOW_SEC, t_now
    m = (tt >= t0) & (tt <= t1)
    if m.sum() == 0 or (cfg['drop_bad'] and not window_ok(tt[m], t0, t1)):
        return None
    if cfg['resample'] == 'index':
        return resample_index(XX[m]).flatten()
    return resample_time(tt[m], XX[m], t0, t1).flatten()


# ===============================================================
# 4. 整個資料夾 → 訓練/測試資料
# ===============================================================
def find_raw_files(folder):
    """
    找 rawdata_<類別>.csv 和 rawdata<人>_<類別>.csv（例如 rawdata2_1.csv = 第 2 人、螢幕朝上），
    回傳 [(路徑, label), ...]。同一類別有好幾個檔（不同人/不同手機）時全部都會讀進來。
    """
    files = []
    for p in sorted(glob.glob(os.path.join(folder, 'rawdata*_*.csv'))):
        m = re.match(r'rawdata([A-Za-z0-9]*)_(\d+)\.csv$', os.path.basename(p))
        if m and int(m.group(2)) in LABELS:
            files.append((p, int(m.group(2))))
    return files


def person_of(path):
    """rawdata2_1.csv → '2'；rawdata_1.csv → ''（不是 rawdata 檔回傳 None）。"""
    m = re.match(r'rawdata([A-Za-z0-9]*)_(\d+)\.csv$', os.path.basename(path))
    return m.group(1) if m else None


def acc_sign_of_person(folder, person):
    """
    判斷某位組員手機的加速度正負號：+1 = 螢幕朝上時 az 為正（一般 Android），-1 = 為負（例如部分 iPhone）。

    為什麼要做？不同手機回報的加速度正負號可能相反。三個人的資料直接合併的話，
    模型會同時看到「朝上 az = +9.8」和「朝上 az = -9.8」，就分不出朝上朝下。
    所以訓練前把每個人的加速度統一成「朝上 = 正」。

    做法：看這個人「朝上」(類別 1) 檔的 az 中位數；沒有朝上檔就看「朝下」(類別 0) 檔，反過來判斷。
    """
    for label, expect in ((1, 1), (0, -1)):
        p = os.path.join(folder, f'rawdata{person}_{label}.csv')
        if os.path.exists(p):
            df, _ = load_raw(p)
            if len(df):
                return 1 if np.median(df['az']) * expect > 0 else -1
    return 1


def load_raw_normalized(path, folder=None):
    """讀 rawdata 檔，並把加速度統一成「螢幕朝上 = az 為正」。回傳 (df, n_bad, sign)。"""
    df, n_bad = load_raw(path)
    person = person_of(path)
    sign = 1 if person is None else acc_sign_of_person(folder or os.path.dirname(path) or '.', person)
    if sign < 0:
        df[['ax', 'ay', 'az']] *= -1
    return df, n_bad, sign


def build_dataset(folder, cfg, verbose=False):
    """
    用某個方法處理所有 rawdata 檔。

    訓練/測試切分：每「段」錄製依時間切，前 70% → 訓練，後 30% → 測試。
    （先切再組資料，測試資料的時間範圍在所有方法都一樣，比較才公平；
      也避免同一段時間同時出現在訓練和測試裡。）

    回傳
    ----
    dict: Xtr, ytr, Xte, yte, report(每檔統計列表), test_seconds(測試時間總長)
    """
    Xtr, ytr, Xte, yte, report = [], [], [], [], []
    test_seconds = 0.0
    for path, label in find_raw_files(folder):
        df, n_bad, _ = load_raw_normalized(path, folder)
        st = dict(file=os.path.basename(path), label=label, raw=len(df) + n_bad, bad=n_bad,
                  sessions=0, dup=0, trim=0, spike=0, train=0, test=0, dropped=0)
        for seg in split_sessions(df):
            st['sessions'] += 1
            t_first, t_last = seg['t'].iloc[0], seg['t'].iloc[-1]
            dur = t_last - t_first
            cut = t_first + dur * (1 - TEST_RATIO)
            if cfg['clean']:                  # 只剪「整段錄製」真正的頭尾，不剪訓練/測試的切點
                n = len(seg)
                seg = seg[(seg['t'] >= t_first + TRIM_SEC) & (seg['t'] <= t_last - TRIM_SEC)]
                st['trim'] += n - len(seg)
            parts = [('train', seg[seg['t'] <= cut])]
            if dur >= 6:                      # 太短的段全部拿來訓練
                parts = [('train', seg[seg['t'] <= cut]), ('test', seg[seg['t'] > cut])]
                test_seconds += dur * TEST_RATIO
            for name, part in parts:
                part, s = clean_segment(part.reset_index(drop=True), cfg, trim=False)
                for k in ('dup', 'trim', 'spike'):
                    st[k] += s[k]
                vecs, dropped = make_windows(part, cfg)
                st['dropped'] += dropped
                st[name] += len(vecs)
                (Xtr if name == 'train' else Xte).extend(vecs)
                (ytr if name == 'train' else yte).extend([label] * len(vecs))
        report.append(st)
    as_arr = lambda a: np.array(a).reshape(-1, TARGET_POINTS * len(CHANNELS))
    return dict(Xtr=as_arr(Xtr), ytr=np.array(ytr, dtype=int), Xte=as_arr(Xte),
                yte=np.array(yte, dtype=int), report=report, test_seconds=test_seconds)


def write_rows(path, X, y):
    """寫成老師範例格式：60 個數值（小數 4 位）+ label，沒有標題列。"""
    with open(path, 'w', encoding='utf-8') as f:
        for v, lab in zip(X, y):
            f.write(','.join(f'{x:.4f}' for x in v) + f',{int(lab)}\n')


def compare_methods(folder):
    """
    每個方法都用「同一個模型設定」訓練、在同一段測試時間上評估，比較哪種前處理比較好。

    評估指標：
      - 準確率 accuracy：測試組有幾成判對
      - macro-F1：每個類別的 F1 平均（類別數量不平均時比準確率可靠）
      - 測試覆蓋：測試組數 × 每組代表的時間 ÷ 測試總時間，太低代表很多資料被刪掉、模型沒機會判斷
    """
    from sklearn.metrics import accuracy_score, f1_score
    from train import fit_model

    rows = []
    for key, cfg in METHODS.items():
        d = build_dataset(folder, cfg)
        n_cls = len(set(d['ytr']))
        if n_cls < 2 or len(d['yte']) == 0:
            rows.append(dict(method=key, desc=cfg['desc'], train=len(d['ytr']), test=len(d['yte']),
                             accuracy=np.nan, macro_f1=np.nan, coverage=np.nan))
            continue
        model = fit_model(d['Xtr'], d['ytr'], verbose=False)
        pred = model.predict(d['Xte'])
        step = SLIDE_STEP_SEC if cfg['slide'] else WINDOW_SEC
        cover = min(1.0, len(d['yte']) * step / max(d['test_seconds'], 1e-9))
        rows.append(dict(method=key, desc=cfg['desc'], train=len(d['ytr']), test=len(d['yte']),
                         accuracy=accuracy_score(d['yte'], pred),
                         macro_f1=f1_score(d['yte'], pred, average='macro', zero_division=0),
                         coverage=cover))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.', help='rawdata 所在資料夾，輸出也寫在這裡')
    ap.add_argument('--method', default='auto', help="A~G，或 auto（依比較結果自動選）")
    ap.add_argument('--no-compare', action='store_true', help='不做方法比較（較快）')
    args = ap.parse_args()

    files = find_raw_files(args.dir)
    if not files:
        raise SystemExit(f'{args.dir} 裡找不到 rawdata_<類別>.csv 或 rawdata<人>_<類別>.csv')
    print('找到的檔案：', ', '.join(f'{os.path.basename(p)}({LABELS[l]})' for p, l in files))
    missing = [LABELS[k] for k in LABELS if k not in {l for _, l in files}]
    if missing:
        print(f'⚠ 缺少類別：{missing}（模型將學不會這些類別）')
    persons = sorted({person_of(p) for p, _ in files})
    flipped = [f'rawdata{q}_*' for q in persons if acc_sign_of_person(args.dir, q) < 0]
    if flipped:
        print(f'手機方向統一：{", ".join(flipped)} 朝上時 az 為負，加速度已乘 -1（統一成朝上 = 正）')

    # ---- 方法比較 ----
    method = args.method.upper()
    if not args.no_compare:
        print('\n========== 前處理方法比較 ==========')
        table = compare_methods(args.dir)
        pd.set_option('display.width', 200)
        pd.set_option('display.max_colwidth', 60)
        show = table.copy()
        for c in ('accuracy', 'macro_f1', 'coverage'):
            show[c] = show[c].map(lambda v: '-' if pd.isna(v) else f'{v:.3f}')
        print(show.to_string(index=False))
        table.to_csv(os.path.join(args.dir, 'preprocessing_comparison.csv'), index=False,
                     encoding='utf-8-sig')
        if method == 'AUTO':
            ok = table.dropna(subset=['macro_f1'])
            if ok.empty:
                method = 'G'
            else:   # 先比 macro-F1；平手時選訓練組數較多的（資料越多，模型越穩）
                ok = ok.assign(_f1=ok['macro_f1'].round(3))
                method = ok.sort_values(['_f1', 'train'], ascending=False).iloc[0]['method']
            print(f'\n→ 自動選用方法 {method}')
    elif method == 'AUTO':
        method = 'G'
    if method not in METHODS:
        raise SystemExit(f'沒有方法 {method}，請用 A~G')

    # ---- 用選定的方法輸出 ----
    cfg = METHODS[method]
    d = build_dataset(args.dir, cfg)
    print(f'\n========== 用方法 {method} 輸出：{cfg["desc"]} ==========')
    print(f'{"檔案":<16}{"類別":<7}{"原始列":>6}{"壞列":>5}{"段數":>5}{"重複":>5}{"頭尾":>5}{"突波":>5}'
          f'{"刪組":>5}{"訓練組":>7}{"測試組":>7}')
    for s in d['report']:
        print(f'{s["file"]:<16}{LABELS[s["label"]]:<7}{s["raw"]:>6}{s["bad"]:>5}{s["sessions"]:>5}'
              f'{s["dup"]:>5}{s["trim"]:>5}{s["spike"]:>5}{s["dropped"]:>5}{s["train"]:>7}{s["test"]:>7}')

    write_rows(os.path.join(args.dir, 'trainingdata.csv'), d['Xtr'], d['ytr'])
    write_rows(os.path.join(args.dir, 'testdata.csv'), d['Xte'], d['yte'])
    with open(os.path.join(args.dir, 'preprocess_method.json'), 'w', encoding='utf-8') as f:
        json.dump({'method': method, **cfg}, f, ensure_ascii=False, indent=2)
    print(f'\n✓ trainingdata.csv {len(d["ytr"])} 組、testdata.csv {len(d["yte"])} 組'
          f'（每組 60 個數值 + label）；方法記錄在 preprocess_method.json')


if __name__ == '__main__':
    main()
