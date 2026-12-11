# -*- coding: utf-8 -*-
r"""
simulate_data.py — 產生「假的」rawdata（老師格式），先把整套流程跑通。

全部寫在 sim\ 資料夾，不會蓋掉你自己錄的 rawdata_*.csv。

模擬真實手機（參考老師範例裡的真實資料）會遇到的問題：
    - 每秒約 4~5 筆，間隔不固定；偶爾斷線 1~2.5 秒
    - 突波（偶發的極端值）
    - 每次錄製的開頭/結尾，手還在擺放手機（標籤其實是錯的）
    - 同一個檔案裡有好幾次錄製（每次執行 DataCollector 都接在後面）
    - 類別數量不平均

執行：python simulate_data.py
產生：sim\rawdata_0.csv、rawdata_1.csv、rawdata_2.csv、sim\scenario.csv（含正確答案，給 replay.py）
"""
import os
import numpy as np

G = 9.81
rng = np.random.default_rng(7)


def _rot(v, max_deg):
    a = rng.normal(size=3); a /= np.linalg.norm(a)
    th = np.deg2rad(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ v


def sample(state, t, tilt):
    """回傳某狀態在時間 t 的 6 個值（加速度 m/s²、陀螺儀 度/秒）。"""
    n_a, n_g = rng.normal(scale=0.15, size=3), rng.normal(scale=1.5, size=3)
    if state == 'up':
        return np.r_[tilt @ np.array([0, 0, G]) + n_a, n_g]
    if state == 'down':
        return np.r_[tilt @ np.array([0, 0, -G]) + n_a, n_g]
    if state == 'hold':        # 直立拿在手上
        return np.r_[_rot(np.array([0, G, 0]), 20) + rng.normal(scale=0.6, size=3), rng.normal(scale=15, size=3)]
    if state == 'tilt':        # 斜 40~70 度停住
        ang = np.deg2rad(55 + 15 * np.sin(t))
        return np.r_[np.array([0, G * np.sin(ang), G * np.cos(ang)]) + n_a, n_g * 3]
    if state == 'shake':
        return np.r_[np.array([0, 0, G]) + rng.normal(scale=7, size=3), rng.normal(scale=200, size=3)]
    if state in ('flip', 'flip_up', 'flip_down'):   # 翻轉中：重力方向繞 x 軸轉
        speed = 2.5
        ang = {'flip': (t * speed) % (2 * np.pi), 'flip_up': np.pi - (t % 1.2) / 1.2 * np.pi,
               'flip_down': (t % 1.2) / 1.2 * np.pi}[state]
        return np.r_[np.array([0, G * np.sin(ang), G * np.cos(ang)]) + rng.normal(scale=1.2, size=3),
                     np.array([np.rad2deg(speed) * rng.choice([-1, 1]), 0, 0]) + rng.normal(scale=20, size=3)]
    raise ValueError(state)


def record(plan, t0):
    """plan = [(狀態, 秒數, 正確答案), ...] → rows [時間ms, 6 值, 正確答案]。"""
    rows, t = [], t0
    for state, dur, truth in plan:
        tilt = _rot_matrix(10) if state in ('up', 'down') else np.eye(3)   # 每次擺放角度略有不同
        end = t + dur
        while t < end:
            if rng.random() < 0.015:
                t += rng.uniform(1.0, 2.5)        # 斷線
                continue
            v = sample(state, t, tilt)
            if rng.random() < 0.02:
                v[rng.integers(6)] *= rng.choice([6, -6])   # 突波
            rows.append([int(t * 1000)] + [round(x, 2) for x in v] + [truth])
            t += max(0.01, rng.lognormal(np.log(0.2), 0.35))   # 不規則取樣，中位數約 0.2 秒
    return rows, t


def _rot_matrix(max_deg):
    a = rng.normal(size=3); a /= np.linalg.norm(a)
    th = np.deg2rad(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def write(path, rows, with_truth=False):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(','.join(str(x) for x in (r if with_truth else r[:-1])) + '\n')


def main():
    os.makedirs('sim', exist_ok=True)
    t = 1.79e9
    # 每次錄製：開頭 0.8 秒在擺手機（shake），結尾 0.6 秒拿起手機（hold）→ 標籤其實不對，前處理要剪掉
    plans = {
        1: [[('shake', 0.8, 1), ('up', d, 1), ('hold', 0.6, 1)] for d in (40, 35, 30)],      # 朝上錄比較多
        0: [[('shake', 0.8, 0), ('down', d, 0), ('hold', 0.6, 0)] for d in (25, 20)],        # 朝下比較少
        2: [[(s, 25, 2)] for s in ('flip', 'hold', 'tilt', 'shake')] + [[('flip', 15, 2), ('hold', 10, 2)]],
    }
    for label, sessions in plans.items():
        rows = []
        for plan in sessions:
            r, t = record(plan, t)
            rows += r
            t += rng.uniform(60, 200)     # 兩次錄製之間隔了一兩分鐘
        write(f'sim/rawdata_{label}.csv', rows)
        print(f'sim/rawdata_{label}.csv  {len(rows)} 列，{len(sessions)} 次錄製')

    scenario = [('down', 5, 0), ('flip_up', 1.2, 2), ('up', 5, 1), ('tilt', 3, 2), ('up', 3, 1),
                ('flip_down', 1.2, 2), ('down', 4, 0), ('hold', 3, 2), ('shake', 2, 2), ('down', 3, 0),
                ('flip_up', 1.2, 2), ('up', 7, 1)]
    rows, _ = record(scenario, t + 500)
    write('sim/scenario.csv', rows, with_truth=True)
    print(f'sim/scenario.csv  {len(rows)} 列（最後一欄是正確答案，給 replay.py）')


if __name__ == '__main__':
    main()
