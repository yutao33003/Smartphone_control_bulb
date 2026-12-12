# -*- coding: utf-8 -*-
r"""
replay.py — 不連 IoTtalk，把 CSV 依時間順序「假裝即時」餵給 SA.py 的預測程式，看燈何時切換。

執行：
    python replay.py sim\scenario.csv --model sim\svm_model.joblib    （模擬資料測試）
    python replay.py rawdata_2.csv                                     （看「其他」動作會不會誤觸發）

CSV 格式：[時間(毫秒), 6 個值] 或 [時間(毫秒), 6 個值, 正確答案(0/1/2)]
"""
import argparse
import os

import SA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--model', default=SA.MODEL_FILE)
    ap.add_argument('--k', type=int, default=SA.K_CONFIRM, help='連續幾次相同才切換')
    ap.add_argument('--conf', type=float, default=SA.CONF_THRESHOLD, help='信心門檻')
    args = ap.parse_args()

    import datapreprocessing as dp
    person = dp.person_of(args.csv)     # rawdata 檔：依錄的人判斷手機方向；其他檔（如 scenario.csv）視為朝上 = 正
    sign = 1 if person is None else dp.acc_sign_of_person(os.path.dirname(args.csv) or '.', person)
    det = SA.RealtimeFlip(args.model, k_confirm=args.k, conf_threshold=args.conf, acc_sign=sign)
    print(f'前處理方法 {det.cfg["method"]}，K={args.k}，信心門檻={args.conf}\n')

    rows = [line.strip().split(',') for line in open(args.csv, encoding='utf-8') if line.strip()]
    t0 = float(rows[0][0]) / 1000
    has_truth = len(rows[0]) >= 8
    expect, ok, total, last_truth, truth_t, n_switch = SA.LIGHT_OFF, 0, 0, None, 0.0, 0

    for r in rows:
        t = float(r[0]) / 1000
        res = det.add([float(v) for v in r[1:7]], t=t)
        rel = t - t0
        if has_truth:
            truth = int(r[7])
            if truth != last_truth:
                print(f'{rel:7.2f}s  ── 實際狀態：{SA.LABEL_ZH[truth]}')
                last_truth, truth_t = truth, rel
            if truth in (0, 1):
                expect = SA.LIGHT_ON if truth == 1 else SA.LIGHT_OFF
            ok += det.light == expect
            total += 1
        if res and res['changed']:
            n_switch += 1
            delay = f'（距狀態改變 {rel - truth_t:.2f}s）' if has_truth else ''
            print(f'{rel:7.2f}s  💡 燈 → {"ON " if res["light"] else "OFF"}  判斷={SA.LABELS[res["label"]]} '
                  f'信心={res["conf"]:.2f} {delay}')

    print(f'\n燈一共切換 {n_switch} 次')
    if has_truth:
        print(f'燈的狀態正確比例 = {ok / total:.1%}（「其他」期間維持前一狀態算正確；翻面後的反應時間會被算錯）')


if __name__ == '__main__':
    main()
