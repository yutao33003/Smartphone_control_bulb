# -*- coding: utf-8 -*-
"""
train.py — 用 trainingdata.csv 訓練 SVM，用 testdata.csv 評估，存成 svm_model.joblib

（沿用老師範例：StandardScaler + SVM(RBF)。改了什麼見 README）

執行：
    python train.py              （讀目前資料夾）
    python train.py --dir sim    （模擬資料測試用）
"""
import argparse
import json
import os

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import datapreprocessing as dp

MODEL_FILE = 'svm_model.joblib'
MIN_PER_CLASS = 30           # 某類別少於這麼多組 → 警告並用資料增強補到這個數量
RNG = np.random.default_rng(42)


def make_model():
    """
    建立模型（和老師範例相同的 Pipeline：標準化 + SVM），只多了兩件事：
      - class_weight='balanced'：類別數量不平均時，少的類別判錯會被罰得比較重
      - 外面包一層 CalibratedClassifierCV：讓 SVM 能輸出「信心」（0~1 的機率），
        即時預測時信心太低就不動作。（老師範例的 SVC 只輸出類別，沒有信心）
    StandardScaler（標準化）：把每個數值調成平均 0、標準差 1。
      加速度約 ±10、陀螺儀約 ±500，不標準化的話 SVM 會幾乎只看陀螺儀。
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', CalibratedClassifierCV(
            SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42),
            cv=3, ensemble=False)),
    ])


def _rotation(max_deg):
    """隨機軸、隨機角度（≤ max_deg）的 3D 旋轉矩陣。"""
    a = RNG.normal(size=3)
    a /= np.linalg.norm(a)
    th = np.deg2rad(RNG.uniform(-max_deg, max_deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def augment(vec):
    """
    資料增強：把一組 60 個數值（10 點 × 6 值）做小幅變化，產生一組「合理的新樣本」。
      - 整組旋轉 ≤ 10°：手機放得稍微歪一點，朝上還是朝上（加速度和陀螺儀用同一個旋轉）
      - 每個值加一點雜訊：模擬感測器抖動
    """
    W = vec.reshape(dp.TARGET_POINTS, len(dp.CHANNELS)).copy()
    R = _rotation(10)
    W[:, :3] = W[:, :3] @ R.T
    W[:, 3:6] = W[:, 3:6] @ R.T
    W += RNG.normal(scale=0.02, size=W.shape) * (np.abs(W).mean(axis=0) + 1e-6)
    return W.flatten()


def fit_model(X, y, verbose=True):
    """
    訓練模型，訓練前先處理「某類別樣本太少」的問題。

    參數
    ----
    X : (N, 60) 訓練資料
    y : (N,) 類別
    verbose : 是否印出處理過程

    做法：
      - 某類別 < MIN_PER_CLASS 組 → 用 augment() 補到 MIN_PER_CLASS（只補訓練資料）
      - 類別之間數量不平均 → 交給 class_weight='balanced' 處理（不用刪資料）
    """
    X, y = list(X), list(y)
    for c in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == c]
        if len(idx) < MIN_PER_CLASS:
            need = MIN_PER_CLASS - len(idx)
            X += [augment(X[idx[RNG.integers(len(idx))]]) for _ in range(need)]
            y += [c] * need
            if verbose:
                print(f'  ⚠ {dp.LABELS[c]} 只有 {len(idx)} 組（< {MIN_PER_CLASS}），用資料增強補 {need} 組；建議多錄一些')
    model = make_model()
    model.fit(np.array(X), np.array(y))
    return model


def load_rows(path):
    """讀 trainingdata.csv / testdata.csv：前 60 欄是數值，最後一欄是 label。"""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.empty((0, 60)), np.empty(0, dtype=int)
    data = np.loadtxt(path, delimiter=',', ndmin=2)
    return data[:, :60], data[:, 60].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.')
    args = ap.parse_args()
    path = lambda name: os.path.join(args.dir, name)

    Xtr, ytr = load_rows(path('trainingdata.csv'))
    Xte, yte = load_rows(path('testdata.csv'))
    if len(ytr) == 0:
        raise SystemExit('trainingdata.csv 沒有資料，請先執行 python datapreprocessing.py')
    with open(path('preprocess_method.json'), encoding='utf-8') as f:
        method_cfg = json.load(f)

    print(f'前處理方法：{method_cfg["method"]} — {method_cfg["desc"]}')
    print('\n[1] 各類別組數')
    for c, name in dp.LABELS.items():
        print(f'  {c} {name:<6} 訓練 {int((ytr == c).sum()):>5}   測試 {int((yte == c).sum()):>5}')

    print('\n[2] 訓練（只用訓練資料）')
    model = fit_model(Xtr, ytr)

    if len(yte):
        pred = model.predict(Xte)
        labels = sorted(set(yte) | set(pred))
        print(f'\n[3] 測試資料評估（模型沒看過的時間段）  準確率 = {accuracy_score(yte, pred):.3f}')
        print(classification_report(yte, pred, labels=labels,
                                    target_names=[dp.LABELS[c] for c in labels], zero_division=0, digits=3))
        print('混淆矩陣（列 = 真實，欄 = 預測）', [dp.LABELS[c] for c in labels])
        print(confusion_matrix(yte, pred, labels=labels))
    else:
        print('\n[3] 沒有測試資料（錄製太短），略過評估')

    print('\n[4] 用「訓練 + 測試」全部資料重新訓練最終模型')
    Xall = np.vstack([Xtr, Xte]) if len(yte) else Xtr
    yall = np.concatenate([ytr, yte]) if len(yte) else ytr
    final = fit_model(Xall, yall, verbose=False)
    joblib.dump({'model': final, 'preprocess': method_cfg, 'labels': dp.LABELS,
                 'window_sec': dp.WINDOW_SEC, 'target_points': dp.TARGET_POINTS,
                 'acc_up_positive': True},     # 訓練資料已統一成「螢幕朝上 = az 為正」
                path(MODEL_FILE))
    print(f'✓ 模型已存到 {path(MODEL_FILE)}；執行 python DAI.py Inference 上線')


if __name__ == '__main__':
    main()
