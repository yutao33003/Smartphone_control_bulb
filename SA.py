# -*- coding: utf-8 -*-
"""
SA.py — 手機翻面開關燈（依老師 Antigravity 範例結構修改）

一個 SA.py、三種執行方式（由老師改過的 DAI.py 依指令選擇對應的函式）：

    python DAI.py                    測試模式：印出手機資料，用簡單門檻開關燈（檢查 IoTtalk 線路）
    python DAI.py DataCollector 1    蒐集模式：資料寫進 rawdata_1.csv（數字 = 類別）
    python DAI.py Inference          預測模式：載入 svm_model.joblib，即時判斷並控制燈

類別編號：0 = 螢幕朝下(燈滅)　1 = 螢幕朝上(燈亮)　2 = 其他(翻到一半、直立、明顯傾斜 → 燈維持原狀)
          0、1 包含靜止和「拿著走動、輕微晃動但螢幕仍朝上/朝下」
"""
import csv
import os
import sys
import threading
import time
import uuid

import numpy as np

# ================================================================
# 一、IoTtalk 連線設定
# ================================================================
USE_MQTT = False     # MQTT 帳號密碼被拒（Not authorized）時設 False，改走 HTTP；拿到正確密碼後可改 True

ServerURL = 'https://class.iottalk.tw'
MQTT_broker = 'iot.iottalk.tw' if USE_MQTT else None
MQTT_port = 8883
MQTT_encryption = True
MQTT_User = 'iottalk'
MQTT_PW = 'iottalk2023'

device_model = 'Dummy_Device'
IDF_list = ['Dummy_Sensor']      # 程式 → IoTtalk：送亮度給 Bulb（Join 4）
ODF_list = ['Dummy_Control']     # IoTtalk → 程式：收手機 6 個值（Join 1）
exec_interval = 0.1 if not USE_MQTT else 0.2   # HTTP 模式要靠這個頻率去拿資料，所以要短


# ----------------------------------------------------------------
# 固定的裝置 ID / 名稱：所有模式、所有類別都用「同一個」裝置
# ----------------------------------------------------------------
# 為什麼？老師的 DAI.py 預設會依「模式 + 類別」產生不同的裝置
# （例如 MAC_DataCollector_0、MAC_DataCollector_1、MAC_Inference），
# 每換一次指令，IoTtalk 上就是另一個裝置，要重新綁定一次。
# 這裡把所有情況都指定成同一個 ID，IoTtalk 只要綁定一次。
def _load_device_id():
    """第一次執行時產生一個隨機 ID 存到 device_id.txt，之後都讀同一個（每台電腦、每位同學都不同）。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'device_id.txt')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            saved = f.read().strip()
        if saved:
            return saved
    new_id = uuid.uuid4().hex[:12]
    with open(path, 'w', encoding='utf-8') as f:
        f.write(new_id)
    return new_id


DEVICE_ID = _load_device_id()
DEVICE_NAME = f'flip_{DEVICE_ID[:4]}'     # IoTtalk 綁定時選這個名字

device_id = device_id_DataCollector = device_id_Inference = DEVICE_ID
device_name = device_name_DataCollector = device_name_Inference = DEVICE_NAME
for _tag in ('0', '1', '2'):     # 讓 DAI.py 帶類別編號時也用同一個 ID / 名稱
    globals()[f'device_id_{_tag}'] = globals()[f'device_id_DataCollector_{_tag}'] = DEVICE_ID
    globals()[f'device_name_{_tag}'] = globals()[f'device_name_DataCollector_{_tag}'] = DEVICE_NAME

# ================================================================
# 二、專案設定
# ================================================================
LABELS = {0: 'down', 1: 'up', 2: 'other'}
LABEL_ZH = {0: '螢幕朝下', 1: '螢幕朝上', 2: '其他（翻到一半/直立/明顯傾斜）'}
LIGHT_ON, LIGHT_OFF = 100, 0

MODEL_FILE = 'svm_model.joblib'
PREDICT_EVERY_SEC = 0.3   # 每隔多久預測一次（老師範例是 1.2 秒才一次）
K_CONFIRM = 2             # 連續幾次判斷相同才切換燈（越大越不會誤觸發，但反應越慢）
CONF_THRESHOLD = 0.60     # 模型信心低於這個值 → 當作「其他」，不動作
UP_SIGN = -1            # 這台電腦用的手機：螢幕朝上時 az 為正(+9.8) → +1；為負(-9.8) → -1
                        # 測試模式和預測模式都會用（預測時把加速度轉成和訓練資料相同的方向）


def _detect_mode():
    """從指令判斷模式（只用來顯示提示和決定要不要載入模型；真正選函式的是 DAI.py）。"""
    args = [a.lower() for a in sys.argv[1:]]
    if 'inference' in args:
        return 'Inference'
    if 'datacollector' in args:
        return 'DataCollector'
    return None


RUN_MODE = _detect_mode()

# ================================================================
# 三、共用小工具
# ================================================================
def _flatten(data):
    """
    把 IoTtalk 送來的資料攤平成一串數字。

    參數
    ----
    data : list
        Dummy_Control 只有一個維度 y1，Join Function 回傳的 6 個值會被包在裡面，
        所以實際收到的是 [[ax, ay, az, gx, gy, gz]] 或 [(ax, ..., gz)]。
    """
    out = []
    for v in data:
        if isinstance(v, (list, tuple)):
            out += _flatten(v)
        else:
            out.append(v)
    return out


def _six_values(data, who):
    """取出 6 個感測值（float）；格式不對就印出原因並回傳 None。"""
    try:
        vals = [float(v) for v in _flatten(data)]
    except (TypeError, ValueError):
        print(f'[{who}] 無法轉成數字，略過：{data}')
        return None
    if len(vals) < 6:
        print(f'[{who}] 只收到 {len(vals)} 個值（需要 6 個）：{vals}  → 檢查 Join 1 是否接了陀螺儀、Join Function 是否串成 6 個值')
        return None
    return vals[:6]


# ================================================================
# 四、DataCollector（蒐集模式）
# ================================================================
PERSON = '1'     # 多人分開錄時，每台電腦填自己的編號（'1'、'2'、'3'）→ 檔名變成 rawdata1_<類別>.csv
                # 一個人錄就留空 → rawdata_<類別>.csv
CSV_FILE = 'rawdata.csv'
_collect_count = 0


def set_csv_tag(tag):
    """DAI.py 會用指令裡的數字呼叫這個函式，決定寫入 rawdata<PERSON>_<數字>.csv。"""
    global CSV_FILE
    CSV_FILE = f'rawdata{PERSON}_{tag}.csv' if tag is not None and str(tag).strip() else 'rawdata.csv'
    if str(tag) not in ('0', '1', '2'):
        print(f'⚠ 類別編號 {tag} 不是 0/1/2，datapreprocessing.py 不會讀這個檔')


def save_to_csv(row):
    """接在檔案最後面寫一列，並立刻存到硬碟（Ctrl+C 中斷也不會掉資料）。"""
    with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(row)
        f.flush()
        os.fsync(f.fileno())


def Dummy_Sensor_DataCollector():
    """蒐集模式不控制燈，回傳 None = 不送資料（老師範例是送隨機數）。"""
    return None


def Dummy_Control_DataCollector(data: list):
    """
    蒐集模式：每收到一筆手機資料就寫一列 [時間(毫秒), ax, ay, az, gx, gy, gz]。

    參數
    ----
    data : list，IoTtalk 經 Join 1 送來的資料
    """
    global _collect_count
    vals = _six_values(data, 'DataCollector')
    if vals is None:
        return
    save_to_csv([int(time.time() * 1000)] + vals)
    _collect_count += 1
    print(f'[DataCollector] #{_collect_count:<5} {CSV_FILE}  acc=({vals[0]:6.2f},{vals[1]:6.2f},{vals[2]:6.2f})'
          f'  gyro=({vals[3]:7.1f},{vals[4]:7.1f},{vals[5]:7.1f})')


# ================================================================
# 五、Inference（預測模式）
# ================================================================
class RealtimeFlip:
    """
    即時判斷翻面並決定燈的亮度。

    流程（每收到一筆資料）：
      1. 存進緩衝區（只留最近 3 秒）
      2. 每隔 PREDICT_EVERY_SEC 秒，取最後 1.2 秒，用「訓練時選定的同一套前處理」轉成 60 個數值
      3. SVM 預測類別與信心
      4. 防抖動：信心不夠 → 當作其他；連續 K_CONFIRM 次都是「朝上」才開燈、都是「朝下」才關燈；
         「其他」永遠不改變燈 → 翻到一半不算

    參數
    ----
    model_path : 模型檔路徑
    k_confirm, conf_threshold, predict_every : 見上方設定
    """

    def __init__(self, model_path=MODEL_FILE, k_confirm=K_CONFIRM,
                 conf_threshold=CONF_THRESHOLD, predict_every=PREDICT_EVERY_SEC, acc_sign=UP_SIGN):
        import joblib
        import datapreprocessing as dp
        self.dp = dp
        bundle = joblib.load(model_path)
        self.model = bundle['model']
        self.cfg = bundle['preprocess']
        if abs(bundle['window_sec'] - dp.WINDOW_SEC) > 1e-9:
            print(f'⚠ 模型訓練時視窗 {bundle["window_sec"]} 秒，現在是 {dp.WINDOW_SEC} 秒，請重新訓練')
        # 新模型的訓練資料已統一成「朝上 = az 為正」，這支手機若相反就把加速度乘 -1；
        # 舊模型（沒有這個標記）是用原始方向訓練的，不轉換
        self.acc_flip = bundle.get('acc_up_positive', False) and acc_sign < 0
        self.k, self.conf_th, self.every = k_confirm, conf_threshold, predict_every
        self.buf_t, self.buf_x = [], []
        self.history = []
        self.light = LIGHT_OFF
        self.last_pred_t = -1e9
        self.lock = threading.Lock()

    def add(self, vals, t=None):
        """
        加入一筆資料，必要時做一次預測。

        參數
        ----
        vals : 6 個感測值
        t : 時間（秒），None = 現在

        回傳
        ----
        None（這次沒預測）或 dict(label, conf, light, changed, reason)
        """
        t = time.time() if t is None else t
        if self.acc_flip:
            vals = [-vals[0], -vals[1], -vals[2]] + list(vals[3:6])
        with self.lock:
            self.buf_t.append(t)
            self.buf_x.append(vals)
            while self.buf_t and self.buf_t[0] < t - 3.0:
                self.buf_t.pop(0)
                self.buf_x.pop(0)
            if t - self.last_pred_t < self.every:
                return None
            self.last_pred_t = t
            vec = self.dp.realtime_vector(np.array(self.buf_t), np.array(self.buf_x), t, self.cfg)
            if vec is None:
                label, conf, reason = 2, 0.0, '資料不足/斷線'
            else:
                proba = self.model.predict_proba(vec.reshape(1, -1))[0]
                i = int(np.argmax(proba))
                label, conf, reason = int(self.model.classes_[i]), float(proba[i]), ''
                if conf < self.conf_th:
                    label, reason = 2, f'信心不足'
            self.history = (self.history + [label])[-self.k:]
            changed = False
            if len(self.history) == self.k and len(set(self.history)) == 1 and label in (0, 1):
                target = LIGHT_ON if label == 1 else LIGHT_OFF
                if target != self.light:
                    self.light, changed = target, True
            return dict(label=label, conf=conf, light=self.light, changed=changed, reason=reason)


_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        if not os.path.exists(MODEL_FILE):
            print(f'[Inference] 找不到 {MODEL_FILE}，請先執行 datapreprocessing.py 和 train.py')
            return None
        _detector = RealtimeFlip(MODEL_FILE)
        print(f'[Inference] 已載入模型（前處理方法 {_detector.cfg["method"]}）')
    return _detector


def Dummy_Control_Inference(data: list):
    """預測模式：收到手機資料 → 交給 RealtimeFlip 判斷。"""
    vals = _six_values(data, 'Inference')
    det = _get_detector()
    if vals is None or det is None:
        return
    r = det.add(vals)
    if r is None:
        return
    state = 'ON ' if r['light'] else 'OFF'
    if r['changed']:
        print(f'💡 燈 → {state}   （判斷 {LABELS[r["label"]]}，信心 {r["conf"]:.2f}）')
    else:
        note = f' {r["reason"]}' if r['reason'] else ''
        print(f'[Inference] 判斷={LABELS[r["label"]]:<5} 信心={r["conf"]:.2f}  燈={state}{note}')


_last_push = {'value': None, 't': 0.0}


def _throttled(value, resend_sec=1.0):
    """
    亮度有變化就立刻送；沒變化時每 resend_sec 秒才重送一次（回傳 None = 這次不送）。
    exec_interval 只有 0.1 秒，若每次都送，一秒會對伺服器送 10 次一樣的值。
    """
    now = time.time()
    if value != _last_push['value'] or now - _last_push['t'] >= resend_sec:
        _last_push.update(value=value, t=now)
        return value
    return None


def Dummy_Sensor_Inference():
    """預測模式：送目前亮度 100 / 0 給 Bulb（老師範例是直接送類別編號 0 / 1）。"""
    det = _detector
    return _throttled(LIGHT_OFF if det is None else det.light)


# ================================================================
# 六、測試模式（python DAI.py，不加參數）：檢查 IoTtalk 線路與手機方向
# ================================================================
_test_light = LIGHT_OFF


def Dummy_Control(data: list):
    """
    印出收到的 6 個值，並用最簡單的規則開關燈：
    重力方向的 z 分量 > 0.9 → 朝上開燈；< -0.9 → 朝下關燈；其他維持。
    """
    global _test_light
    vals = _six_values(data, 'Test')
    if vals is None:
        return
    a = np.array(vals[:3])
    gz = UP_SIGN * a[2] / (np.linalg.norm(a) + 1e-9)
    hint = '朝上' if gz > 0.9 else '朝下' if gz < -0.9 else '其他'
    if hint == '朝上':
        _test_light = LIGHT_ON
    elif hint == '朝下':
        _test_light = LIGHT_OFF
    print(f'[Test] acc=({a[0]:6.2f},{a[1]:6.2f},{a[2]:6.2f})  gyro=({vals[3]:7.1f},{vals[4]:7.1f},{vals[5]:7.1f})'
          f'  → {hint}  燈={"ON" if _test_light else "OFF"}')


def Dummy_Sensor():
    return _throttled(_test_light)


def on_register(r):
    print(f'Device name: {r["d_name"]}   ← IoTtalk 上左右兩個 Dummy_Device 都綁定這個名字')
    if RUN_MODE == 'DataCollector':
        tag = CSV_FILE.replace('.csv', '').split('_')[-1]
        zh = LABEL_ZH.get(int(tag), '?') if tag.isdigit() else '?'
        print(f'=== 蒐集模式：類別 {tag} = {zh}，寫入 {CSV_FILE} ===')
        print('手機保持這個狀態，錄 20 秒以上後按 Ctrl+C 結束；換位置後再執行一次（會接在同一個檔案後面）')
    elif RUN_MODE == 'Inference':
        _get_detector()
    else:
        print('=== 測試模式：手機平放朝上，az 應約 +9.8；若是 -9.8，把 UP_SIGN 改成 -1 ===')
