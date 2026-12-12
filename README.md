# 手機翻面開關燈

把手機的加速度計和陀螺儀資料透過 IoTtalk 傳到電腦，用 SVM 模型判斷手機的狀態，再透過 IoTtalk 控制燈泡：

- 螢幕朝上 → 燈亮
- 螢幕朝下 → 燈滅
- 翻到一半、直立、明顯傾斜 → 燈維持原狀

拿著手機走路、輕微晃動時，只要螢幕仍朝上就算朝上（燈亮），朝下同理。

程式架構沿用老師的 Antigravity 範例（`DAI.py` + `SA.py`，以 `DataCollector` / `Inference` 切換模式）。

---

## 目錄

1. [整體流程](#1-整體流程)
2. [檔案說明](#2-檔案說明)
3. [安裝](#3-安裝)
4. [IoTtalk 設定](#4-iottalk-設定)
5. [蒐集資料（三人分工）](#5-蒐集資料三人分工)
6. [前處理與訓練（一次完成）](#6-前處理與訓練一次完成)
7. [上線](#7-上線)
8. [不連 IoTtalk 的測試工具](#8-不連-iottalk-的測試工具)
9. [可調整的參數](#9-可調整的參數)
10. [常見問題](#10-常見問題)
11. [相對老師範例的修改](#11-相對老師範例的修改)

---

## 1. 整體流程

```
          組員 1 的電腦              組員 2 的電腦              組員 3 的電腦
Step 1   DataCollector 0/1/2       DataCollector 0/1/2       DataCollector 0/1/2
蒐集      → rawdata1_0/1/2.csv      → rawdata2_0/1/2.csv      → rawdata3_0/1/2.csv
              └──────────────────────────┼──────────────────────────┘
                                         ▼  全部複製到同一台電腦、同一個資料夾
Step 2   python datapreprocessing.py    → 比較 7 種前處理方法，輸出 trainingdata.csv / testdata.csv
前處理
Step 3   python train.py                → svm_model.joblib（全組共用的一個模型）
訓練
Step 4   python DAI.py Inference        → 手機翻面 → 燈亮 / 燈滅
上線
```

### 類別

| 編號 | 狀態 | 燈 |
|---|---|---|
| 0 | 螢幕朝下：靜止，或拿著走動、輕微晃動 | 關（亮度 0） |
| 1 | 螢幕朝上：靜止，或拿著走動、輕微晃動 | 開（亮度 100） |
| 2 | 其他：翻轉中、翻到一半、直立、明顯傾斜（約 45° 以上） | 維持原狀 |

老師範例只有 0、1 兩類。我們加了「2 = 其他」，因為要做到「翻到一半不算」，模型必須看過翻到一半的資料，才知道那既不是朝上也不是朝下。

判斷的重點是**螢幕朝向**，不是手機有沒有在動：拿著手機走路但螢幕朝上，仍然算朝上。所以類別 0、1 的資料要同時包含靜止和走動、晃動的情況，模型才會學到「晃動不影響朝向」。

---

## 2. 檔案說明

| 檔案 | 用途 | 是否修改過老師的版本 |
|---|---|---|
| `DAI.py` | IoTtalk 主程式，依指令選擇 `SA.py` 裡對應的函式 | 沒改 |
| `DAN.py`、`csmapi.py`、`Agent.py` | IoTtalk 官方函式庫 | 沒改 |
| `SA.py` | 裝置設定、蒐集資料、即時預測、控制燈 | 修改 |
| `datapreprocessing.py` | 原始資料 → 訓練資料，並比較 7 種前處理方法 | 大幅修改 |
| `train.py` | 訓練 SVM 模型 | 修改 |
| `replay.py` | 把 CSV 當成即時資料重播，不連 IoTtalk 也能測試 | 新增 |
| `simulate_data.py` | 產生模擬資料到 `sim\`，沒有手機時也能把流程跑通 | 新增 |
| `requirements.txt` | 需要安裝的 Python 套件 | — |

### 執行後產生的檔案

| 檔案 | 由誰產生 | 內容 |
|---|---|---|
| `device_id.txt` | `SA.py`（第一次執行時） | 這台電腦的 IoTtalk 裝置 ID，**不要刪** |
| `rawdata<人>_<類別>.csv` | `DAI.py DataCollector` | 原始感測資料，每列 `[時間(毫秒), ax, ay, az, gx, gy, gz]`，無標題列 |
| `trainingdata.csv`、`testdata.csv` | `datapreprocessing.py` | 每列 60 個數值（10 點 × 6 值）+ 1 個類別，無標題列 |
| `preprocess_method.json` | `datapreprocessing.py` | 選用的前處理方法（上線時要用同一套） |
| `preprocessing_comparison.csv` | `datapreprocessing.py` | 7 種方法的比較表，可直接放進報告 |
| `svm_model.joblib` | `train.py` | 模型（含前處理設定） |

---

## 3. 安裝

在專案資料夾開 PowerShell，執行一次：

```powershell
python -m pip install -r requirements.txt
```

（選用）先用模擬資料把整套流程跑一遍，確認環境沒問題。模擬資料全部放在 `sim\`，不會影響正式資料：

```powershell
python simulate_data.py
python datapreprocessing.py --dir sim
python train.py --dir sim
python replay.py sim\scenario.csv --model sim\svm_model.joblib
```

---

## 4. IoTtalk 設定

### 4-1 Join 1：手機 → Dummy_Control（收感測資料）

```
Smartphone (IDF)  Acceleration
  x1~x3  Type: sample        Function: 0003
Smartphone (IDF)  Gyroscope
  x1~x3  Type: sample        Function: 0003

Join Function 的輸入順序
  z1 → Acceleration
  z2 → Gyroscope             ← 順序不能反，程式假設前 3 個值是加速度

Dummy_Device (ODF)  Dummy_Control
  y1  Function: disabled
```

Join Function：

```python
def run(*args):
    # args[0] = [ax, ay, az]，args[1] = [gx, gy, gz]
    # 兩個 list 相加 = 串在一起 → [ax, ay, az, gx, gy, gz]
    return args[0] + args[1]
```

**Type 一定要選 `sample`，不能選 `variant`。** `variant` 傳的是「這次減上次」的變化量，手機靜止時不管朝上或朝下都接近 0，模型就分不出來。`sample` 傳原始值：朝上時 az ≈ +9.8，朝下時 az ≈ −9.8。

### 4-2 Join 4：Dummy_Sensor → Bulb（控制燈）

```
Dummy_Device (IDF)  Dummy_Sensor
  x1  Type: sample
Bulb (ODF)  Luminance-O
  Function: disabled
```

程式送出的值是 100 或 0，直接當作亮度。

### 4-3 綁定裝置（每台電腦只要綁一次）

老師的 `DAI.py` 預設會依「模式 + 類別」產生不同的裝置，例如 `MAC_DataCollector_0`，每換一個指令就要重新綁定。我們在 `SA.py` 把所有模式、所有類別都指定成同一個裝置 ID：

- 第一次執行時隨機產生一個 ID，存到 `device_id.txt`，之後都讀同一個。
- 終端機會印出 `Device name: flip_xxxx`。
- 在 IoTtalk 網頁上，**左邊**的 Dummy_Device（Dummy_Sensor）和**右邊**的 Dummy_Device（Dummy_Control）都選 `flip_xxxx`。
- Smartphone 和 Bulb 照一般方式綁定。

每台電腦的 `device_id.txt` 都不同，所以三位組員各自綁定自己的 `flip_xxxx`，不會撞名。刪掉 `device_id.txt` 會產生新的 ID，就要重新綁定。

### 4-4 MQTT

`SA.py` 最上面：

```python
USE_MQTT = False   # 預設走 HTTP，不需要 MQTT 帳號密碼
```

- `False`（預設）：程式每 0.1 秒向 IoTtalk 拿一次資料，不會出現 `Not authorized`。
- 拿到正確的 MQTT 帳號密碼後，可改成 `True`，並填入 `MQTT_User` / `MQTT_PW`。

### 4-5 確認線路（測試模式）

```powershell
python DAI.py
```

1. 手機平放、螢幕朝上：終端機應顯示 `az` 約 **+9.8**、`→ 朝上`，燈亮。
2. 翻面：`az` 約 −9.8，燈滅。如果剛好相反（朝上時 `az` 約 −9.8），把 `SA.py` 的 `UP_SIGN` 改成 `-1`。

**不同手機的正負號可能相反**（實測：組員 1 的手機朝上 az ≈ −9.7，組員 3 的手機朝上 az ≈ +9.8）。處理方式：
- 訓練：`datapreprocessing.py` 會看每個人「朝上」檔的 az，自動把相反的人的加速度乘 −1，統一成「朝上 = 正」，不用手動設定。執行時會印出哪些人被轉換。
- 上線：`UP_SIGN` 要設成「這台電腦現在用的手機」的方向，預測時才會轉成和訓練資料一樣的方向。換手機上線時要記得改。
- 實測（組員 1 + 3 的資料）：不統一方向時準確率 0.842，朝上朝下互相混淆；統一後 0.966。
3. 如果出現「只收到 3 個值」，代表陀螺儀沒接上 Join 1，或 Join Function 沒有把兩組串起來。
4. 按 `Ctrl + C` 結束。

---

## 5. 蒐集資料（三人分工）

三位組員各自在自己的電腦錄資料，最後合併起來訓練**一個**模型。

### 5-1 設定自己的編號

打開 `SA.py`，找到 `PERSON`，填自己的編號（三人不能重複）：

```python
PERSON = '1'     # 組員 1 填 '1'，組員 2 填 '2'，組員 3 填 '3'
```

錄出來的檔名會是 `rawdata<編號>_<類別>.csv`：

| 檔名 | 意思 |
|---|---|
| `rawdata1_0.csv` | 組員 1，螢幕朝下 |
| `rawdata2_1.csv` | 組員 2，螢幕朝上 |
| `rawdata3_2.csv` | 組員 3，其他 |

`PERSON` 留空的話，檔名是 `rawdata_<類別>.csv`（單人使用時的老師範例格式），一樣會被讀進訓練。

### 5-2 錄資料

```powershell
python DAI.py DataCollector 1     # 螢幕朝上
python DAI.py DataCollector 0     # 螢幕朝下
python DAI.py DataCollector 2     # 其他
```

指令最後的數字一定要是 `0`、`1`、`2`。**不要**寫成 `DataCollector 1_1` 之類的形式：前處理不會讀那個檔，而且 `DAI.py` 會把它接到裝置名稱後面，變成新的裝置，又要重新綁定。

每段錄製的節奏：

```
先把手機擺好 → 執行指令 → 等 20~30 秒（手不要碰手機）→ Ctrl+C
→ 換個位置或角度 → 再執行同一個指令（會接在同一個檔案後面）
```

開頭和結尾各 1 秒會在前處理時自動剪掉，所以按 Enter、按 Ctrl+C 時手碰到手機沒關係。

### 5-3 每人建議錄的量

| 指令 | 段數 | 每段的變化 |
|---|---|---|
| `DataCollector 1` 朝上 | ≥ 5 段，每段 20~30 秒 | 靜止：桌上直放、橫放、床上或沙發上；動態：螢幕朝上拿在手上站著、走路、輕微晃動 |
| `DataCollector 0` 朝下 | ≥ 5 段，每段 20~30 秒 | 同上（螢幕朝下） |
| `DataCollector 2` 其他 | ≥ 5 段，每段 20~30 秒 | 慢慢反覆翻、快速翻、直立拿著、斜 45 度以上停住、斜著拿著走 |

- 類別 0、1：靜止和動態大約各半。動態時晃動幅度要「明顯還是朝上/朝下」，不要晃到接近直立。
- 類別 2：手機的朝向不是朝上也不是朝下的情況，不論有沒有在動。
- 朝上和其他的界線（傾斜多少算「明顯傾斜」）由你們錄的資料決定，三個人要用同樣的標準。
- 三個人用不同的手機、不同的擺法，合起來的模型反而比較能適應各種情況。

### 5-4 合併

把三個人的 9 個 csv 複製到**同一台電腦**的專案資料夾（和 `datapreprocessing.py` 同一層）：

```
rawdata1_0.csv  rawdata1_1.csv  rawdata1_2.csv
rawdata2_0.csv  rawdata2_1.csv  rawdata2_2.csv
rawdata3_0.csv  rawdata3_1.csv  rawdata3_2.csv
```

資料夾裡如果還有測試時錄的 `rawdata_0/1/2.csv`，也會被一起訓練。不要的請先刪掉或移走。

三台電腦的時鐘不同步沒關係：每個檔是分開處理的。

---

## 6. 前處理與訓練（一次完成）

在合併資料的那台電腦執行：

```powershell
python datapreprocessing.py
python train.py
```

`datapreprocessing.py` 會讀資料夾內所有 `rawdata*_<類別>.csv`，比較 7 種前處理方法、自動選出最好的一種，輸出 `trainingdata.csv`、`testdata.csv`。想指定方法時：

```powershell
python datapreprocessing.py --method G
```

`train.py` 先用訓練資料訓練、用測試資料評估（印出準確率與混淆矩陣），最後用全部資料重新訓練，存成 `svm_model.joblib`。

### 6-1 前處理方法

老師範例的做法是：每 1.2 秒切一組；點數 ≥ 10 就取前 10 點，不到 10 點就依順序內插。這個做法保留為方法 A，其餘方法逐步加上改良：

| 方法 | 做法 | 處理的問題 |
|---|---|---|
| **A** | 老師範例原始做法 | 對照組 |
| **B** | A ＋ 依「時間」內插重採樣成 10 點 | A 在點多時只取前 10 點，後段資料被丟掉；點少時依「第幾點」內插，沒考慮間隔不均 |
| **C** | B ＋ 刪除重複時間戳、剪掉每段錄製頭尾 1 秒、刪除點太少（< 4）或中間斷線（> 0.8 秒）的組 | 開始錄和按 Ctrl+C 時手還在動，標籤是錯的；斷線的組不可信 |
| **D** | C ＋ Hampel 濾波找突波，用前後點**內插**取代 | 突波雜訊 |
| **E** | C ＋ Hampel 濾波找突波，直接**刪除** | 和 D 對照：「內插」vs「刪除」 |
| **F** | D ＋ 中位數平滑（每 3 點取中位數） | 小抖動 |
| **G** | D ＋ 滑動視窗（每 0.3 秒切一組，組與組重疊） | 樣本太少；同樣的錄音可切出約 4 倍組數 |

**Hampel 濾波：**對每個點，以前後各 3 點的**中位數**為「正常值」，以 **MAD**（中位數絕對偏差，可視為用中位數算的標準差）為「正常波動範圍」，偏離超過 3 倍即判為突波。用中位數是因為單一極端值會把平均數拉偏，卻幾乎不影響中位數。另設最小波動範圍（加速度 1 m/s²、陀螺儀 30 度/秒），避免手機靜止時的微小抖動被當成突波。

其他處理：

- **一個檔案有多段錄製：**相鄰兩筆資料相隔超過 3 秒就切成不同段，避免一組資料橫跨兩次錄製。
- **公平的訓練/測試切分：**每段錄製依時間切成前 70% 訓練、後 30% 測試，而且是先切再組資料。所有方法的測試時間範圍相同，同一段時間也不會同時出現在訓練和測試裡（避免「資料洩漏」讓分數虛高）。

### 6-2 怎麼看比較表

| 欄位 | 意義 |
|---|---|
| train / test | 訓練組數 / 測試組數 |
| accuracy | 測試組判對的比例 |
| macro_f1 | 每個類別 F1 分數的平均。類別數量不平均時比 accuracy 可靠 |
| coverage | 測試時間中有多少比例被拿來判斷。太低代表很多資料被刪掉，模型在那些時間沒有做判斷 |

自動選擇規則：macro_f1 最高者；平手時選訓練組數較多的。測試組數少時分數誤差大，資料錄得越多，比較結果越可信。

### 6-3 模型

| 項目 | 設定 |
|---|---|
| 模型 | StandardScaler + SVM（RBF kernel），與老師範例相同 |
| 類別不平均 | `class_weight='balanced'`：數量少的類別判錯時懲罰較重 |
| 信心值 | 外包 `CalibratedClassifierCV`，讓 SVM 輸出 0~1 的機率，上線時信心太低就不動作 |
| 樣本太少 | 某類別 < 30 組時，用資料增強（整組小角度旋轉 ≤ 10° + 少量雜訊）補足，並提醒多錄 |

**為什麼要標準化：**加速度約 ±10，陀螺儀約 ±500。不標準化的話，SVM 幾乎只看陀螺儀。

---

## 7. 上線

```powershell
python DAI.py Inference
```

其他組員要上線時，把 `svm_model.joblib` 複製到自己的專案資料夾再執行同一個指令即可。

即時預測的做法：

1. 每收到一筆資料存進緩衝區（只留最近 3 秒）。
2. 每 0.3 秒取最後 1.2 秒，用**訓練時選定的同一套前處理**轉成 60 個數值。
3. SVM 預測類別與信心。
4. 防誤觸：
   - 信心 < 0.6 → 當作「其他」
   - 連續 2 次都判斷為「朝上」才開燈、都判斷為「朝下」才關燈
   - 「其他」永遠不改變燈 → 翻到一半不算
5. 亮度有變化立刻送出；沒變化時每 1 秒重送一次。

---

## 8. 不連 IoTtalk 的測試工具

`replay.py` 把 CSV 依時間順序當作即時資料餵給預測程式，印出燈在什麼時候切換：

```powershell
python replay.py rawdata1_2.csv                                  # 重播「其他」：理想情況下燈一次都不切換
python replay.py sim\scenario.csv --model sim\svm_model.joblib   # 模擬情境（含正確答案，會算正確比例）
python replay.py rawdata1_2.csv --k 3 --conf 0.7                 # 試不同的防誤觸參數
```

---

## 9. 可調整的參數

| 參數 | 檔案 | 預設 | 調小 | 調大 |
|---|---|---|---|---|
| `PERSON` | SA.py | `''` | — | 組員編號，決定錄資料的檔名 |
| `K_CONFIRM` | SA.py | 2 | 反應快 | 不易誤觸發 |
| `CONF_THRESHOLD` | SA.py | 0.6 | 較常動作 | 只在很確定時動作 |
| `PREDICT_EVERY_SEC` | SA.py | 0.3 | 反應快 | 電腦負擔小 |
| `WINDOW_SEC` | datapreprocessing.py | 1.2 | 反應快，但易受雜訊影響 | 較穩，但反應慢 |
| `MIN_POINTS` / `MAX_GAP_SEC` | datapreprocessing.py | 4 / 0.8 | 刪得少 | 刪得多 |
| `HAMPEL_K` | datapreprocessing.py | 3.0 | 較多點被當突波 | 較少點被當突波 |
| `MIN_PER_CLASS` | train.py | 30 | 較少用資料增強 | 較常用資料增強 |

改了 `datapreprocessing.py` 的參數後，要重新執行 `datapreprocessing.py` 和 `train.py`。

---

## 10. 常見問題

| 症狀 | 原因 | 處理 |
|---|---|---|
| `Not authorized` | MQTT 帳號密碼錯誤 | 確認 `SA.py` 的 `USE_MQTT = False` 且已存檔 |
| 只收到 3 個值 | 陀螺儀沒接上，或 Join Function 沒有串接 | 見 4-1 |
| 朝上、朝下的 az 都接近 0 | Acceleration 的 Type 還是 `variant` | 改成 `sample` |
| 一直出現「資料不足/斷線」 | 手機沒在送資料，或網路慢 | 確認手機的 IoTtalk 頁面開著；或把 `MIN_POINTS` 降成 3 |
| 翻到一半或斜拿時燈會切換 | 類別 2 的資料不夠多元 | 多錄翻轉、斜拿；或把 `K_CONFIRM` 調大 |
| 拿著走路時燈會熄滅或閃 | 類別 1 缺少走動、晃動的資料 | 多錄「螢幕朝上拿著走」；或把 `CONF_THRESHOLD` 調低 |
| 錄的檔名是 `rawdata_1.csv` 不是 `rawdata1_1.csv` | `PERSON` 沒填或沒存檔 | 見 5-1；已錄好的檔直接改名即可 |
| 某個組員的檔沒被讀到 | 檔名不符合 `rawdata<編號>_<0/1/2>.csv`，或放錯資料夾 | 執行 `datapreprocessing.py` 時開頭會列出讀到的檔案，對照檢查 |
| `找不到 svm_model.joblib` | 還沒訓練，或模型檔沒複製過來 | 執行第 6 節，或複製模型檔 |
| 裝置名稱變回黑字 / 換了名字 | `device_id.txt` 被刪，或在別的資料夾執行 | 在同一個資料夾執行，重新綁定一次 |

---

## 11. 相對老師範例的修改

### SA.py

| 項目 | 老師範例 | 本專案 | 原因 |
|---|---|---|---|
| 裝置 ID / 名稱 | 每個模式、類別都不同 | 全部相同（`flip_xxxx`） | IoTtalk 只要綁定一次 |
| 錄資料檔名 | `rawdata_<類別>.csv` | 可加組員編號 `rawdata<編號>_<類別>.csv` | 三人分開錄、合併訓練 |
| MQTT | 一定要用 | `USE_MQTT` 開關，預設走 HTTP | 避開 Not authorized |
| 資料格式檢查 | 不是 6 個值時印警告 | 攤平後檢查，並提示是 Join 哪裡設錯 | 方便除錯 |
| 蒐集模式的 Dummy_Sensor | 送隨機數給燈 | 不送 | 錄資料時燈不該亂動 |
| 預測頻率 | 每 1.2 秒，視窗不重疊 | 每 0.3 秒，取最後 1.2 秒 | 反應更快 |
| 預測前處理 | 只有補點 / 截斷 | 與訓練時同一套（從模型檔讀方法） | 訓練和預測看到的資料一致 |
| 防誤觸 | 每次預測直接改變燈 | 信心門檻 + 連續 K 次確認 + 「其他」不動作 | 翻到一半不算 |
| 送給燈的值 | 類別編號 0 / 1 | 亮度 100 / 0 | 亮度 1 幾乎看不出亮 |
| 測試模式 | 印出資料、送隨機數 | 印出 6 個值，用簡單門檻開關燈 | 先確認線路和手機方向 |

### datapreprocessing.py

| 項目 | 老師範例 | 本專案 |
|---|---|---|
| 前處理 | 一種做法 | 7 種方法（A~G）比較，自動選最好的 |
| 讀取檔案 | `rawdata_0/1.csv` | 所有 `rawdata*_<0/1/2>.csv`，同類別多個檔全部讀入 |
| 多段錄製 | 不處理 | 相隔 > 3 秒切成不同段 |
| 訓練/測試切分 | 由 train.py 隨機切 80/20 | 每段依時間切 70/30，避免資料洩漏 |

### train.py

| 項目 | 老師範例 | 本專案 | 原因 |
|---|---|---|---|
| 類別 | 2 類 | 3 類 | 加入「其他」 |
| 模型 | StandardScaler + SVM(RBF) | 相同，加 `class_weight='balanced'` 與信心校正 | 類別不平均時不偏心；能輸出信心 |
| 樣本太少 | 不處理 | 資料增強補到 30 組 | 避免某類別學不起來 |
| 存檔內容 | 只有模型 | 模型 + 前處理方法 + 視窗設定 | 上線時自動用同一套前處理 |
