# isaac-accel

讓 Isaac Sim 專案**依照每台電腦自動選最快的寫法**。

它會偵測 CPU、GPU、RAM，用你實際的資料試跑每種寫法，核對答案後選最快的，並記住結果。
換一台電腦會自動重新選。沒有 NVIDIA GPU 時會改用 CPU。

## 安裝

需要先裝好 Isaac Sim（在 Windows 11 + Isaac Sim 6.1 測試過）。

**Windows**

1. 按 GitHub 頁面上的 **Code → Download ZIP**，解壓縮。
2. 雙擊 `install.bat`。它會找到 Isaac Sim、安裝，並測量你的電腦（不到一分鐘）。

找不到 Isaac Sim 時會請你輸入路徑，也可以直接指定：`install.bat D:\isaacsim`

**Linux**（尚未實機測試）：`./install.sh /path/to/isaacsim`

安裝只會加入這個套件，不會更動 Isaac Sim 的 torch、Warp 或 NumPy。
移除：`D:\isaacsim\python.bat -m pip uninstall isaac-accel`

## 使用

**1. 啟動設定**：改這一行效果最大

```python
import isaac_accel as ia
from isaacsim import SimulationApp

app = SimulationApp(ia.launch_config(ia.detect()))
```

這是無視窗模式，會關掉沒人看的主視窗渲染和幀率上限。需要視窗時用 `launch_config(ia.detect(), headless=False)`。

**2. 運算**：第一次呼叫時自動挑選，之後直接用

```python
acc = ia.Accelerator()

to_points = acc.op("depth_to_points", fx=640, fy=640, cx=320, cy=240)
points = to_points(depth)               # (N, H, W) 公尺 -> (N, H, W, 3)

lidar = acc.op("raycast", points=vertices, triangles=faces, max_dist=30.0)
distance = lidar(origins, directions)   # 兩者皆 (N, 3)，方向為單位向量
```

NumPy 進就 NumPy 出，GPU tensor 進就 GPU tensor 出。要指定輸出位置可加 `out="cuda"` 或 `out="cpu"`。

**3. 影像儲存**：依剩餘空間自動放 VRAM、RAM 或硬碟

```python
with acc.frame_store(10_000, (240, 320, 3)) as store:
    store.append(images)                # uint8 (N, 240, 320, 3)
    batch = store.batch([5, 42, 7])     # float32，0 到 1
    print(store.place)                  # "vram"、"ram" 或 "disk"
```

store 用完就會清除，不是存檔用的。

**指令**（以 `D:\isaacsim` 為例）

```bat
D:\isaacsim\python.bat -m isaac_accel info
D:\isaacsim\python.bat -m isaac_accel tune
```

`info` 顯示硬體，`tune` 重新測量。結果存在使用者資料夾的 `.isaac_accel`。

## 加入自己的寫法

```python
@ia.register("my_op", "numpy", "cpu")       # 第一個是標準答案，寫最簡單的 CPU 版
def make(scale):
    return lambda x: x * scale

@ia.register("my_op", "torch-cuda", "cuda") # 會收到 GPU tensor
def make(scale):
    return lambda x: x * scale

result = acc.op("my_op", scale=2.0)(data)
```

答案和第一個不同、執行失敗，或顯存不夠（有提供 `vram` 估算時）的寫法都不會被選用。
修改既有寫法後請刪掉 `.isaac_accel` 資料夾，否則會沿用舊的選擇。

## 實測

RTX 4050 Laptop 6GB、i9-13900H、16GB RAM、Windows 11、Isaac Sim 6.1。時間皆為中位數。

**Isaac Sim 整體**（`examples/isaac_depth_camera.py`，2 台 640×480 深度相機轉點雲）

| 設定 | 每幀 ms | 每幀 CPU ms |
|---|---:|---:|
| 預設啟動 + NumPy | 32.5 | 79.1 |
| `launch_config` + NumPy | 21.2 | 59.8 |
| **`launch_config` + 自動挑選** | **20.0** | **55.8** |
| 預設啟動 + NumPy（最後重測） | 32.4 | 77.0 |

整體約快 1.6 倍，大部分來自啟動設定。這個場景的時間主要花在渲染，所以點雲運算再快，對整體幫助也有限。

**同一個運算，不同情況的最佳選擇**（`python -m isaac_accel tune`）

| 工作 | 資料在 CPU | 資料在 GPU |
|---|---|---|
| 深度圖 1 張 64×48 | NumPy | Warp CUDA |
| 深度圖 1 張 640×480 | torch CPU | Warp CUDA |
| 深度圖 64 張 320×240 | Warp CUDA | Warp CUDA |
| raycast 16 條 | Warp CPU | Warp CUDA |
| raycast 65,536 條 | Warp CUDA | Warp CUDA |

更底層的比較在 `benchmarks/`：`bench_warp.py` 比運算，`bench_memory.py` 比 RAM 與傳輸，數據在 `results/`。

## 常見問題

- **相機資料是空的**：要先呼叫 `omni.timeline.get_timeline_interface().play()`。
- **第一次呼叫比較慢**：正在測量，之後會直接用記住的選擇。
- **Windows 顯存不足卻沒報錯**：系統可能改用一般 RAM，速度會大幅下降，請看 `info` 的剩餘 VRAM。

## 測試

```bat
D:\isaacsim\python.bat -m unittest discover -s tests -t .
```
