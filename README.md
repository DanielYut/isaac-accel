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

**1. 啟動設定**

```python
import isaac_accel as ia
from isaacsim import SimulationApp

app = SimulationApp(ia.launch_config(ia.detect()))
```

這是無視窗模式，會關掉沒人看的主視窗渲染和幀率上限。需要視窗時用 `launch_config(ia.detect(), headless=False)`。

**2. 相機**：多台相機時效果最大，只要深度時最明顯

```python
rig = ia.CameraRig(["/World/Cam0", "/World/Cam1"], (640, 480), data="depth")
omni.timeline.get_timeline_interface().play()

app.update()
depth = rig.read()["depth"]             # GPU tensor (N, H, W)，單位公尺
```

- `data` 可以是 `"rgb"`、`"depth"` 或 `("rgb", "depth")`。用不到彩色就不要加，會快很多。
- 彩色可加 `quality="fast"` 再快一倍，但**光影會明顯不同**，不要和一般畫質的訓練資料混用。
- 同一個 rig 的相機解析度要相同。焦距等鏡頭設定可以不同，但相同時較快。渲染設定是全域的，只開深度 rig 時，視窗畫面也會受影響。
- 算點雲需要的相機內參：`ia.intrinsics("/World/Cam0", (640, 480))`

**3. 運算**：第一次呼叫時自動挑選，之後直接用

```python
acc = ia.Accelerator()

to_points = acc.op("depth_to_points", **ia.intrinsics("/World/Cam0", (640, 480)))
points = to_points(depth)               # (N, H, W) 公尺 -> (N, H, W, 3)

lidar = acc.op("raycast", points=vertices, triangles=faces, max_dist=30.0)
distance = lidar(origins, directions)   # 兩者皆 (N, 3)，方向為單位向量
```

NumPy 進就 NumPy 出，GPU tensor 進就 GPU tensor 出。要指定輸出位置可加 `out="cuda"` 或 `out="cpu"`。

**4. 影像儲存**：依剩餘空間自動放 VRAM、RAM 或硬碟

```python
with acc.frame_store(10_000, (240, 320, 3)) as store:
    store.append(images)                # uint8 (N, 240, 320, 3)
    batch = store.batch([5, 42, 7])     # float32，0 到 1
    print(store.place)                  # "vram"、"ram" 或 "disk"
```

store 用完就會清除，不是存檔用的。

**5. Isaac Lab**

```python
app = AppLauncher(headless=True, enable_cameras=True).app
ia.stop_viewport()                      # 無視窗也會偷畫一個 1280×720 畫面，關掉它

cfg.sim.physics = PhysxCfg(**ia.physx_buffers(num_envs))   # 只影響 GPU 物理的顯存
cfg.sim.device = "cpu"                  # 環境少時，CPU 物理可能快很多，請兩種都量
```

`PhysxCfg` 來自 `isaaclab_physx.physics`。緩衝區太小時 PhysX 會在 log 印出錯誤並漏掉碰撞，改場景後請檢查一次，不夠就加大 `contacts_per_env`。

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

**Isaac Sim 整體**（`examples/isaac_depth_camera.py`，4 台 640×480 深度相機轉點雲）

| 設定 | 每幀 ms | 每幀 CPU ms |
|---|---:|---:|
| 預設啟動 + NumPy（頭尾各測一次） | 47.2 / 49.6 | 112 / 122 |
| `launch_config` + NumPy | 36.7 | 88 |
| **`launch_config` + `CameraRig` + 自動挑選** | **11.5** | **34** |

**只看相機**（`benchmarks/bench_cameras.py`，4 台 640×480，皆已用 `launch_config`）

| 資料 | 一般寫法 ms | `CameraRig` ms | 畫面 |
|---|---:|---:|---|
| 深度 | 32.7 | **9.4** | 數值相同（差異約 0.001 mm） |
| 彩色 | 32.5 | **22.7** | 幾乎相同 |
| 彩色 `quality="fast"` | 32.5 | **10.4** | 光影明顯不同 |

這是只有方塊的簡單場景。場景越複雜、物理運算越多，倍率會不同，請用自己的場景量。

**Isaac Lab**（兩支 SO-101 手臂、3 台 320×240 相機，每個控制步的平均時間）

| 設定 | 1 個環境 | 16 個環境 | 16 個環境的整機顯存 |
|---|---:|---:|---:|
| 預設：GPU 物理、每台相機各自渲染（頭尾各測一次） | 63.0 / 61.4 ms | 151 / 160 ms | 5.9 / 6.1 GB |
| CPU 物理 + `CameraRig` + `stop_viewport` | 22.3 ms | 125 ms | 3.9 GB |
| 同上，`quality="fast"` | 22.2 ms | 33.8 ms | 2.9 GB |
| 同上，只要深度 | 18.9 ms | 29.8 ms | 2.9 GB |

同一場景不開相機，只比物理（中位數，GPU 已用 `physx_buffers`）：

| 環境數 | CPU 物理 ms | GPU 物理 ms |
|---:|---:|---:|
| 1 | **4.5** | 35.2 |
| 16 | **6.5** | 36.6 |
| 64 | **10.0** | 38.0 |
| 256 | **26.5** | 39.7 |

GPU 物理的時間幾乎不隨環境數增加，所以環境更多時會反過來由 GPU 勝出。

**會讓畫面變舊的設定**（移動一個物體，看舊畫面殘留多少）

- 一般畫質在移動後第一張約殘留 9–16%，之後幾張才消失。`quality="fast"` 第一張就幾乎乾淨（2% 以下）。
- DLSS 效能模式較快，但殘影嚴重，不建議用在會動的場景。
- `/app/hydraEngine/waitIdle=false` 會讓影像固定晚一步，速度也沒有明顯變快。

**同一個運算，不同情況的最佳選擇**（`python -m isaac_accel tune`）

| 工作 | 資料在 CPU | 資料在 GPU |
|---|---|---|
| 深度圖 1 張 64×48 | NumPy | Warp CUDA |
| 深度圖 1 張 640×480 | torch CPU | Warp CUDA |
| 深度圖 64 張 320×240 | Warp CUDA | Warp CUDA |
| raycast 16 條 | Warp CPU | Warp CUDA |
| raycast 65,536 條 | Warp CUDA | Warp CUDA |

更底層的比較也在 `benchmarks/`：`bench_warp.py` 比運算，`bench_memory.py` 比 RAM 與傳輸，數據在 `results/`。

## 常見問題

- **相機資料是空的**：要先呼叫 `omni.timeline.get_timeline_interface().play()`。
- **物體移動了，畫面卻沒變**：Isaac Sim 的相機在第二次 `app.update()` 才會反映變化。

以下是在 Isaac Sim 6.1 自己寫相機程式時會遇到的問題，`CameraRig` 已經處理：

- **不同鏡頭的相機拼在一起，內參全錯**：Isaac Sim 會把第一台的鏡頭套用到整張拼貼影像，而且不會報錯。v0.2.0 的 `CameraRig` 也有這個問題，請更新。
- **彩色全黑**：在預設渲染器下寫入 `/rtx/minimal/mode`，即使是 0 也會這樣。
- **讀到別台相機的畫面**：銷毀 render product 後用同名重建會沿用舊相機，請每次給不同的 `name`。
- **深度全是無限遠，或彩色全白**：還沒畫過任何彩色畫面，就關閉彩色渲染。
- **第一次呼叫比較慢**：正在測量，之後會直接用記住的選擇。
- **Windows 顯存不足卻沒報錯**：系統可能改用一般 RAM，速度會大幅下降，請看 `info` 的剩餘 VRAM。

## 測試

```bat
D:\isaacsim\python.bat -m unittest discover -s tests -t .
D:\isaacsim\python.bat tests\isaac_cameras.py
```
