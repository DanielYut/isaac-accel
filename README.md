# isaac-accel

測試 [NVIDIA Warp](https://github.com/NVIDIA/warp) 能替 Isaac Sim 類的工作省下多少 CPU、GPU 和 RAM。
目前是獨立的微基準測試，不會啟動 Isaac Sim，也不代表整個模擬會有同樣的加速倍率。

## 執行

使用 Isaac Sim 內建的 Python，不用另外安裝套件（Windows）：

```bat
D:\isaacsim\python.bat bench_warp.py   --out results\warp.json
D:\isaacsim\python.bat bench_memory.py --out results\memory.json
```

請換成自己的 Isaac Sim 路徑。用一般 Python 則需要 `numpy`、`warp-lang`、`psutil` 和 CUDA 版 `torch`。
兩支會共用 GPU，不要同時執行。環境數、解析度等參數見 `--help`。

## 結果

RTX 4050 Laptop 6GB、i9-13900H、16GB RAM、Windows 11、Isaac Sim 6.1、Warp 1.16.0、torch 2.11.0+cu128。
時間為中位數，每種寫法都先核對答案才計時。

### 運算（`bench_warp.py`）

深度圖轉點雲，64 個環境，每張 320×240：

| 寫法 | 每次 ms |
|---|---:|
| NumPy | 37.5 |
| Warp CPU | 28.8 |
| Warp CUDA，每次經過 CPU 來回 | 16.2 |
| torch CUDA | 2.5 |
| **Warp CUDA，資料留在 GPU** | **0.49** |

LiDAR raycast，65,536 條光線對 8,192 個三角形：

| 寫法 | 每次 ms |
|---|---:|
| torch CUDA，暴力法 | 993 |
| Warp CPU，BVH | 27.9 |
| **Warp CUDA，BVH** | **0.50** |

- 同一個 GPU kernel，資料多繞 CPU 一趟就慢約 33 倍。
- torch 暴力法慢，主要是因為沒有 BVH，是演算法差異，不能當成 Warp 與 torch 的速度比。
- Warp 的輸出 buffer 事先配置並重複使用，torch 的寫法則每次重新配置。
- JSON 裡的 `torch_extra_mb` 只計 torch 每次呼叫額外配置的顯存，**不含** Warp 自己的 buffer 和 BVH。

### 記憶體（`bench_memory.py`）

1,000 張 320×240 RGB 影像，每批隨機取 64 張送上 GPU：

| 寫法 | RAM MB | 每批 ms | 每批 CPU ms | GPU 峰值 MB |
|---|---:|---:|---:|---:|
| float32 放 RAM | 1091 | 18.6 | 18.5 | 56 |
| uint8，CPU 轉換 | 431 | 24.0 | 23.4 | 56 |
| uint8，GPU 轉換 | 480 | 6.2 | 6.0 | 70 |
| **uint8 + pinned buffer，GPU 轉換** | 496 | **4.0** | **4.2** | 70 |
| uint8 memmap，GPU 轉換 | **260** | 6.5 | 6.8 | 70 |

- RAM 是程序的 private memory 增量，包含 CUDA 傳輸等固定開銷，不含 memmap 的檔案快取。
- memmap 是在檔案已進快取時量的。資料大於可用 RAM 時會受硬碟速度限制。

## 可以直接套用的做法

1. 資料留在 GPU，用 `wp.from_torch` / `wp.to_torch` 共用記憶體，避免在迴圈裡呼叫 `.cpu()` 或 `.numpy()`。
2. 輸出 buffer 只配置一次，之後重複使用。
3. 影像存成 `uint8`，送上 GPU 後才轉成浮點數。
4. RAM 夠就用 pinned buffer，不夠就用 memmap。
   重複使用同一塊 pinned buffer 時，要等前一次傳輸完成才能覆寫。
