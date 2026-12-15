# SOTAttack: ablation số góc nhìn × kiểu trộn (nhánh `m_mix_sweep`)

Nhánh này chạy một việc: chọn số góc nhìn bổ sung M và đo thời gian chạy theo M, trên 100 cặp ảnh có từ khóa.

| | |
|---|---|
| M | 1 đến 10 |
| Kiểu trộn điểm | λ = 0,5 (50:50), thích nghi, đều trên M + 1 góc nhìn |
| Số cấu hình | 29 (ở M = 1, "đều" trùng với 50:50) |
| Số lần lặp | 3 seed (0, 1, 2), tổng 87 lần chạy, 8.700 ảnh |
| Giữ cố định | vùng cắt 0,5–0,9, 300 bước, ε = 16/255, I-FGSM, ba bộ mã hóa |
| Cách chạy | các góc nhìn và K-means của một bước đi theo lô trên GPU |

## 1. Chuẩn bị (máy 8× RTX 5090)

```bash
git clone -b m_mix_sweep https://github.com/davidan208/FOA-Attack.git
cd FOA-Attack
bash setup_vast.sh && source .venv/bin/activate
```

Tạo file `.env` trong thư mục này:

```bash
WANDB_API_KEY=...        # để xem tiến độ trên wandb
GEMINI_API_KEY=...       # chỉ cần cho bước chấm
DEEPSEEK_API_KEY=...     # chỉ cần cho bước chấm
```

## 2. Chạy

Lần chạy đầu tự tải ba bộ mã hóa (khoảng 7 GB) một lần, trước khi chia việc cho các card; sau đó mọi lần chạy đọc mô hình
từ ổ đĩa, không gọi mạng. Nếu server không vào được huggingface.co, script dừng và in hướng dẫn: đặt `HF_ENDPOINT` sang
một mirror vào được, hoặc chép mô hình từ máy khác bằng `rsync`.

Chạy trong `tmux`. Một lệnh cho toàn bộ phần tạo ảnh, tự dùng mọi card của máy:

```bash
WANDB_PROJECT=sotattack-ablation bash run_m_mix.sh
```

| Pha | Nội dung | Số lần chạy | Cách dùng card |
|:-:|---|:-:|---|
| 1 | λ = 0,5, seed 0, M = 1–10 | 10 | mỗi card một lần chạy, để số giây/ảnh sạch |
| 2 | λ = 0,5, seed 1 và 2 | 20 | ghép nhiều lần chạy trên một card |
| 3 | thích nghi, seed 0, 1, 2 | 30 | ghép |
| 4 | đều, seed 0, 1, 2 | 27 | ghép |

Xong pha 2 là có đường cong chọn M với đủ 3 seed. Trước pha 2, script tự đo trên một card khoảng 10 phút
(`bench_gpu.py`) để biết một lần chạy cần bao nhiêu bộ nhớ và nên ghép mấy lần chạy trên một card; kết quả ghi vào
`gpu_profile.json`.

Tùy chọn (đặt trước lệnh):

| Biến | Ý nghĩa |
|---|---|
| `PHASES="1 2"` | chỉ chạy các pha nêu ra |
| `GPUS=0,1,2,3` | chỉ dùng các card này (mặc định: tất cả) |
| `PER_GPU=1` | ép mỗi card một lần chạy ở mọi pha |
| `SMOKE=1` | chạy thử mỗi cấu hình 1 ảnh × 2 bước trước |

Bị ngắt giữa chừng thì chạy lại đúng lệnh: ảnh đã tạo được giữ, lần chạy dở làm tiếp từ ảnh kế.

## 3. Theo dõi trên wandb

Project `sotattack-ablation`, run `ablation_m_mix`. Cập nhật mỗi phút.

| Nhóm biểu đồ | Nội dung |
|---|---|
| `progress/percent`, `progress/images_done` | tiến độ chung của pha đang chạy |
| `progress/runs_done`, `runs_running`, `runs_waiting` | số lần chạy xong, đang chạy, đang chờ |
| `progress/hours_left`, `progress/images_per_hour` | số giờ còn lại và tốc độ của pha đang chạy |
| `images/<lần chạy>` | số ảnh đã xong của từng lần chạy |
| `step/<lần chạy>` | bước tối ưu của ảnh đang làm |
| `sec_per_image/<lần chạy>` | giây mỗi ảnh, hiện khi lần chạy xong |
| `timing/sec_per_image` theo `timing/M` | thời gian theo M, chỉ từ pha 1 |
| bảng `status` | mọi lần chạy: kiểu trộn, M, seed, trạng thái, số ảnh, giây mỗi ảnh (10 phút cập nhật một lần) |

Tên lần chạy: `fix05_M7_bv_s1` là λ = 0,5, M = 7, seed 1; `adaptive_bv_s0` là thích nghi, M = 5, seed 0
(M = 5 không ghi số).

Lỗi wandb (mất mạng, sai khóa) chỉ làm mất biểu đồ, không làm dừng việc tạo ảnh.

Nếu thấy `403 Forbidden ... API key cannot access this resource`: khóa không có quyền ghi vào project đó. Thường là do project
nằm trong một team: thêm dòng `WANDB_ENTITY=<tên team hoặc tên tài khoản>` vào `.env` (tên ở đầu đường dẫn
`wandb.ai/<entity>/<project>`), hoặc dùng khóa của đúng tài khoản đó (wandb.ai/authorize). Kiểm tra nhanh:
`.venv/bin/python -c "import wandb; wandb.login(relogin=True)"` rồi dán khóa.

## 4. Chấm và lấy kết quả

Chạy được trong lúc đang tạo ảnh (ở cửa sổ `tmux` khác) và chạy lại nhiều lần: phần đã chấm được bỏ qua.

```bash
WANDB_PROJECT=sotattack-ablation STAGE=eval bash run_m_mix.sh
```

Lệnh này cho Gemini 3.8 Flash (mức thấp) mô tả ảnh, DeepSeek chấm cả hai tác vụ, rồi ghi:

| File | Nội dung |
|---|---|
| `ablation_m_mix/eval/summary.md` | bảng M = 1–10 cho từng kiểu trộn (so với M = 5), và ba kiểu trộn ở M = 5 |
| `ablation_m_mix/eval/per_run.csv` | chỉ số của từng lần chạy |
| `ablation_m_mix/eval/timing.csv` | giây mỗi ảnh của từng lần chạy |
| `ablation_results.tgz` | toàn bộ ảnh và kết quả, để tải về |

Kết quả cũng được đẩy lên wandb: bảng `results_per_run`, `results_mean` và các đường `results/<chỉ số>_<kiểu trộn>`
theo `results/M`.

Thời gian theo M: đọc các dòng `fix05_*_s0` trong `timing.csv` (pha 1). Các lần chạy ghép card chạy chậm hơn nên
không dùng để báo cáo thời gian.

## 5. Thời gian dự kiến

Các con số dưới đây là ước tính, suy ra từ hai lần đo cũ (M = 5: 182 giây/ảnh, M = 7: 236 giây/ảnh, mỗi card một
lần chạy). Bản K-means theo lô và việc ghép card chưa được đo trên GPU; số thật xem ở `progress/hours_left`.

| Phần | Ước tính trên 8 card |
|---|:-:|
| Pha 1 | ~7 giờ |
| Pha 2 | ~10–14 giờ |
| Pha 3 và 4 | ~30–40 giờ |
| Tổng | khoảng 2 đến 2,5 ngày |

## 6. Khi có sự cố

| Hiện tượng | Xử lý |
|---|---|
| `FAILED <lần chạy>` | xem `ablation_m_mix/work/<lần chạy>/run.log`, rồi chạy lại lệnh |
| Hết bộ nhớ GPU ở pha ghép card | xóa `gpu_profile.json` để đo lại, hoặc thêm `PER_GPU=1` |
| Không thấy gì trên wandb | kiểm tra `WANDB_API_KEY` trong `.env` và biến `WANDB_PROJECT` |
| Muốn xem hàng đợi mà không chạy | `python ablation_runs.py --only <danh sách> --list` |

Các ảnh giữa hai kiểu trộn so được với nhau: cùng seed và cùng M thì ba kiểu trộn dùng cùng một dãy vùng cắt.

---

# SOTAttack: chạy một cặp ảnh

Tạo ảnh đối kháng có mục tiêu để đánh giá tính bền vững của mô hình ngôn ngữ đa phương thức.
Nhiễu được tối ưu cho từng cặp ảnh trên ba bộ mã hóa thị giác mở (CLIP ViT-B/16, ViT-B/32, OpenCLIP ViT-g/14).
Không có bước huấn luyện, và không truy vấn mô hình bị tấn công trong lúc tạo ảnh.

Mỗi bước, SOTAttack so khớp M + 1 góc nhìn (vùng cắt ngẫu nhiên) của ảnh nguồn với ảnh đích. Các góc nhìn này
có thể đi qua bộ mã hóa **song song** (một lô) hoặc **tuần tự** (từng góc nhìn một).

## Cài đặt

```bash
git clone https://github.com/davidan208/FOA-Attack.git
cd FOA-Attack
bash setup_vast.sh                     # tự chọn: có GPU NVIDIA thì cài bản CUDA, không có thì bản CPU
source .venv/bin/activate
```

| Máy | Lệnh cài | Ghi chú |
|---|---|---|
| RTX 50xx | `bash setup_vast.sh` | driver 570 trở lên |
| A6000, A100, H100 | `TORCH_CUDA=cu124 bash setup_vast.sh` | driver 550 trở lên |
| Mac, máy không có GPU NVIDIA | `TORCH_CUDA=cpu bash setup_vast.sh` | chạy được nhưng chậm |

Lần chạy đầu tải ba bộ mã hóa từ Hugging Face (khoảng 7 GB).

Trên CPU, mỗi bước mất khoảng 11 giây khi chạy tuần tự và 7 giây khi chạy song song (đo thử 3 bước trên một máy Mac
chip Apple, 32 GB), tức khoảng 54 và 34 phút cho một ảnh ở 300 bước. Muốn xem nhanh thì giảm số bước.
Chế độ `foa` của `demo.py` cần GPU NVIDIA.

## Chạy trực tiếp `SOTAttack.py`

Mặc định (trong `config/ensemble_3models.yaml`) là I-FGSM, 300 bước, M = 5, λ thích nghi, chạy tuần tự.

```bash
# tuần tự
python SOTAttack.py data.num_samples=2 data.output=out_seq

# song song
python SOTAttack.py data.num_samples=2 data.output=out_batch optim.batch_views=true
```

Thường dùng thêm: `optim.steps=100`, `optim.mix=fixed optim.fixed_lambda=0.5`, `model.device=cuda:1`.
Ảnh nguồn và ảnh đích lấy theo `data.cle_data_path` và `data.tgt_data_path` (thư mục). Ảnh kết quả nằm trong
`<data.output>/img/<tên lượt chạy>/`. Chạy lại cùng `data.output` thì các ảnh đã có được bỏ qua.

## Chạy qua `demo.py`

`demo.py` gọi `SOTAttack.py`, nhận thẳng đường dẫn một ảnh và in bảng thời gian.

Hai ảnh mẫu:

| Ảnh nguồn `samples/source.png` | Ảnh đích `samples/target.jpg` |
|:-:|:-:|
| <img src="samples/source.png" width="224"> | <img src="samples/target.jpg" width="313"> |

**Song song** (các góc nhìn đi thành một lô):

```bash
python demo.py --modes batch --src samples/source.png --tgt samples/target.jpg
```

**Tuần tự** (từng góc nhìn một):

```bash
python demo.py --modes seq --src samples/source.png --tgt samples/target.jpg
```

**Cả hai, để so thời gian:**

```bash
python demo.py --src samples/source.png --tgt samples/target.jpg
```

## Tham số

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--modes` | `batch`, `seq`, `foa` (FOA-Attack, cùng số lượt qua bộ mã hóa) | `seq,batch` |
| `--src`, `--tgt` | ảnh nguồn, ảnh đích (một file hoặc một thư mục) | `resources/images/...` |
| `--images` | số cặp ảnh khi dùng thư mục | 3 |
| `--start` | bắt đầu từ cặp thứ mấy | 0 |
| `--steps` | số bước tối ưu | 300 |
| `--views` | số góc nhìn bổ sung M | 5 |
| `--lam` | hệ số trộn λ cố định, hoặc `adaptive` | 0.5 |
| `--gpu` | số thứ tự GPU | 0 |
| `--out` | thư mục kết quả | `demo_out` |
| `--dry-run` | chỉ in lệnh, không chạy | |

## Kết quả

```
demo_out/<ngày_giờ>/
├── input/                 ảnh nguồn và ảnh đích đã dùng
├── batch/img/.../000.png  ảnh đối kháng (chạy song song)
├── seq/img/.../000.png    ảnh đối kháng (chạy tuần tự)
└── links.txt              đường dẫn các ảnh đối kháng
```

Cuối lượt chạy có bảng thời gian. Cột `s/image` cần từ 2 cặp ảnh trở lên (không tính thời gian tải mô hình);
với một cặp, xem cột `total s` (gồm cả tải mô hình).

Thời gian đo trên một GPU RTX 5090, λ = 0,5, M = 5, 300 bước: song song khoảng 182 giây/ảnh,
tuần tự khoảng 280 giây/ảnh.

## Nguồn

Phát triển từ [FOA-Attack](https://github.com/jiaxiaojunQAQ/FOA-Attack), vốn được xây dựng trên
[M-Attack](https://github.com/VILA-Lab/M-Attack).
