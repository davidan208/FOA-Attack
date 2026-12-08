# SOTAttack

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
