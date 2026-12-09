# Chạy sweep trên nhiều máy

Tài liệu này để đưa cho teammate. Nó giả định teammate **chưa** có repo, **chưa**
có môi trường Python, và không biết gì về cấu trúc sweep.

Mục tiêu: mỗi máy chạy một phần của cùng một block, kết quả gộp lại được **mà
không phải đổi tên file, không phải merge tay, không phải nhớ máy nào làm gì**.

---

## Vì sao chia được mà không cần đồng bộ

Ba tính chất có sẵn trong code làm việc này rẻ:

1. **Tên file log đã chứa seed.** `reinforce_{seed}_{variant}.csv` và
   `batch_{seed}_{variant}.csv`. Hai máy chạy hai seed khác nhau thì **không bao
   giờ** ghi vào cùng một file.
2. **Mỗi run độc lập hoàn toàn.** Không có trạng thái chung, không có thứ tự
   phụ thuộc giữa các seed. Seed 5 không cần seed 4.
3. **Skip-if-exists dựa trên nội dung file, không dựa trên sổ của ai.** Máy nào
   có file đủ dòng thì bỏ qua, máy nào không có thì chạy. Nên copy thư mục kết
   quả từ máy A sang máy B là đủ để B biết phần nào đã xong.

Nên cách gộp là: **copy thư mục**, không phải merge log.

---

## Bước 1 — Clone

```bash
git clone https://github.com/hlongit/policy-gradient-for-reinforcement-learning.git
cd policy-gradient-for-reinforcement-learning
```

Kiểm đúng commit trước khi chạy — số liệu chỉ so sánh được khi cùng code:

```bash
git log --oneline -1
```

Sidecar của mỗi run ghi `git_head` và `git_dirty`, nên lệch commit sẽ hiện ra
trong kết quả chứ không im lặng.

---

## Bước 2 — Môi trường

Cần **Python 3.12** và các gói trong `requirements.txt`. Bản đã đo trên máy
gốc: torch 2.14.1+cpu, gymnasium 1.3.0, highway-env 1.12.1, numpy 2.5.0,
matplotlib 3.11.0.

### conda (khuyến nghị, giống máy gốc)

```bash
conda create -n ml_env python=3.12 -y
conda activate ml_env
pip install -r requirements.txt
```

### venv

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### Biến môi trường bắt buộc

`torch` và `highway-env` cùng mang một bản OpenMP, và trên Windows việc này
làm tiến trình **chết ngay khi import**. Phải set trước khi chạy:

```powershell
# PowerShell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

```bash
# bash / zsh
export KMP_DUPLICATE_LIB_OK=TRUE
```

`sweep.py` tự set biến này cho từng worker, nên nếu chạy qua `sweep.py` thì
không cần làm tay. Chỉ cần khi chạy `train_reinforce.py` trực tiếp.

### Kiểm môi trường trước khi nhận việc

```bash
python experiments/train_reinforce.py --mode rtg --seed 999 --epochs 2 --outdir /tmp/probe
```

Phải ra `Done. CSV log: ...` và file có 2 dòng. Nếu ra
`ModuleNotFoundError` → chưa activate đúng env. Nếu chết im lặng hoặc lỗi
OpenMP → thiếu `KMP_DUPLICATE_LIB_OK`.

Xoá thư mục probe sau khi kiểm. Đừng để nó nằm trong `results/`.

---

## Bước 3 — Chọn phần của mình

Có **hai** cách chia. Dùng cái nào cũng được, nhưng **đừng trộn** hai cách giữa
các máy — trộn thì hai máy có thể nhận cùng một run.

### Cách A — chia theo shard (khuyến nghị khi ≥3 máy)

```bash
# máy 1
python experiments/sweep.py --blocks t1-seed --shard 1/3 --workers 6

# máy 2
python experiments/sweep.py --blocks t1-seed --shard 2/3 --workers 6

# máy 3
python experiments/sweep.py --blocks t1-seed --shard 3/3 --workers 6
```

`--shard I/N` chia **round-robin trên danh sách run đã sắp xếp**, không chia
khúc liền. Chia khúc liền sẽ đưa cả biến thể đắt (`ppo`) cho một máy và cả biến
thể rẻ (`vanilla`) cho máy khác.

Đã kiểm: với `t1-seed` (64 run), 3 shard cho 22/21/21 run, **0 trùng, 0 sót**;
4 shard cho 16/16/16/16, `ppo` rải đều 2 seed mỗi máy.

### Cách B — chia theo seed (khi 2 máy, hoặc khi muốn kiểm soát)

```bash
# máy 1
python experiments/sweep.py --blocks t1-seed --seeds 0 1 2 3 --workers 6

# máy 2
python experiments/sweep.py --blocks t1-seed --seeds 4 5 6 7 --workers 6
```

Cách này dễ đọc hơn khi cần giải thích "máy nào làm seed nào".

### Đặt tên máy

Mặc định lấy hostname. Nếu hai laptop cùng hostname mặc định của Windows,
**phải** đặt tay, nếu không hai máy ghi vào cùng một file log:

```bash
python experiments/sweep.py --blocks t1-seed --shard 1/3 --machine an --workers 6
```

Tên này thành `results/sweep/sweep_log.an.jsonl`. Hai máy → hai file → gộp
bằng `git` không bao giờ conflict.

---

## Bước 4 — Số worker

Đo trên máy gốc (10 core / 16 logical, pin `OMP_NUM_THREADS=1`), cùng 8 run,
cùng 5,650 bước:

| worker | span | throughput | speedup | hiệu suất |
|---|---|---|---|---|
| 1 (solo) | — | — | 1.0× | — |
| 4 | 808 s | 6.99 bước/s | 2.96× | 74% |
| 8 | 649 s | 8.71 bước/s | 3.68× | 46% |

**8 worker vẫn nhanh hơn 4 worker 1.24×**, nhưng mỗi worker chỉ còn 62% năng
suất. Nên:

- 10 core vật lý → **`--workers 6`** là điểm hợp lý; `8` nếu máy rảnh hoàn toàn.
- Đừng vượt số core vật lý. Vượt thì chậm hơn, không nhanh hơn.
- Trên laptop đang dùng cho việc khác: **`--workers 3`**.

### Ước thời gian trên máy của bạn

Chi phí đo được **423 ms mỗi `env.step()` ở 50 xe** trên máy gốc. Con số đó phụ
thuộc CPU, nên muốn biết máy mình nhanh/chậm bao nhiêu thì chạy probe đã có ở
Bước 2 rồi nhân lên:

```
thời gian cho N episode ≈ N × (bước/ep) × ms_bước ÷ số_worker_hiệu_dụng
```

với `bước/ep` thực tế: **~11** cho `vanilla`, **~18** cho `rtg-tbaseline` ở
lô ngắn. Ví dụ 64 run `t1-seed` (304 ep, ~11 bước) trên 4 worker: 64 × 304 ×
11 × 0.423 s ÷ 2.96 ≈ **30,000 s ≈ 8.4 h** — phần lớn block.

**Đừng ước bằng `s/episode`** so với số của người khác. Episode dài ngắn khác
nhau theo biến thể và theo giai đoạn học, nên `s/episode` chỉ so được khi cùng
biến thể, cùng số worker, cùng độ dài. Dùng `ms mỗi bước`.

---

## Bước 5 — Gửi kết quả về

Chỉ cần gửi **hai thứ**: thư mục block và file log của máy mình.

```bash
# trên máy teammate
git status --short          # phải sạch phần code
```

Kết quả nằm ở:

```
results/sweep/<block>/v<vehicles>/<cfg>/reinforce_<seed>_<variant>.csv
results/sweep/<block>/v<vehicles>/<cfg>/reinforce_<seed>_<variant>.json   (sidecar)
results/sweep/<block>/v<vehicles>/<cfg>/stdout_<seed>_<variant>.txt
results/sweep/sweep_log.<machine>.jsonl
```

Ba cách gửi, chọn một:

**a) Nén và gửi file** (đơn giản nhất, không cần quyền push)

```powershell
Compress-Archive -Path results\sweep -DestinationPath sweep-<machine>.zip
```

**b) Git branch riêng** (nếu có quyền push)

```bash
git checkout -b results/<machine>
git add results/sweep
git commit -m "Sweep results from <machine>"
git push -u origin results/<machine>
```

Người gộp `git merge` — chỉ có **thư mục mới** và **một file log riêng**, nên
không conflict.

**c) Copy trực tiếp** nếu chung mạng.

### Gộp ở máy gộp

```bash
# copy đè thư mục (file đã có thì giữ nguyên, file mới thì thêm)
cp -r sweep-<machine>/results/sweep/* results/sweep/

# xem trạng thái tổng
python experiments/sweep.py --status
```

`--status` đọc **mọi** file `sweep_log*.jsonl` và in ra `machines :` — nếu
thấy đủ tên các máy là đã gộp đúng.

---

## Kiểm sau khi gộp

```bash
python experiments/sweep.py --status
```

Ba thứ phải đúng:

| Kiểm | Đạt khi |
|---|---|
| `machines` | liệt kê đủ các máy đã chạy |
| `counts` → `ok` | bằng tổng số run của block |
| Không còn `failed` / `timeout` | hoặc nếu có, `error_hint` nói lý do |

Rồi mới báo cáo:

```bash
python experiments/sweep_report.py --block t1-seed --vehicles 50 --tail 50
```

**Script này sẽ raise nếu các seed khác `vehicles`.** Đó là cố ý: gộp log 20 xe
với 50 xe rồi lấy trung bình cho ra một số không mô tả cái nào.

---

## Bảy lỗi sẽ gặp, và cách nhận ra

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `ModuleNotFoundError: gymnasium` | chưa activate env | `conda activate ml_env` |
| Chết ngay, không traceback | thiếu `KMP_DUPLICATE_LIB_OK` | set `TRUE` |
| `Refusing to overwrite` | file đã có, không phải lỗi | đúng thiết kế; sweep tự skip |
| Hai máy ra cùng một run | trộn Cách A và Cách B | chia lại, chỉ một cách |
| `machines : unknown` | log cũ trước khi tách theo máy | đổi tên `sweep_log.<ten>.jsonl` |
| `sweep_report` raise về `vehicles` | trộn hai độ khó | truyền `--vehicles` |
| Chạy chậm hơn dự kiến | `--workers` > số core vật lý | giảm xuống 6 |

---

## Việc **không** nên giao cho teammate

- `t3-hyper`: nó đọc log của `t1-seed` để xếp hạng top-2, nên chỉ chạy được
  sau khi `t1-seed` xong **và** đã gộp. Chạy trên máy lẻ sẽ ra `DEFERRED`.
- `t4-variance`: mỗi seed ghi một `variance_stats.json`; chia được theo seed
  nhưng kết quả là bảng, không phải đường cong — gộp xong phải tự so, không có
  script tự làm.
- Bất cứ gì ghi vào `../Slide/`. Thư mục đó ngoài repo và không được đụng.

---

## Tóm tắt một khối để copy-paste

```bash
git clone https://github.com/hlongit/policy-gradient-for-reinforcement-learning.git
cd policy-gradient-for-reinforcement-learning
conda create -n ml_env python=3.12 -y && conda activate ml_env
pip install -r requirements.txt
python experiments/train_reinforce.py --mode rtg --seed 999 --epochs 2 --outdir /tmp/probe
# phải ra "Done." rồi xoá /tmp/probe
python experiments/sweep.py --blocks t1-seed --shard 1/3 --machine <ten> --workers 6
python experiments/sweep.py --status
```