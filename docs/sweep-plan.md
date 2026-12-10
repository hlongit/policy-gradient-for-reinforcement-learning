# Sweep plan — bốn block, thứ tự thao tác

Tài liệu này là **danh sách việc**, không phải lịch. Nó nói block nào làm gì,
theo thứ tự nào, kiểm cái gì sau mỗi bước, và cái gì được coi là "xong" của
block đó. Không có mốc giờ nào ở đây.

Manifest: `experiments/sweep_manifest.json`. Runner: `experiments/sweep.py`.
Đọc kết quả: `experiments/sweep_report.py`.

Code và mọi log đều nằm trong repo. Log của sweep ở `results/sweep/<block>/`,
có cột `vehicles` và sidecar JSON mỗi run.

---

## Trạng thái hiện tại

| Block | Trạng thái | Ghi chú |
|---|---|---|
| `t0-pilot` | **xong** (1/1 run) | 40 ep @ 50 xe, 315 s, 735 bước → **423 ms/bước** |
| `t1-seed` | **2/64 run** | `vanilla` seed 0, 1 — cả hai 304/304 |
| `t2-difficulty` | chưa chạy | 48 run (4 biến thể × 3 mức xe × 4 seed) |
| `t3-hyper` | **bị chặn** | cần log của `t1-seed` để xếp hạng top-2 |
| `t4-variance` | chưa chạy | 4 run (1 bảng / seed) |

`t0-pilot` đã trả lời câu hỏi nó sinh ra để trả lời: 50 xe **không** sụp.
Return first-10 12.51 → last-10 18.48, 18% episode chạm trần 40 bước,
`corr(return, steps) = 0.996`. Nhánh thiết kế vì thế là nhánh "còn tín hiệu",
tức `t1-seed` giữ nguyên 8 seed.

---

## Mô hình chi phí — ba con số đo được

Ngân sách compute tính từ ba phép đo, không từ ước lượng:

| Đại lượng | Số đo | Nguồn |
|---|---|---|
| Chi phí mỗi **bước** @ 50 xe | **423 ms** | `t0-pilot`: 310.8 s / 735 bước, 1 worker |
| Chi phí mỗi **bước** @ 20 xe | 155 ms | log cũ trong `results/logs/` |
| Hệ số song song 4 worker | **2.96×** | 8 run × 5,650 bước, 808 s span |
| Hệ số song song 8 worker | **3.68×** | cùng lô, 649 s span |

Nên `thời gian ≈ bước × 423 ms ÷ hệ số`, và chi phí **tỉ lệ với số xe**: 30 xe
≈ 254 ms/bước, 40 xe ≈ 338 ms/bước.

### Ẩn số lớn nhất: một episode dài bao nhiêu bước

Đây là chỗ **quyết định toàn bộ ngân sách**, và nó gần như chưa được đo.

Ở 20 xe, log cũ cho thấy biến thể **học được** chạm gần trần 40 bước trong 50
episode cuối:

| Biến thể | steps/ep (last 50) @ 20v, 3 seed | mean |
|---|---|---|
| `vanilla` | 9.1 / 9.6 / 14.4 | 11.0 |
| `vanilla-doc` | 38.3 / 19.6 / 38.7 | 32.2 |
| `rtg` | 39.9 / 14.2 / 35.6 | 29.9 |
| `rtg-tbaseline` | 40.0 / 40.0 / 40.0 | **40.0** |

Còn ở 50 xe thì **chỉ có một phép đo**: `vanilla`, 304 ep, **11.2 bước/ep** —
nhưng `vanilla` là biến thể gần như không học (8.8 return), nên nó là **ca
thấp**, không phải ca điển hình.

Nên ngân sách phải chạy hai kịch bản, và chênh nhau **1.6×**:

- **ca thấp:** 50 xe làm episode co lại còn 60% độ dài đo được ở 20 xe (bài
  khó hơn → đâm sớm hơn).
- **ca cao:** 50 xe giữ nguyên độ dài như ở 20 xe.

Không có dữ liệu nào chọn giữa hai ca. Đó là lý do dải dưới rộng.

---

## Bốn T — câu hỏi, tiêu chí, số lượng, thời gian

| T | Câu hỏi | Ma trận | Runs | Env-ep | Serial | Wall @4w | Wall @8w |
|---|---|---|---|---|---|---|---|
| **T1** | Xếp hạng 8 biến thể có ổn định? | 8 bt × 8 seed × 304 ep @ 50v | **64** | 19,456 | **42–68 h** | **14–23 h** | 11–18 h |
| **T2** | Kết luận có bền theo độ khó? | 4 lõi × 4 seed × 3 mức (30/40/50) × 304 ep | **48** | 14,592 | **28–46 h** | **9–15 h** | 7.5–12.5 h |
| **T3** | Người thắng có thắng thật? | top-2 × 3 cấu hình × 5 seed × 304 ep @ 50v | **30** | 9,120 | **23–39 h** | **7.8–13 h** | 6.3–10.5 h |
| **T4** | Bảng phương sai @ 50 xe | 4 seed × 500 traj + 40 warm | **4** | 2,160 | **5.1 h** | **1.7 h** | 1.4 h |
| | | | **146** | **45,328** | **98–158 h** | **33–53 h** | **27–43 h** |

T4 không có dải vì bước/ep của nó là warm 40 + rollout cố định, không phụ
thuộc biến thể nào học giỏi đến đâu.

### Phép đo hạ dải này xuống — 90 phút

Chạy **8 biến thể × 1 seed × 60 episode @ 50 xe**, đọc steps/ep từ CSV:

```bash
python experiments/sweep.py --blocks steps-probe --workers 4
```

8 × 60 episode × ~20 bước × 423 ms ÷ 2.96 ≈ **1.4 h**. Đổi lại, dải 33–53 h
thu về khoảng ±15%, và mọi con số trong bảng trên thành số đo thay vì kịch bản.

Đây là phép đo **rẻ nhất trong toàn bộ kế hoạch tính theo giá trị**: nó không
trả lời câu hỏi khoa học nào, nhưng nó quyết định ngân sách của ba block lớn
nhất. Nếu chỉ làm được một việc trước khi thả máy chạy, làm việc này.

### T1 — seed robustness (headline)

- **Tiêu chí đạt:** 64/64 `ok`; mọi CSV 304 dòng (batch variant 38 update);
  mọi dòng `vehicles=50`; báo cáo có mean ± 95% CI **và** p-value thật.
- **Vì sao 8 seed:** sign test hai phía với n=4 có p nhỏ nhất **0.125**, n=5 là
  0.0625 — không kết luận được gì dù hiệu ứng lớn cỡ nào. n=8 → **0.0078**.
- **Đã có:** `vanilla` seed 0 và 1, 304/304, 11.2 bước/ep — tức 2 run rẻ nhất
  của block, và đúng biến thể ít tốn thời gian nhất. Không dùng chúng để suy
  thời gian của 62 run còn lại.
- **Còn lại:** 62 run.

### T2 — difficulty robustness

- **Tiêu chí đạt:** ba mức × 4 biến thể, đặt cạnh ô **20 xe đã có** thành bốn
  điểm; hình "thứ hạng × độ khó".
- **Cả hai kết cục đều là kết quả:** thứ hạng đảo, hoặc mọi thứ sụp về nhau ở
  một mức nào đó ("phương pháp bền tới khoảng X xe").
- **Rẻ hơn T1 dù cùng số mức:** 30/40 xe có ms/bước thấp hơn 50 xe.
- **Phụ thuộc:** không.

### T3 — hyperparameter sensitivity

- **Tiêu chí đạt:** thứ hạng có đảo khi đổi γ/λ/lr trong khoảng khảo sát không.
- **Bị chặn thật:** đọc log T1 để xếp hạng top-2.
- **Cẩn thận:** grid khai theo **họ**; C3 của hai họ không cùng nghĩa.
- **Cùng số run với T2 nhưng đắt hơn:** toàn bộ ở 50 xe.

### T4 — variance @ 50 xe

- **Tiêu chí đạt:** bảng 50 xe đặt cạnh bảng 20 xe, kèm ghi chú warm 40 đủ chưa.
- **Đọc gì:** `trace(Cov)` chưa chuẩn hoá **và** `trace/‖E[g]‖²`. Cái đầu giảm
  60% phần lớn chỉ là gradient nhỏ đi — Adam không thấy điều đó.
- **Cảnh báo lặp lại:** warm 40 ở 50 xe thấy ít bước hơn ở 20 xe.

### Bốn giả định còn lại, không phải số đo

| Giả định | Ảnh hưởng |
|---|---|
| Bước/ep của 7 biến thể ở 50 xe | **1.6×** toàn bộ ngân sách — ẩn số chính |
| `a2c-gae`/`ppo`/`measure_variance` cùng chi phí/bước | PPO 4 epoch backward có thể đội T1/T3 |
| 2.96× đúng cho mọi loại trainer | Đo trên `rtg-tbaseline` thôi |
| 423 ms/bước trên máy teammate | Chạy probe Bước 2 của `docs/multi-machine.md` |

---

## Block A — `t1-seed` (headline)

**Câu hỏi:** xếp hạng tám biến thể trên cùng một bài, ở độ khó chuẩn (50 xe),
với đủ seed để phép so sánh cặp nói được điều gì.

### Các bước

1. **Dry-run trước, luôn luôn.**
   ```bash
   python experiments/sweep.py --blocks t1-seed --dry-run | Select-Object -First 3
   ```
   Kiểm: `--vehicles 50` có trong lệnh; `--epochs 304`; `--outdir` trỏ vào
   `results/sweep/t1-seed/v50/base`; biến thể batch đi qua `train_batch.py`,
   biến thể một-episode đi qua `train_reinforce.py`.

2. **Smoke một run trước khi thả cả block.**
   ```bash
   python experiments/sweep.py --blocks t1-seed --workers 1 --limit 1
   ```
   Kiểm: CSV có 304 dòng, cột `vehicles` = 50, sidecar `.json` có
   `"status": "ok"`, `"vehicles": 50`, `git_dirty` đúng.

3. **Thả phần còn lại.**
   ```bash
   python experiments/sweep.py --blocks t1-seed --workers 4
   ```
   Chạy lại lệnh y nguyên là cách resume: run nào đã đủ dòng thì skip, run nào
   CSV thiếu dòng thì bị đổi tên `*.partial-<stamp>.csv` rồi chạy lại. Không
   cần cờ gì thêm, và **không** truyền `--overwrite`.

4. **Theo dõi mà không cần nhìn màn hình.**
   ```bash
   python experiments/sweep.py --status
   ```
   In từng run kèm `rows/expected`, thời gian, và hint lỗi cho run hỏng.

5. **Kiểm tính nhất quán của block sau khi đủ 64 run.**
   - `results/sweep/sweep_status.json` → `counts` phải là `ok=64`.
   - Không còn file `*.partial-*` nào trong block.
   - Mọi CSV có 304 dòng (hoặc 38 update với ba biến thể batch), mọi dòng có
     `vehicles,50`.

6. **Báo cáo.**
   ```bash
   python experiments/sweep_report.py --block t1-seed --vehicles 50 --tail 50 \
       --json results/sweep/t1-seed/report.json
   ```
   Đọc: mean ± 95% CI theo seed, bảng so sánh cặp, và dòng "smallest attainable
   p". Với 8 seed con số đó là **0.0078** — đây là lần đầu trong dự án một
   phép so sánh *có thể* đạt p ≤ 0.05.

7. **Hình.**
   ```bash
   python experiments/plot_results.py --logdir results/sweep/t1-seed/v50/base \
       --outdir results/figures/t1-seed
   python experiments/plot_batch.py   --logdir results/sweep/t1-seed/v50/base \
       --outdir results/figures/t1-seed
   ```

**Xong khi:** 64/64 `ok`, báo cáo có CI, và biến thể nào chênh nhau thì đọc được
p-value thật chứ không phải p bị chặn bởi số seed.

**Đừng làm:** đừng so `vanilla-doc` với `a2c-gae` như hai thuật toán khác nhau
khi `vanilla-doc-b8` nằm cùng bảng — đối chứng batch là để tách "nhiều dữ liệu
hơn" khỏi "thuật toán khác".

---

## Block B — `t2-difficulty`

**Câu hỏi:** thứ hạng có sống sót khi đổi độ khó không, và nếu không thì gãy ở
đâu.

### Các bước

1. **Dry-run, kiểm ba mức xe.**
   ```bash
   python experiments/sweep.py --blocks t2-difficulty --dry-run
   ```
   Phải thấy ba thư mục `v30`, `v40`, `v50` và **mỗi** lệnh có `--vehicles`
   tương ứng. Nếu chỉ thấy một mức thì `vehicles` trong manifest đã bị đọc như
   int thay vì list.

2. **Chạy.** Độc lập với `t1-seed`, nên khởi động được cùng lúc:
   ```bash
   python experiments/sweep.py --blocks t2-difficulty --workers 4
   ```

3. **Kiểm.** 48 run `ok`. Cộng ô đối chứng **đã có sẵn** ở 20 xe
   (`results/logs/`, 3 seed) — bảng cuối cùng có bốn mức: 20 / 30 / 40 / 50.

4. **Báo cáo theo từng mức, không gộp.**
   ```bash
   python experiments/sweep_report.py --block t2-difficulty --vehicles 30 --tail 50
   python experiments/sweep_report.py --block t2-difficulty --vehicles 40 --tail 50
   python experiments/sweep_report.py --block t2-difficulty --vehicles 50 --tail 50
   ```
   Truyền `--vehicles` là bắt buộc về mặt logic: gộp hai độ khó rồi lấy trung
   bình cho ra một số không mô tả cái nào, và `stack_runs` sẽ raise nếu ai đó
   cố làm thế bằng code.

5. **Hình "thứ hạng × độ khó"**: trục x là `vehicles_count`, trục y là
   mean ± CI, một đường mỗi biến thể. Đây là hình trả lời trực tiếp câu hỏi của
   block, và nó cần một script riêng đọc ba báo cáo JSON ở bước 4.

**Xong khi:** có bốn mức độ khó trên cùng một hình, và trả lời được: thứ hạng
đảo ở đâu, hay không đảo. **Cả hai đều là kết quả.** Nếu mọi thứ sụp về ~0 ở
mức nào đó thì đó là "phương pháp bền tới khoảng X xe" — phát biểu mạnh hơn
"PPO hơn rtg-tbaseline 0.6 điểm".

**Đừng làm:** đừng kết luận từ chỗ đường nào cao hơn nếu CI chồng nhau. Đối
chiếu cặp theo seed mới là phép so sánh, không phải hai mean cạnh nhau.

---

## Block C — `t4-variance`

**Câu hỏi:** bảng phương sai gradient ở 50 xe, đặt cạnh bảng 20 xe đã có.

### Các bước

1. **Chạy (độc lập, khởi động cùng lúc được).**
   ```bash
   python experiments/sweep.py --blocks t4-variance --workers 2
   ```
   Mỗi seed một thư mục `seed<N>`, vì bảng là một JSON tên cố định — ba seed
   trong cùng thư mục sẽ ghi đè nhau và để lại một bảng tự nhận là ba.

2. **Đọc bảng chưa chuẩn hoá VÀ bảng chuẩn hoá.** `trace(Cov)` giảm 60% phần
   lớn chỉ là gradient nhỏ đi; Adam không thấy điều đó. Chuẩn hoá
   `trace/‖E[g]‖²` mới là con số để so.

3. **Kiểm warm-up trước khi tin bảng.** Ở 50 xe episode ngắn hơn, nên 40
   episode warm thấy ít bước hơn trên mỗi chỉ số thời gian so với 40 episode ở
   20 xe. Đọc first-10 → last-10 của vòng warm trong `stdout_<seed>_all.txt`.
   Nếu chưa phẳng thì nâng warm rồi chạy lại — nếu không `rtg-tbaseline` lại bị
   đo oan theo hướng tệ hơn thực tế, đúng như lần 20 xe.

4. **So hai bảng.** Cùng biến thể, cùng đơn vị, khác `vehicles`. Bảng 20 xe
   (`results/figures/variance_stats.json`) làm mốc.

**Xong khi:** có bảng 50 xe, có ghi chú warm-up đủ hay chưa, và có câu trả lời
cho: thứ tự phương sai có đổi khi bài khó lên không.

**Đừng làm:** đừng đặt số `rtg-tbaseline` của hai bảng cạnh nhau mà không nói
warm bao nhiêu. Lần trước chính chỗ đó làm nó trông tệ hơn thực tế.

---

## Block D — `t3-hyper`

**Câu hỏi:** người thắng có thắng thật, hay thắng nhờ hyperparameter may mắn.

### Các bước

1. **Chờ `t1-seed` xong.** Không phải vì lịch, vì block này **đọc log** của
   `t1-seed` để biết top-2 là ai. Chạy sớm thì nó ra `DEFERRED`, không ra run
   nào — đúng như thiết kế, và nó in lý do chứ không lặng lẽ ra 0 run.

2. **Xem nó xếp hạng ai trước khi chạy.**
   ```bash
   python experiments/sweep.py --blocks t3-hyper --dry-run
   ```
   Dòng đầu là `t3-hyper ranked t1-seed: <tên> <số>, <tên> <số>, ...`. Nếu
   top-2 rơi vào hai họ khác nhau (một biến thể một-episode + một biến thể
   batch) thì mỗi họ nhận grid riêng — `hyper_by_family` lo việc đó, và bảng
   kết quả **phải** ghi rõ hai họ không cùng một trục.

3. **Chạy.** 30 run (2 biến thể × 3 cấu hình × 5 seed).

4. **Báo cáo theo từng cấu hình** (`sweep_report.py --block t3-hyper` tự tách
   thư mục con theo `cfg_slug`).

5. **Viết kết luận theo dạng "độ nhạy", không phải "người thắng".** Câu cần
   trả lời: đổi γ / λ / lr trong khoảng này thì thứ hạng có đảo không. Đảo =
   kết luận của `t1-seed` phụ thuộc vào lựa chọn hyperparameter, và đó là điều
   phải nói ra.

**Cẩn thận đã ghi trong manifest:** C3 của hai họ **không** cùng nghĩa
(λ=0.99 cho A2C/PPO, γ=0.999 cho rtg-tbaseline). Trình bày như một trục 4 điểm
là trình bày sai.

---

## Thứ tự khởi động (theo phụ thuộc, không theo giờ)

```
t0-pilot  ──✔ xong──┐
                    ├──> t1-seed ──> t3-hyper
                    ├──> t2-difficulty
                    └──> t4-variance
```

`t2` và `t4` không chờ ai. `t3` là block duy nhất thật sự bị chặn.

### Cái gì chạy song song được

| Cặp | Song song? | Vì sao |
|---|---|---|
| `t2` ∥ `t4` | **được** | không đọc log của nhau |
| `t2` ∥ `t1` | **được** | độc lập hoàn toàn |
| `t4` ∥ `t1` | **được** | đo trên policy đóng băng riêng của nó |
| `t3` ∥ `t1` | **không** | `t3` đọc log `t1` để xếp hạng top-2 |
| `t3` ∥ `t2` | **không** (trừ khi đã có top-2) | cùng lý do |
| hai seed trong cùng block | **được** | đây chính là cách `--shard` chia |
| hai mức `vehicles` của `t2` | **được** | thư mục `v30`/`v40`/`v50` khác nhau |

Nên lịch tối ưu về **wall clock** là: `t1` + `t2` + `t4` cùng lúc (nếu đủ core),
rồi `t3` sau khi `t1` xong. Nhưng chúng giành core của nhau — 39 run cùng lúc
trên 6 worker thì mỗi run chậm 6×, tổng công không đổi. Chia core cho ít block
một lúc thì block đầu xong sớm hơn, dùng được cho hình và báo cáo sớm hơn.

**Đề nghị thực tế:** `t1` một mình với **tất cả worker** (vì nó là block headline
và cho 6 trong 8 hình cần vẽ), `t2` + `t4` chen vào sau. Đổi lại `t2`/`t4` xong
muộn hơn, nhưng phần lớn bài nói có dữ liệu sớm hơn.

---

## Kiểm chung cho mọi block

| Kiểm | Ở đâu | Đạt khi |
|---|---|---|
| Số run | `sweep_status.json` → `counts` | `ok` = số run của block, không `failed` / `timeout` |
| Log đầy đủ | `rows` vs `expected_rows` mỗi run | bằng nhau |
| Đúng bài | cột `vehicles` trong CSV | bằng `vehicles` của block |
| Không lẫn | không có `*.partial-*` | không còn file nào |
| Truy nguyên | sidecar `.json` cạnh CSV | có `git_head`, `vehicles`, `status` |
| Tái lập | `git_dirty` trong sidecar | `false` nếu manifest đã commit |
| Máy nào làm | `sweep_status.json` → `machines` | đủ các máy đã tham gia |

---

## Số worker — đo, không đoán

Cùng một lô 8 run `rtg-tbaseline` @ 50 xe, 40 episode, 5,650 bước. Chỉ đổi
song song:

| worker | span | throughput | speedup | hiệu suất |
|---|---|---|---|---|
| 1 (solo) | 311 s / run | 2.36 bước/s | 1.0× | — |
| 4 | 808 s | 6.99 bước/s | **2.96×** | 74% |
| 8 | 649 s | 8.71 bước/s | **3.68×** | 46% |

8 worker **nhanh hơn** 4 worker 1.24×, nhưng mỗi worker chỉ còn 62% năng suất.
Trên máy 10 core / 16 logical: `--workers 6` là điểm hợp lý, `8` khi máy rảnh
hoàn toàn. Vượt số core vật lý thì chậm hơn.

Đừng dùng `--workers 4` rồi nhân 4 để ước giờ — dùng **3.0×** (đuôi lô) tới
**3.7×** (lô đầy).

---

## Chia cho nhiều máy

Xem `docs/multi-machine.md` (viết để đưa thẳng cho teammate). Tóm tắt phần kỹ
thuật nằm trong repo này:

- `--shard I/N` — chia round-robin trên run id đã sắp xếp. Đã kiểm với
  `t1-seed` (64 run): 3 shard → 22/21/21, **0 trùng 0 sót**; `ppo` rải 2 seed
  mỗi máy thay vì dồn một máy.
- `--seeds 0 1 2 3` — chia theo seed, dễ giải thích hơn khi chỉ 2 máy.
- `--machine <tên>` — quyết định tên file log: `sweep_log.<tên>.jsonl`. Hai máy
  → hai file → `git merge` không bao giờ conflict trên một log append-only.
  `--status` đọc **tất cả** các file đó và in `machines :`.

Điều làm việc gộp rẻ: tên CSV đã chứa seed, các run độc lập nhau, và
skip-if-exists đọc từ file chứ không từ sổ của ai. Nên gộp = copy thư mục.

**Không giao cho máy lẻ:** `t3-hyper` (đọc log `t1-seed`, sẽ ra `DEFERRED`).

---

## Nếu có run hỏng

1. `python experiments/sweep.py --status` → đọc `error_hint` của run đó.
2. Đọc `stdout_<seed>_<mode>.txt` trong thư mục của run.
3. Đọc sidecar `.json` → `traceback` đầy đủ.
4. Sửa nguyên nhân, rồi chạy lại **đúng lệnh cũ**.

Cách chạy lại phụ thuộc vào **có checkpoint hay không**, và `sweep.py` tự phân
biệt:

| Trạng thái trên đĩa | Nghĩa | Sweep làm gì |
|---|---|---|
| CSV đủ dòng | xong | skip |
| CSV thiếu + **có `.ckpt`** | bị ngắt (mất điện, reboot, kill) | **resume** từ checkpoint, chạy `--resume` |
| CSV thiếu + **không có `.ckpt`** | chết trước checkpoint đầu, hoặc chết trong lúc ghi checkpoint | đổi tên `*.partial-<stamp>.csv` (kèm `.ckpt` nếu có), chạy lại từ đầu |

Nên một lần mất điện 12 tiếng giữa run **không** mất 12 tiếng: checkpoint mỗi
10 episode (2.5 phút ở 50 xe), mất tối đa 10 episode. Và run resume xong vẫn
so sánh được với các seed anh em, vì nó tiếp tục với **đúng luồng action** mà
run không bị ngắt sẽ có — điều này được test, xem `tests/resume_check.py`.

---

## Checkpoint — cách một run sống sót

`src/checkpoint.py`. Mỗi run ghi `{csv_stem}.ckpt` cạnh CSV sau mỗi
`--checkpoint-every` episode (mặc định 10; batch: 5 update).

Điểm mấu chốt: **không cần lưu trạng thái môi trường.** Mỗi episode được
re-seed từ chỉ số biết trước (`env.reset(seed + epoch)`), nên trạng thái ở đầu
episode k hoàn toàn xác định. Chỉ cần lưu những gì agent mang:

```
model · optimizer (Adam moments) · critic · critic optimizer ·
TimeBaseline (running sum + count) · next_epoch · torch RNG state
```

Thiếu `rng_state` là hỏng: action sampling không re-seed theo episode, nên
resume không có nó sẽ ra **policy đúng nhưng luồng action khác** — log trông
hợp lý, prefix khớp, chỉ các dòng sau resume là khác. Đó là loại bug tệ nhất
để phát hiện, nên `tests/resume_check.py` chứng minh nó khớp **từng dòng**:

```
PASS — a resumed run reproduces the uninterrupted run row for row
```

Test đó chạy hai run: một chạy liền mạch, một bị giết giữa khoảng checkpoint
rồi resume, so CSV. Trùng khít, kể cả mọi action lấy sau điểm resume.

Còn một nửa nữa: CSV có dòng ghi **vượt** checkpoint cuối. Resume từ episode
k phải **cắt** các dòng đó trước, nếu không episode k sẽ bị ghi hai lần.
`checkpoint.truncate_csv` làm việc đó, và test kiểm luôn.

`*.ckpt` nằm trong `.gitignore`: run xong thì file bị xoá, nên cái còn lại là
di vật của run đã chết — có nghĩa trên máy vừa chết, vô nghĩa ở máy khác.