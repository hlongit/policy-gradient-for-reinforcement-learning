# Kế hoạch slide — 20 slide, mỗi slide cần hình gì, dữ liệu từ T nào

Cột **có sẵn** đánh dấu hình đã tồn tại trong `docs/figures/` hoặc
`results/figures/`; nhưng **gần như tất cả đều đo ở 20 xe**, nên phần lớn phải
vẽ lại từ log của T1–T4 ở 50 xe. Một hình vẽ từ log 20 xe không được đứng cạnh
một bảng 50 xe mà không ghi rõ.

Ký hiệu nguồn dữ liệu:

| Ký hiệu | Nghĩa |
|---|---|
| `T1` | 8 biến thể × 8 seed × 304 ep @ 50 xe |
| `T2` | 4 lõi × 4 seed × (30/40/50 xe) × 304 ep |
| `T3` | top-2 × 3 cấu hình × 5 seed @ 50 xe |
| `T4` | bảng phương sai @ 50 xe, 4 seed |
| `OLD` | log 20 xe đã có trong `results/logs/`, `variance_stats.json` |
| `NONE` | không cần dữ liệu chạy, hình vẽ tay / sơ đồ |

---

## Phần A — Đặt vấn đề (slide 1–4)

| # | Thông điệp | Hình cần | Nguồn | Có sẵn |
|---|---|---|---|---|
| 1 | Tiêu đề: một luật cập nhật, tám cách chọn trọng số | — | `NONE` | — |
| 2 | Policy gradient là gì, trong một dòng | Sơ đồ: τ → G → ∇log π → θ | `NONE` | vẽ mới |
| 3 | Vì sao `highway-v0`: 25 số quan sát, 5 nút, 40 bước | Sơ đồ obs 5 xe × 5 đặc trưng + 5 action | `NONE` | vẽ mới |
| 4 | **Đây là so sánh ESTIMATOR, không so sánh thuật toán** | Bảng: cùng ∇J, khác `w_t` | `NONE` | dùng `slide_v2_weights` một phần |

Slide 4 là slide quan trọng nhất của phần A: nó chặn câu hỏi "sao không so với
DQN/SAC". Câu trả lời phải nằm trên slide, không phải trong phần Q&A.

---

## Phần B — Tám biến thể, và cái sai đã sửa (slide 5–8)

| # | Thông điệp | Hình cần | Nguồn | Có sẵn |
|---|---|---|---|---|
| 5 | Tám biến thể, mỗi cái một dòng `w_t` | Bảng 8 dòng | `NONE` | bảng trong guide |
| 6 | **Bug: code cũ ≠ tài liệu.** `G_0` broadcast vs `γ^t·G_t` | Hai panel learning curve: vanilla vs vanilla-doc | `OLD` (20v) + `T1` (50v) | `slide_v2_vanilla_fix` |
| 7 | Chênh 2.6× — và đây là lỗi *trong repo*, không phải lỗi của phương pháp | Cùng hình trên, chú thích số | `T1` | vẽ lại |
| 8 | Bài học: test estimator trước khi tin bất kỳ con số nào | Bảng 4 estimator: `|E g − g*|`, cos, trace(Cov) | `NONE` (test có sẵn) | `variant_sanity.py` output |

Slide 8 nên là **screenshot output của `tests/variant_sanity.py`**, không phải
hình vẽ. Nó cho thấy con số đến từ đâu.

---

## Phần C — Kết quả chính: thứ hạng có ổn định? (slide 9–13)

Đây là phần mà T1 sinh ra để trả lời.

| # | Thông điệp | Hình cần | Nguồn | Có sẵn |
|---|---|---|---|---|
| 9 | Learning curve 8 biến thể @ 50 xe, mean ± 95% CI | 1 hình, 8 đường, dải CI | **`T1`** | `learning_curves` chỉ 20v |
| 10 | Bảng cuối: mean, last-50, steps/ep, sd | Bảng 8 dòng, sort theo mean | **`T1`** | `slide_v2_summary` (20v) |
| 11 | **So sánh cặp theo seed**, không so hai mean | Bảng cặp: diff, w/l/t, p, kèm p nhỏ nhất có thể | **`T1`** | `sweep_report.py` in ra |
| 12 | `ppo` vs `rtg-tbaseline`: chênh có ý nghĩa không | Dot plot 8 seed × 2 biến thể, nối theo seed | **`T1`** | vẽ mới |
| 13 | Batch mua được gì: `vanilla-doc` → `-b8` → `a2c-gae` → `ppo` | 4 cột, cùng tổng episode budget | **`T1`** | `slide_v2_batch` (20v) |

**Slide 12 là chỗ dễ nói sai nhất.** Nếu 8 seed cho p > 0.05 thì câu phải là
"không phân biệt được", không phải "PPO nhỉnh hơn". Dot plot nối theo seed nói
được điều mà bảng mean không nói: nếu 7/8 seed cùng một phía thì hiệu ứng có
thật dù p chưa qua ngưỡng.

---

## Phần D — Robustness (slide 14–16)

Đây là phần T2 và T4 sinh ra để trả lời.

| # | Thông điệp | Hình cần | Nguồn | Có sẵn |
|---|---|---|---|---|
| 14 | Thứ hạng có đổi khi bài khó lên? | Đường mean ± CI theo trục `vehicles_count` (20/30/40/50) | **`T2`** + `OLD` | vẽ mới |
| 15 | Phương sai giảm thật hay chỉ là gradient nhỏ đi? | 2 panel: `trace(Cov)` và `trace/‖E[g]‖²` | **`T4`** + `OLD` | `variance_comparison` (20v) |
| 16 | Adam không thấy scale — nên con số thô đánh lừa | Cùng hình 15, panel phải là cái để đọc | **`T4`** | vẽ mới |

Slide 15–16 là một cặp. Nếu chỉ có panel trái (`trace(Cov)`) thì kết luận sẽ
ngược: nó giảm 60% nhưng phần lớn là do gradient nhỏ đi, và
`rtg-tbaseline` **tệ hơn** vanilla khi chuẩn hoá (1.069 vs 1.000). Đây là lần
duy nhất trong báo cáo một biến thể "tốt" lại thua ở một thước đo — phải nói.

---

## Phần E — Độ nhạy và giới hạn (slide 17–19)

| # | Thông điệp | Hình cần | Nguồn | Có sẵn |
|---|---|---|---|---|
| 17 | Kết luận có phụ thuộc hyperparameter không? | Heatmap γ × λ, hoặc tornado | **`T3`** | vẽ mới |
| 18 | PPO clip kích hoạt bao lâu? (nếu slide này còn chỗ) | `clip_frac` theo epoch | `OLD` (đã đo) | `slide_v2_ppo_clip` |
| 19 | **Điểm yếu, nói trước khi bị hỏi** | Bảng 5 dòng: baseline log cắt, Markov xấp xỉ, đo phương sai trên policy đóng băng, warm-up, seed phân tán | `NONE` | bảng trong guide mục 9 |

Slide 19 không có hình — đó là slide chữ, và nó **phải** có. Một báo cáo không
tự nói điểm yếu sẽ bị hỏi đúng chỗ đó, và lúc đó không chuẩn bị.

---

## Phần F — Kết (slide 20)

| # | Thông điệp | Hình cần | Nguồn |
|---|---|---|---|
| 20 | Bốn dòng: không có đáp án vẫn lấy được gradient · `w_t` chỉ cần không phụ thuộc action · bỏ quá khứ khỏi `w_t` → 8.8 thành 27.9 · nhưng đo phương sai phải chia scale | chữ | `NONE` |

---

## Tổng hợp: hình nào cần vẽ, chờ T nào

| Hình | Slide | Chờ | Ghi chú |
|---|---|---|---|
| `t1_learning_curves.png` | 9 | **T1** | 8 đường + dải 95% CI |
| `t1_summary_table.png` | 10 | **T1** | hoặc bảng LaTeX, không cần hình |
| `t1_paired_tests.png` | 11–12 | **T1** | dot plot nối theo seed + bảng p |
| `t1_batch_split.png` | 13 | **T1** | 4 cột, cùng budget |
| `t2_difficulty_rank.png` | 14 | **T2** | x = vehicles_count |
| `t4_variance_two_panel.png` | 15–16 | **T4** | trace + trace/‖E g‖² |
| `t3_sensitivity.png` | 17 | **T3** | sau cùng |
| `vanilla_fix_50v.png` | 6–7 | **T1** | vẽ lại ở 50 xe |
| `ppo_clip.png` | 18 | `OLD` | dùng lại được |
| sơ đồ (2, 3) | 2–3 | `NONE` | vẽ tay, không cần chạy |
| bảng (4, 5, 8, 19, 20) | — | `NONE` | chữ |

**Tám hình cần vẽ từ dữ liệu mới, bốn trong đó chờ T1** (slide 9–13 chiếm gần
một phần tư bài nói). Nên T1 xong trước thì 60% phần hình làm được ngay, không
cần chờ T2/T3.

**Script đề nghị:** một file `experiments/slide_figures_v3.py` đọc
`results/sweep/t*/v*/` và ghi ra `docs/figures/`, cùng cấu trúc
`slide_figures_v2.py` (mỗi hàm một hình, `--only` để vẽ lẻ khi đang chờ dữ
liệu). Không ghi vào `../Slide/`.

---

## Thứ tự làm hình theo phụ thuộc

```
T1 xong ──┬──> hình 9, 10, 11, 12, 13, 6/7   (6 hình — phần lớn bài nói)
          └──> T3 ──> hình 17
T2 xong ─────> hình 14
T4 xong ─────> hình 15/16
```

Hình 2, 3 (sơ đồ), 4, 5, 8, 19, 20 (bảng) làm được **ngay hôm nay**, không chờ
gì. Nếu muốn có cái gì đó để trình bày trước khi T1 xong, làm bảy thứ đó trước.