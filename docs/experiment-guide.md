# Policy Gradient trên highway-v0 — guide cho người mới

Trang này giải thích toàn bộ thực nghiệm từ số 0, dành cho người chưa từng
đọc code trong repo. Mỗi mục trả lời một câu hỏi, và mỗi hình có phụ đề để dán
thẳng vào slide.

Nếu bạn chỉ có 5 phút, đọc mục **1** và **4**.

---

## 1. Bài toán, trong 30 giây

Xe của bạn chạy trên đường cao tốc nhiều làn. Mỗi bước nó thấy **25 con số**
— vị trí và vận tốc của chính nó cộng bốn xe gần nhất. Nó chọn một trong
**5 hành động**: sang trái, giữ nguyên, sang phải, tăng tốc, giảm tốc. Môi
trường trả về **một số** trong `[0, 1]`.

Chỗ khó nằm ở chữ *một số*. Con số đó không nói hành động nào đúng. Chạy nhanh
được cộng điểm, đâm xe bị trừ, nhưng không có nhãn nào ghi "lẽ ra phải sang
phải". Học có giám sát có đáp án để so; ở đây chỉ có điểm số đến **sau** khi
đã hành động.

Câu hỏi của cả đồ án: **khi chỉ có một con số, làm sao chỉnh được trọng số của
policy?**

| Thành phần | Trong bài này | Trong code |
|---|---|---|
| Trạng thái `s` | 25 số (5 xe × 5 đặc trưng) | `obs.flatten()` |
| Hành động `a` | 5 lựa chọn rời rạc | `action 0..4` |
| Phần thưởng `r` | một số trong `[0,1]` mỗi bước | `reward` |
| Discount `γ` | 0.99 | `GAMMA` |
| Độ dài episode | tối đa 40 bước | `duration` |
| Policy | MLP 25→128→128→5 softmax, **20 485 tham số** | `src/policy.py` |

Vì `r ≤ 1` và episode không quá 40 bước, return tối đa là
`Σ 0.99^k ≈ 33.1` (đã chiết khấu) hoặc `40` (không chiết khấu). Trọng số trong
loss bị chặn trên — không có bùng nổ gradient kiểu phần thưởng vô hạn.

---

## 2. Một luật cập nhật, nhiều cách chọn trọng số

Đây là điều dễ hiểu lầm nhất khi mới học. Tám cái tên trong repo nghe như tám
thuật toán khác nhau. Thực ra **tất cả đều là cùng một công thức**:

```
∇J(θ) = E_τ [ Σ_t  w_t · ∇_θ log π_θ(a_t | s_t) ]
```

Chỉ có `w_t` là khác. Không thêm mạng (trừ critic), không đổi optimizer.

**Vì sao công thức này đúng.** Lấy gradient của `log π(a|s)` theo tham số, đó
là một hướng trong không gian 20 485 chiều làm hành động vừa rồi *dễ xảy ra
hơn*. Nhân hướng đó với điểm nhận được: điểm cao thì đẩy mạnh theo hướng đó,
điểm thấp thì đẩy ngược. Cộng dồn qua các bước.

Chỗ then chốt: **kỳ vọng của `∇log π` theo chính π bằng 0**. Vì
`Σ_a π(a|s) = 1` với mọi `θ`, đạo hàm của hằng số bằng 0. Hệ quả là nếu `w_t`
không phụ thuộc vào hành động `a_t`, ta có thể **trừ bớt bất kỳ thứ gì** khỏi
`w_t` mà không tạo bias. Toàn bộ phần giảm phương sai ở mục 4 và 5 mọc ra từ
đúng một câu này.

---

## 3. Tám biến thể

Danh sách gốc nằm ở `src/variants.py`; không script nào khác tự liệt kê biến
thể.

| Tên | `w_t` | Batch | Critic | Ghi chú |
|---|---|---|---|---|
| `vanilla` | `R(τ)` — một số, broadcast mọi bước | 1 | không | Bản đầu tiên của repo |
| `vanilla-doc` | `γ^t · G_t` | 1 | không | Đúng như `docs/notation.md:51` |
| `rtg` | `G_t` — reward-to-go | 1 | không | Bỏ quá khứ khỏi trọng số |
| `rtg-tbaseline` | `G_t − b_t`, `b_t` từ **episode trước** | 1 | không | Baseline không cần mạng |
| `baseline` | `G_t − V_φ(s_t)` | 1 | có | Log bị cắt — xem mục 6 |
| `vanilla-doc-b8` | `γ^t · G_t`, trung bình 8 episode | 8 | không | **Đối chứng**, không phải đóng góp |
| `a2c-gae` | `Â_t` từ GAE(λ=0.95) | 8 | có | Critic học trên chính batch đó |
| `ppo` | clipped surrogate trên `Â_t`, 4 epoch | 8 | có | Cần batch **hai lần**: ratio và clip |

### Vì sao có cả `vanilla` và `vanilla-doc`

`docs/notation.md:51` viết công thức với `γ^t · G_t`. Nhưng code đầu tiên của
repo nhân mọi bước với **một scalar `G_0`**, không có `γ^t` theo bước. Đó là
hai estimator khác nhau, và bản trong code là bản **yếu hơn**.

Hình dưới cho thấy khoảng cách: cùng vòng lặp, cùng mạng, cùng seed, cùng
learning rate, chỉ đổi trọng số.

![vanilla vs vanilla-doc](./figures/slide_v2_vanilla_fix.png)

> **Phụ đề:** Trái — trọng số đã ship là scalar `R(τ)` broadcast cho mọi bước;
> trọng số trong tài liệu là `γ^t·G_t`, chấm từng bước bằng return riêng của
> nó. Phải — không đổi vòng lặp, mạng, learning rate hay seed, chỉ đổi trọng
> số, và kết quả gấp 2.6 lần.

### Vì sao `vanilla-doc-b8` là đối chứng

Nó là `vanilla-doc` với 8 episode gộp vào một update, **không gì khác**. Mục
đích duy nhất: tách hai hiệu ứng mà một phép so sánh ngây thơ sẽ trộn lẫn.

```
vanilla-doc  →  vanilla-doc-b8     =  batch mua được gì
vanilla-doc-b8 → ppo / a2c-gae     =  phần còn lại của thuật toán mua được gì
```

Không có nó, câu "PPO tốt hơn vanilla" đang ghi công cho thuật toán trong khi
một phần công lao thuộc về batch.

---

## 4. Kết quả

Return trung bình trên 50 episode cuối, trung bình 3 seed:

![tổng hợp tám biến thể](./figures/slide_v2_summary.png)

> **Phụ đề:** Thanh lỗi = ±1 std trên 3 seed. `RTG + learned critic` không hiện:
> log của nó bị cắt (157 / 30 / 30 episode so với 300 của mọi run khác) nên số
> không so được. Các run log theo *update* được lấy trung bình 5 update cuối ≈
> 40 episode, đủ gần 50 để đọc cạnh nhau.

| Biến thể | Seed 0 | Seed 1 | Seed 2 | Trung bình | 50 ep cuối |
|---|---|---|---|---|---|
| `vanilla` | 8.40 | 8.36 | 9.66 | 8.81 | **8.8** |
| `vanilla-doc-b8` | 9.66 | 9.90 | 11.13 | 10.23 | **9.8** |
| `rtg` | 22.06 | 11.18 | 17.45 | 16.90 | **21.3** |
| `vanilla-doc` | 20.39 | 12.57 | 21.87 | 18.28 | **23.2** |
| `a2c-gae` | 19.39 | 15.89 | 17.04 | 17.44 | **25.0** |
| `rtg-tbaseline` | 25.72 | 23.99 | 25.45 | 25.05 | **27.9** |
| `ppo` | 25.28 | 24.48 | 25.16 | 24.97 | **28.5** |

![bốn trọng số, một vòng lặp](./figures/slide_v2_weights.png)

> **Phụ đề:** Mọi đường dùng đúng cùng vòng lặp và optimizer. Thứ duy nhất đổi
> là cái nhân với `∇log π`. Khoảng cách giữa đường trên cùng và dưới cùng vì
> thế quy được về đúng một biến: trọng số.

### Bốn điều đáng đọc từ bảng

1. **Weight quyết định gần hết.** Từ `vanilla` (8.8) lên `rtg-tbaseline` (27.9)
   là 3.2 lần, mà không thêm một network nào. Chỉ đổi công thức trọng số.
2. **Bỏ quá khứ khỏi trọng số là bước nhảy lớn nhất.** `vanilla` → `rtg` gần
   gấp đôi. Lý do ở mục 2: phần quá khứ chỉ đóng góp nhiễu.
3. **Batch một mình gần như không giúp gì.** `vanilla-doc` (23.2) → `vanilla-doc-b8`
   (9.8) còn *tệ hơn*. Nhưng `a2c-gae` và `ppo` — cùng batch 8 — lên 25 và 28.5.
   Vậy công lao thuộc về critic và clipping, không phải batch.
4. **Không phải seed nào cũng học.** `vanilla-doc` seed 1 đứng ở 12.57 trong
   khi seed 0 và 2 lên 20–22. `rtg` seed 1 cũng vậy (11.18). Với 3 seed, đây
   là giới hạn thật của kết luận, không phải chi tiết vụn.

![batch mua được gì](./figures/slide_v2_batch.png)

> **Phụ đề:** Đường đối chứng (tím nhạt) là **cùng** estimator với `vanilla-doc`
> nhưng gộp 8 episode mỗi update. Nó đứng ở ~10. A2C lên ~25, PPO ~28 — nên
> phần thắng không đến từ batch mà từ critic, advantage estimate và clip.

---

## 5. Return và số bước là cùng một biến

Đây là điều dễ bỏ sót nhất khi đọc bảng kết quả, và nó làm hỏng nhiều kết luận
nếu không biết.

![return và step length](./figures/slide_v2_steps.png)

> **Phụ đề:** Trên highway-v0 phần thưởng là theo bước, nên episode chết ở bước
> 11 không thể vượt ~12 điểm. Return và thời gian sống gần như cộng tuyến —
> chỉ trích return làm một cải thiện trông thành hai.

Tương quan giữa return và số bước, đo trên cả 12 run:

| Biến thể | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `vanilla` | 0.9919 | 0.9895 | 0.9934 |
| `vanilla-doc` | 0.9969 | 0.9948 | 0.9924 |
| `rtg` | 0.9950 | 0.9944 | 0.9949 |
| `rtg-tbaseline` | 0.9880 | 0.9937 | 0.9905 |

Hệ số tương quan 0.988–0.997. Nói cách khác: **"return cao hơn" và "sống lâu
hơn" là cùng một câu.** Khi trình bày, đừng đếm chúng như hai thành tựu riêng —
và nếu chỉ được chọn một hình, chọn hình step length, vì nó khó bị hiểu sai hơn.

---

## 6. Đo phương sai — và một cái bẫy

Câu hỏi tự nhiên: các biến thể học tốt hơn **vì** chúng ít nhiễu hơn?

Để trả lời phải đo trực tiếp. Cách làm trong `experiments/measure_variance.py`:
đóng băng một policy sau 40 episode, lấy 400 trajectory từ đúng policy đó, rồi
với mỗi trajectory tính gradient cho **mọi** biến thể. Cùng một batch cho tất
cả, nên khác biệt chỉ có thể đến từ trọng số.

Kết quả đo được:

| Biến thể | `trace(Cov)` | So với vanilla | `mean ‖g‖` | **Chuẩn hoá theo scale** |
|---|---|---|---|---|
| `vanilla` | 19.34 | 1.00 | 3.842 | **1.000** |
| `vanilla-doc` | 6.87 | 0.36 | 2.353 | **0.947** |
| `rtg` | 7.67 | 0.40 | 2.458 | **0.969** |
| `rtg-tbaseline` | 16.41 | 0.85 | 3.423 | **1.069** |
| `baseline` | 12.03 | 0.62 | 2.933 | **1.068** |

Đọc cột cuối: sau khi chia cho bình phương độ lớn gradient, **gần như mọi
biến thể đều bằng 1.0**. Nói cách khác, phần lớn "giảm 60% phương sai" thực
chất là *gradient nhỏ đi*. Adam chia cho căn bậc hai moment bậc hai, nên nó
gần như không thấy việc thu nhỏ đó.

Đây là bài học đáng giá nhất của cả đồ án: **muốn nói "ít nhiễu hơn" thì phải
dùng đại lượng bất biến với scale.** `trace(Cov)` thô thì không.

Hai ngoại lệ đáng chú ý, và cả hai đều là hạn chế của phép đo chứ không phải
tính chất của thuật toán:

- `vanilla-doc` thực sự tốt hơn (0.947) — nhỏ nhưng nhất quán với việc nó bỏ
  được các số hạng có kỳ vọng 0.
- `rtg-tbaseline` đo ra **tệ hơn** vanilla (1.069), ngược với kết quả training.
  Lý do: phép đo offline chỉ warm baseline trên 200 trajectory, nên `b_t` bị
  ước lượng rất kém. Trong training thật nó được cập nhật qua 300 episode.
  Đây là chỗ phép đo không nắm được thuật toán, và nên nói ra thay vì giấu.

---

## 7. PPO: kiểm tra rằng clip thực sự hoạt động

Đây là lỗi kinh điển khi tự viết PPO, và nó không để lại dấu vết nào.

Với **một** epoch trên mỗi batch, tỉ số `π_new / π_old` đúng bằng 1, nên
`min(unclipped, clipped)` luôn chọn số hạng chưa clip, và PPO thoái hoá thành
A2C. Không có lỗi nào được ném ra. Loss vẫn giảm. Đường cong vẫn đẹp.

![PPO clip fraction](./figures/slide_v2_ppo_clip.png)

> **Phụ đề:** Với một epoch mỗi batch, tỉ số `π_new/π_old` đúng bằng 1 và clip
> không bao giờ kích hoạt — PPO khi đó giống A2C y hệt. Hình này là bằng chứng
> implementation **không** ở trạng thái đó: chốt an toàn có kích hoạt, chỉ hiếm.

Con số đo được: trung bình **43% update không clip gì cả**, đỉnh cao nhất là
24% số mẫu bị clip trong một update. Vậy clip hoạt động, nhưng là biên chứ
không phải cơ chế chính.

`tests/ppo_clip_check.py` kiểm tra hai điều bằng máy:

- Một epoch PPO phải ra **đúng** cùng tham số như một bước A2C (`max|Δθ| = 0`).
- Ở learning rate lớn (`0.15`), clip fraction phải > 0 ở epoch thứ hai trở đi.

---

## 8. Ba bẫy code

### Bẫy 1 — thiếu `.squeeze(-1)` làm mọi thứ trông đúng

`log_prob` từ `Categorical` trả shape `(1,)`. Stack nhiều cái thành `(T, 1)`.
Nhân với trọng số `(T,)` thì PyTorch broadcast thành `(T, T)` — loss âm thầm
trở thành tích của hai tổng, không còn là tổng có trọng số.

Hậu quả: gradient của mọi biến thể cùng một hướng (cosine 1.000000), và
`trace(Cov)` tỉ lệ với `‖E[g]‖²`. Kết quả *trông như* giảm phương sai nhưng
thực chất chỉ là đổi scale. Không lỗi, không NaN, loss vẫn giảm.

Phòng ngừa: `tests/estimator_sanity.py` và `tests/variant_sanity.py` kiểm tra
trên bài toán nhỏ có đáp án biết trước.

### Bẫy 2 — `trace(Cov)` không ước lượng được ở 20 nghìn chiều

Policy có ~20 485 tham số nhưng chỉ có vài trăm trajectory. Ma trận hiệp
phương sai 20k × 20k ước lượng từ `n` mẫu có rank tối đa `n−1`, nên trace của
nó bị chặn dưới một cách âm thầm và không hội tụ.

Cách sửa: chiếu lên `K` hướng ngẫu nhiên **độc lập với dữ liệu**. Với vector
đơn vị `u`, `E[Var(u·ĝ)] = trace(Cov)/d`, nên trung bình `K` hướng cho ước
lượng phương sai trung bình mỗi chiều. Dùng `K = 64`.

### Bẫy 3 — render làm đổi episode

`env.render()` tiêu thụ RNG. Cùng seed 1000, episode chạy 19 bước khi không
render và 23 bước khi có. Vì thế đánh giá phải chạy trên env **không render**:
một phiên bản trước đây đánh giá trên chính env đang render và báo "crash
10/10" cho một policy mà khi đo đúng là 0/10.

---

## 9. Điểm yếu — nói trước khi bị hỏi

| Điểm yếu | Thực tế | Ảnh hưởng |
|---|---|---|
| Số seed | 3 seed mỗi biến thể | Đủ thấy khoảng cách, chưa đủ cho khoảng tin cậy chặt |
| Mật độ xe | 20 thay vì 50 | Bài dễ hơn mặc định, số không so được với chuẩn nào |
| Log `baseline` | 157 / 30 / 30 episode | **Không dùng để kết luận baseline tốt hay xấu** |
| Tính Markov | chỉ giữ 5 xe (25 số) | Xấp xỉ — xe ngoài tầm nhìn vẫn ảnh hưởng thật |
| Đo phương sai | tại một policy đóng băng | Không giải thích trọn khác biệt suốt 300 episode |
| Baseline offline | warm trên 200 trajectory | `rtg-tbaseline` bị đo sai theo hướng tệ hơn thực tế |
| Seed phân tán | `vanilla-doc` seed 1 = 12.6 | 2/3 seed học tốt; đây là giới hạn, không phải may mắn |

**Không** nên dùng `baseline` (learned critic) trong bất kỳ bảng so sánh nào
với các biến thể khác: log của nó ngắn hơn một bậc.

Về ba log `baseline` bị cắt: đã kiểm tra và **không có dấu hiệu crash**. Episode
cuối của cả ba đều chạy đủ (seed 0 dừng ở episode 156, 40 bước, return 29.36;
seed 1 dừng ở episode 29, 11 bước; seed 2 dừng ở episode 29, 40 bước). Nghĩa là
tiến trình bị dừng giữa chừng chứ không chết vì lỗi, và đó là lý do không seed
nào có log 300 episode đầy đủ để so. Ba log này giữ nguyên, không chạy lại:
chạy lại sẽ cho ra số khác (RNG), và cái đang thiếu là *một biến thể không cần
đến trong kết luận*, không phải dữ liệu của một phát hiện.

---

## 10. Chạy lại, theo đúng thứ tự

```powershell
# 0. Windows: torch và highway-env cùng ship OpenMP -> phải set biến này
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Môi trường Python đúng là conda env "ml_env" (không phải python mặc định)
conda run -n ml_env python experiments/train_reinforce.py --mode rtg --seed 0 --epochs 300
```

```bash
# 1. Kiểm tra estimator TRƯỚC khi tin bất kỳ con số nào
python tests/variant_sanity.py        # bốn trọng số đều unbiased
python tests/ppo_clip_check.py        # clip sống; 1 epoch PPO == 1 bước A2C
python tests/baseline_bias_check.py --n 120

# 2. Các biến thể một-episode-một-update
python experiments/run_batch.py --seeds 0 1 2 --modes vanilla-doc rtg-tbaseline --epochs 300

# 3. Các biến thể batch
python experiments/train_batch.py --mode vanilla-doc-b8 --seed 0 --episodes 300
python experiments/train_batch.py --mode a2c-gae     --seed 0 --episodes 300
python experiments/train_batch.py --mode ppo         --seed 0 --episodes 300

# 4. Hình phân tích
python experiments/plot_results.py     # theo episode
python experiments/plot_batch.py       # theo update

# 5. Hình cho slide
python experiments/slide_figures_v2.py
```

> **Đừng chạy 30 episode rồi kết luận.** REINFORCE cần khoảng 130–150 lần cập
> nhật mới bắt đầu nhúc nhích. Ở 30 episode mọi biến thể đều phẳng và phép so
> sánh vô nghĩa.

`train_reinforce.py` **từ chối ghi đè** log đã có. Nó mở file bằng mode `"w"`,
nên một lần chạy `--epochs 30` để kiểm tra từng xoá sạch log 300 episode. Phải
truyền `--overwrite` nếu thật sự muốn thay.

Thời gian đã đo: **~1.0 s/episode** khi chạy một mình, **~11.5 s/episode** khi
chạy song song **không pin thread** — con số thứ hai không phải "chậm vì máy
yếu" mà là các worker giành nhau thread pool của BLAS. Pin `OMP_NUM_THREADS=1`
+ `MKL_NUM_THREADS=1` (sweep làm sẵn) thì N worker tốn khoảng N×, không phải
N×11.

---

## 10b. Chạy cả ma trận một lần — `sweep.py`

Khi cần nhiều biến thể × nhiều seed × nhiều độ khó, chạy tay từng lệnh có ba
cách hỏng, và `experiments/sweep.py` sinh ra để chặn cả ba.

```bash
python experiments/sweep.py --dry-run                  # in lệnh, không chạy gì
python experiments/sweep.py --blocks t0-pilot          # một block
python experiments/sweep.py --workers 4                # cả ma trận mặc định
python experiments/sweep.py --limit 2                  # smoke test 2 run
python experiments/sweep.py --status                   # sổ trạng thái
```

### Ba cách hỏng nó chặn

| Hỏng | Chặn bằng |
|---|---|
| Crash lúc 3h sáng xoá sạch đêm | Mỗi run một subprocess, stdout ra file riêng, kết quả append vào `sweep_log.<máy>.jsonl` **ngay khi run xong** |
| Run đã xong bị làm lại, hoặc log tốt bị ghi đè | Skip khi CSV đủ số dòng; CSV **thiếu** dòng → run đó coi là crash, log cũ được **đổi tên** `*.partial-<stamp>.csv` chứ không xoá, rồi chạy lại vào file sạch. `--overwrite` không bao giờ bật |
| Không biết sau này đã chạy cái gì | `sweep_log.<máy>.jsonl` (append-only, sống sót crash, **mỗi máy một file**), `sweep_status.json` (snapshot đọc được), và mỗi run một **sidecar JSON** cạnh CSV |

### Chạy trên nhiều máy

```bash
python experiments/sweep.py --blocks t1-seed --shard 1/3 --machine an --workers 6
```

`--shard I/N` chia round-robin trên run id đã sắp xếp (không chia khúc liền —
chia khúc sẽ dồn cả `ppo` cho một máy). `--machine` quyết định tên file log, nên
hai máy ghi hai file và `git merge` không conflict. Gộp = copy thư mục, vì tên
CSV đã chứa seed và các run độc lập nhau. Chi tiết cho người nhận việc:
`docs/multi-machine.md`.

### Số worker — đo được

Cùng 8 run, 5,650 bước: 4 worker → **2.96×**, 8 worker → **3.68×** (hiệu suất
74% và 46%). 8 nhanh hơn 4 khoảng 1.24×, không phải 2×. Trên 10 core vật lý
thì `--workers 6` là hợp lý.

### Sidecar — `src/runmeta.py`

Mỗi run ghi `{csv_stem}.json` cạnh CSV, trong khối `finally` nên **crash cũng
có bản ghi**:

```json
{
  "status": "failed",
  "variant": "ppo", "seed": 96, "vehicles": 20,
  "epochs": 304, "gamma": 0.99, "lam": 0.95, "ppo_epochs": 0,
  "row_count": 0, "wall_seconds": 36.5,
  "traceback": "Traceback (most recent call last): ...  ZeroDivisionError: ...",
  "environment": {
    "git_head": "583ca16d0c1b...", "git_dirty": true,
    "python": "3.12.13", "torch": "2.14.1+cpu", "numpy": "2.5.0",
    "env": {"KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1"}
  }
}
```

Bản ghi của run **thất bại** có giá trị hơn bản ghi của run thành công: nó nói
run đó là gì và chết vì đâu. `git_dirty` được ghi chứ không bị từ chối — trong
lúc sweep, manifest thường còn chưa commit, và từ chối sẽ làm bản ghi không
sinh ra được đúng lúc cần nhất.

### `vehicles` là cột, không phải thư mục

`vehicles_count` đổi **bài toán**, không chỉ đổi tốc độ. 20 xe và 50 xe là hai
task khác nhau. Nên:

- `train_reinforce.py`/`train_batch.py` nhận `--vehicles`;
- mọi CSV có cột `vehicles`, mọi log batch có thêm cột `episodes` (số episode
  **đã lấy mẫu**, không phải số xin: 300 xin ở batch 8 ra 37 update = 296);
- `src/envs.py` giữ định nghĩa duy nhất (trước đó sáu script mỗi nơi một bản);
- `stack_runs` **raise** nếu các seed khác `vehicles` — gộp 20 xe với 50 xe rồi
  lấy trung bình cho ra một số không mô tả cái nào, mà trên hình trông hoàn
  toàn bình thường.

Hệ quả lên plot: `plot_results.py` và `plot_batch.py` nhận `--logdir`, nên đọc
thẳng được log của sweep mà không phải copy về `results/logs/`.

### Manifest — `experiments/sweep_manifest.json`

```json
{
  "default_blocks": ["t0-pilot"],
  "blocks": [
    {"name": "t1-seed", "trainer": "auto",
     "variants": ["vanilla", "...", "ppo"],
     "seeds": [0,1,2,3,4,5,6,7], "vehicles": 50, "epochs": 304}
  ]
}
```

- `trainer: "auto"` chọn trainer **theo biến thể** — block trộn `rtg-tbaseline`
  với `ppo` là chuyện có thật, và ép một trainer cho cả block thì block đó
  không viết ra được.
- `vehicles` nhận int hoặc **list** (block độ khó chạy 30/40/50).
- `hyper_by_family` thay cho một grid chung: `lam` là λ của GAE cho
  `a2c-gae`/`ppo` và **không có nghĩa gì** với `rtg-tbaseline`, mà trục thứ ba
  tự nhiên của nó là γ. Grid chung sẽ tạo ra bảng có cột vô nghĩa.
- `variants_from` để block xếp hạng đọc log của block trước; thiếu log thì
  block đó **DEFERRED** và in lý do, không lặng lẽ ra 0 run (0 run trông y hệt
  block chưa hề được viết).

**Phụ thuộc thật:** chỉ `t3-hyper` chờ `t1-seed`. `t2-difficulty` và
`t4-variance` độc lập → khởi động cùng lúc được. `t0-pilot` phải trước, vì nó
trả lời 50 xe cần bao nhiêu episode.

### Kết quả `t0-pilot` — 50 xe có còn tín hiệu không

Đã chạy: `rtg-tbaseline`, seed 0, 40 episode, 50 xe.

| | first-10 | last-10 | last-20 |
|---|---|---|---|
| return | 12.51 | **18.48** | 15.82 |
| steps | 16.4 | **24.6** | 21.1 |

- Return **tăng**, không sụp: 18% episode chạm trần 40 bước, return cao nhất
  31.42 (trần lý thuyết 40 bước là 33.1). Nên **không có floor effect** — 50 xe
  vẫn còn headroom để các biến thể khác nhau.
- `corr(return, steps) = 0.996` — giữ nguyên quan hệ đã thấy ở 20 xe. Return
  không phải một biến mới, nó vẫn là "sống được bao lâu".
- **Thời gian đo được: 310.8 s cho 40 episode / 735 bước = 423 ms mỗi bước**
  ở 50 xe, một process, không tranh thread. Ngân sách compute tính từ **ms mỗi
  bước**, không từ s/episode: episode dài ngắn khác nhau giữa các biến thể và
  giữa các giai đoạn học, nên s/episode không phải hằng số.
- So sánh để thấy vì sao: 20 xe là 155 ms/bước, 50 xe là 423 ms/bước — chi phí
  tỉ lệ với `vehicles_count`, nên block độ khó 30/40 xe rẻ hơn 50 xe mỗi bước.
- 40 episode **không đủ** để nói curve đã phẳng. Nó đủ để nói 50 xe không sụp.
  Số episode cuối cùng (300 hay nhiều hơn) do chính run `t1-seed` trả lời, và
  `sweep.py` không tự đổi `epochs` hộ.

Lưu ý: log của pilot nằm ở `results/sweep/t0-pilot/v50/base/`, có cột
`vehicles=50`, nên không thể bị lẫn với log 20 xe trong `results/logs/`.

### Chỗ tôi đã suy sai một lần — ghi lại để khỏi lặp

Lần đầu tôi so `pilot` (7.77 s/ep, 18.4 bước) với `t1-seed` (7.75 s/ep, 11.2
bước) và kết luận "phần lớn chi phí là hằng số theo episode, không theo bước".
Sai. Hai run đó chạy **khác số worker** (1 và 2). Quy về cùng 1 worker:

```
pilot    18.4 bước × 423 ms = 7.78 s/ep
t1-seed  11.2 bước × 423 ms = 4.74 s/ep   (không phải 7.75)
```

Mô hình đúng là **chi phí ≈ bước × 423 ms**, không có hằng số episode lớn.
Bài học: `s/episode` chỉ so được khi cùng số worker và cùng độ dài episode.

---

## 10c. Đọc kết quả sweep — `sweep_report.py`

```bash
python experiments/sweep_report.py --block t1-seed --vehicles 50 --tail 50 \
    --json results/sweep/t1-seed/report.json
```

Cho ra mean ± 95% CI theo seed, sd, min/max, **và** bảng so sánh cặp.

### Vì sao so sánh cặp, và vì sao là sign test

Cùng một seed, hai biến thể chia nhau khởi tạo và luồng action (cả hai trainer
re-seed sau khi dựng mạng đúng vì lý do này). Nên phép so sánh trung thực là
**theo cặp**: mỗi seed lấy hiệu, rồi hỏi các hiệu có một phía không. Lấy trung
bình từng biến thể rồi so hai trung bình là ném bỏ cặp đó và thổi phồng nhiễu.

Sign test chứ không t-test vì nó không giả định phân bố, và vì với n seed thì
độ phân giải đọc được ngay:

| n seed | p hai phía nhỏ nhất có thể |
|---|---|
| 4 | 0.125 |
| 5 | 0.0625 |
| **8** | **0.0078** |

Nghĩa là với 4 seed, **không kết quả nào** gọi được là có ý nghĩa, dù hiệu ứng
lớn cỡ nào — script in thẳng dòng đó thay vì in một p-value trông có vẻ nghiêm
túc.

Bảng còn in `w/l/t` (thắng/hoà/thua) chứ không chỉ `1-3`, vì "1-3" đọc như bốn
lần thua trong khi thật ra có thể là 1 thắng, 1 hoà, 2 thua.

**Script không in "biến thể tốt nhất".** Nó in hiệu và độ bất định; cái nào
đáng kể là phán đoán về điều báo cáo đang muốn nói, và một script tự in người
thắng là đã lặng lẽ làm phán đoán đó.

---

## 11. Bản đồ file

```
src/
  variants.py     ← danh sách biến thể, nguồn sự thật duy nhất
  envs.py         ← env_config(vehicles); vehicles_count là bài toán, không phải tốc độ
  weights.py      ← các hàm w_t, dùng chung bởi training và đo phương sai
  returns.py      ← total_trajectory_return, reward_to_go
  policy.py       ← MLP 25→128→128→5 softmax + Categorical
  critic.py       ← V_φ(s), MLP 25→128→128→1
  logs.py         ← đọc hai định dạng log thành một shape; chặn gộp khác độ khó
  runmeta.py      ← sidecar JSON mỗi run: git, môi trường, traceback

experiments/
  train_reinforce.py  ← một episode / update
  train_batch.py      ← một batch / update (A2C, PPO, đối chứng)
  run_batch.py        ← chạy nhiều seed × nhiều biến thể (ma trận nhỏ)
  sweep.py            ← ma trận lớn: skip-if-done, log append-only, sidecar
  sweep_manifest.json ← khai báo các block của ma trận
  sweep_report.py     ← mean ± CI, so sánh cặp, sign test
  measure_variance.py ← phương sai gradient trên policy đóng băng
  baseline_quality.py ← chất lượng baseline (fit / eval tách rời)
  plot_results.py     ← hình theo episode (--logdir đọc được log sweep)
  plot_batch.py       ← hình theo update
  slide_figures_v2.py ← sáu hình cho slide

tests/
  variant_sanity.py       ← bốn trọng số unbiased trên bài có đáp án
  estimator_sanity.py     ← ba biến thể gốc, độc lập với src/weights
  ppo_clip_check.py       ← clip sống; 1 epoch PPO == 1 bước A2C
  baseline_bias_check.py  ← phép so sánh cặp: baseline có dịch E[g] không
  grad_check.py           ← sai phân hữu hạn (float64)
```

---

## Tóm lại bằng bốn dòng

```
Không có đáp án        →  vẫn lấy được gradient của kỳ vọng điểm số
w_t chỉ cần không phụ thuộc hành động  →  trừ bớt bao nhiêu cũng không bias
Bỏ quá khứ khỏi w_t    →  8.8 thành 27.9 trong 300 episode
Nhưng đo phương sai phải chia cho scale  →  nếu không sẽ tự lừa mình
```