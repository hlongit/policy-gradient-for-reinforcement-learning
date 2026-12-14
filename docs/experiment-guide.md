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

> **Đọc mục 10d trước nếu bạn đang làm báo cáo.** Phép đo dưới đây chạy ở **20
> xe, 3 seed** và là phép đo đầu tiên. Ma trận đầy đủ (50 xe, 8 seed, 112 run) ở
> **mục 10d** là bảng nên trich dẫn. Giữ mục này lại vì nó cho thấy kết luận đã
> đổi thế nào khi tăng số seed, và vì hình ở đây vẫn dùng được cho phần "trước và
> sau".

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

> **Số ở mục này đo ở 20 xe, 400 trajectory.** Bản 50 xe, 500 trajectory, 4 seed
> nằm ở **mục 10f**, và kết luận thì giống hệt: cột thô giảm mạnh, cột chuẩn hoá
> theo scale gần như đứng yên. Đọc mục 10f để lấy số trich dẫn; đọc mục này để
> hiểu tại sao phép đo phải chuẩn hoá.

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
| Số seed | **8 seed** cho `t1-seed`, 4 cho `t2`/`t4` | `t1` đủ (p nhỏ nhất 0.0078); `t2` không thể tuyên bố ý nghĩa (p nhỏ nhất 0.125) |
| Mật độ xe | **50 xe** cho `t1`/`t4`, 30/40/50 cho `t2` | Khớp mặc định env, so được với chuẩn |
| Log `baseline` | **đủ 304/304 ở ma trận 50 xe** (bản cũ 157 / 30 / 30 là log cụt, đã bỏ) | Bản mới dùng được; bản cũ thì không |
| Tính Markov | chỉ giữ 5 xe (25 số) | Xấp xỉ — xe ngoài tầm nhìn vẫn ảnh hưởng thật |
| Đo phương sai | tại một policy đóng băng sau 40 episode | Không giải thích trọn khác biệt suốt 304 episode |
| Baseline offline | warm trên 250 trajectory (fit/eval tách đôi) | `rtg-tbaseline` có thể bị đo tệ hơn thực tế |
| Seed phân tán | `vanilla-doc` sd 7.13, `rtg` sd 5.58 | 2 chế độ (học tốt / kẹt); mean che mất, phải đọc min–max |
| `t3-hyper` | **bỏ** | Không có câu trả lời cho "winner có thật không"; xem mục 10d |

**Không** nên dùng `baseline` của bản đo 20 xe (learned critic) trong bất kỳ bảng
so sánh nào với các biến thể khác: log của nó ngắn hơn một bậc. Bản 50 xe ở mục
10d thì dùng được, vì cả 8 seed đều đủ 304 episode.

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

## 10d. Ma trận đầy đủ: 50 xe, 8 seed — và bốn kết luận

Mục 4 và mục 6 ở trên đo ở **20 xe, 3 seed**. Đó là phép đo đầu tiên và nó vẫn
đúng, nhưng nó không phải bài toán mặc định của `highway-v0`. Mục này là ma trận
đầy đủ: **50 xe** (mặc định của env), **8 seed**, và mỗi run chạy **304
episode**. Tổng cộng **112 run**, chạy trên hai máy.

Đây là bảng nên dùng để báo cáo. Mục 4 giữ lại làm lịch sử của phép đo đầu tiên.

> **Kết luận một dòng:** bốn biến thể dẫn đầu (`baseline`, `ppo`,
> `rtg-tbaseline`, `a2c-gae`) **không phân biệt được ở 50 xe**, vì cả bốn đều
> chạm trần 40 bước của episode. Bài toán đã bão hoà, và muốn phân biệt chúng
> thì phải tăng độ khó chứ không phải chạy thêm seed.

### Ma trận gồm những gì

| Block | Số run | Nội dung | Trả lời câu hỏi |
|---|---|---|---|
| `t1-seed` | 64 | 8 biến thể × 8 seed × 304 ep @ 50 xe | Xếp hạng có ổn định không? |
| `t2-difficulty` | 48 | 4 biến thể × 4 seed × (30/40/50 xe) | Kết luận có bền theo độ khó? |
| `t4-variance` | 4 | 4 seed × 500 trajectory @ 50 xe | Biến thể thắng có ít nhiễu hơn? |
| `t3-hyper` | 0 | **bỏ** | Xem lý do bên dưới |

`t3-hyper` bị bỏ có lý do và nên nói ra thay vì giấu: nó được thiết kế để quét
gamma/lambda quanh **hai biến thể dẫn đầu**, với giả định rằng có một người
thắng rõ ràng. Nhưng dữ liệu `t1-seed` cho thấy **bốn** biến thể đầu không tách
được nhau (chênh 0.14–1.09 điểm, p = 0.07–0.73). Quét hyperparameter quanh một
khoảng cách nhỏ hơn nhiễu của chính nó thì không trả lời được câu hỏi nào, mà vẫn
tốn 26 giờ. Bỏ là quyết định dựa trên dữ liệu, không phải bỏ cho nhanh.

### Kết quả `t1-seed`: 8 biến thể, 50 xe

![xếp hạng tám biến thể ở 50 xe](./figures/sweep_v50_ranking.png)

> **Phụ đề:** Return trung bình 50 episode cuối, thanh lỗi = ±1 sd trên 8 seed.
> Cùng một vòng lặp, cùng optimizer, cùng 304 episode. Thứ duy nhất đổi là trọng
> số `w_t` nhân với `∇log π`.

| Biến thể | Trung bình | ± 95% CI | sd | min | max |
|---|---|---|---|---|---|
| `baseline` | **27.80** | 0.28 | 0.33 | 27.00 | 27.98 |
| `ppo` | **27.59** | 0.50 | 0.60 | 26.60 | 28.50 |
| `rtg-tbaseline` | **27.45** | 0.85 | 1.01 | 25.01 | 27.99 |
| `a2c-gae` | **26.71** | 0.94 | 1.13 | 25.17 | 28.50 |
| `rtg` | 23.46 | 4.67 | 5.58 | 13.23 | 27.91 |
| `vanilla-doc` | 19.21 | 5.96 | 7.13 | 10.36 | 27.69 |
| `vanilla-doc-b8` | 15.17 | 4.07 | 4.86 | 8.39 | 22.18 |
| `vanilla` | 9.33 | 2.08 | 2.48 | 7.01 | 13.85 |

> **Đính chính.** Bản đầu của mục này ghi `ppo` 24.95, `a2c-gae` 18.98 và
> `vanilla-doc-b8` 12.55, và kết luận rằng tám biến thể tạo thành "bốn tầng".
> Sai. Ba biến thể đó thuộc nhóm batch, CSV của chúng ghi **một dòng mỗi update,
> mỗi dòng là trung bình 8 episode** (38 dòng cho 304 episode). Đoạn code lấy
> `rows[-50:]` vì thế lấy **toàn bộ 304 episode** cho ba biến thể đó, trong khi
> các biến thể reinforce chỉ lấy 50 episode cuối. Sửa lại thì ba số tăng lên
> 27.59 / 26.71 / 15.17, và toàn bộ kết luận phải viết lại. Bảng trên là bản đã
> sửa.

So sánh cặp (cùng seed hai bên, sign test chính xác, n = 8 nên p nhỏ nhất đạt
được là 0.0078):

| Cặp | Hiệu | thắng/thua | p | Đọc là |
|---|---|---|---|---|
| `baseline` vs `ppo` | +0.22 | 5/3 | 0.727 | hoà |
| `baseline` vs `rtg-tbaseline` | +0.36 | 5/3 | 0.727 | hoà |
| `ppo` vs `rtg-tbaseline` | +0.14 | 3/5 | 0.727 | hoà |
| `rtg-tbaseline` vs `a2c-gae` | +0.74 | 6/2 | 0.289 | chưa kết luận |
| `a2c-gae` vs `rtg` | +3.25 | 6/2 | 0.289 | chưa kết luận |
| `rtg` vs `vanilla-doc` | +4.25 | 5/3 | 0.727 | hoà |
| `baseline` vs `a2c-gae` | +1.09 | 7/1 | 0.070 | gần ngưỡng |
| `baseline` vs `rtg` | +4.34 | 7/1 | 0.070 | gần ngưỡng |
| `baseline` vs `vanilla` | +18.47 | 8/0 | 0.008 | hơn rõ |

### Kết luận 1: bốn biến thể dẫn đầu **không phân biệt được**, và chúng đã chạm trần

Đây là kết luận quan trọng nhất và nó khác hẳn bản đầu:

| | return (50 ep cuối) | steps (25 ep cuối) | % episode chạm 40 bước |
|---|---|---|---|
| `baseline` | 27.80 | 39.7 | 100% |
| `rtg-tbaseline` | 27.45 | 39.5 | 100% |
| `ppo` | 27.59 | 39.2 | 88% |
| `a2c-gae` | 26.71 | 38.0 | ~50% |

Cả bốn đều ở quanh 27 điểm và **đều chạy gần hết 40 bước của giới hạn thời
gian**. Nghĩa là bài toán ở 50 xe đã **bão hoà**: không còn chỗ để biến thể nào
giỏi hơn, vì trần là 40 bước chứ không phải chất lượng policy. Mọi khác biệt
0.2–1.1 điểm giữa bốn biến thể đầu đều nằm trong nhiễu (p = 0.29–0.73).

Câu đúng để viết trong báo cáo là: **bốn biến thể này tương đương nhau ở 50 xe**.
Không phải "`baseline` thắng". Việc `baseline` có sd 0.33 (thấp nhất) vẫn là một
điểm cộng thật, nhưng đó là độ ổn định, không phải điểm cao hơn.

Hệ quả: nếu muốn phân biệt chúng, phải **tăng độ khó** (nhiều xe hơn, hoặc bỏ
giới hạn 40 bước) chứ không phải chạy thêm seed. Ở 50 xe, thêm seed chỉ thu hẹp
CI quanh cùng một trần.

### Vì sao return dừng ở ~28 mà không lên 40

Đây là câu hỏi tự nhiên nhất khi nhìn bảng: trần lý thuyết là 40 (1.0 điểm mỗi
bước × 40 bước, không chiết khấu), vậy tại sao biến thể tốt nhất chỉ được 27.8?
Không phải vì policy "gần đúng", mà vì **phần thưởng mỗi bước bị chặn bởi chính
cấu hình env**, và giới hạn đó đã được đo chứ không suy đoán.

**Cấu hình thật của `highway-v0` (đọc từ env, không phải từ tài liệu):**

| Tham số | Giá trị |
|---|---|
| `duration` | 40 bước |
| `collision_reward` | -1 |
| `high_speed_reward` | 0.4 |
| `right_lane_reward` | 0.1 |
| `normalize_reward` | True |

**Cách normalize hoạt động.** `HighwayEnv._reward` tính tổng có trọng số rồi ánh
xạ tuyến tính từ `[collision_reward, high_speed+right_lane] = [-1, 0.5]` về
`[0, 1]`, sau đó nhân với `on_road`:

```
r = raw / 1.5 + 0.6667           (raw ∈ [-1, 0.5])
```

nên `raw = 0` cho `r = 0.667`. Vì tổng trọng số chỉ là 1.5, **một bước hoàn hảo
chỉ cho 1.0 điểm**, và một bước "đi bình thường, không đâm" đã cho 0.667.

**Đo thực tế trên 13 072 episode của ma trận:**

| Số bước episode | Số episode | Return/bước |
|---|---|---|
| 1–9 | 2 846 | 0.700 |
| 10–19 | 2 250 | 0.763 |
| 20–29 | 1 171 | 0.759 |
| 30–37 | 612 | 0.742 |
| 38–40 | 6 193 | 0.709 |

Hệ số tương quan giữa số bước và return/bước là **-0.056**, tức gần như bằng 0.
Nói cách khác: **policy nào cũng kiếm ~0.70–0.76 điểm mỗi bước**, bất kể nó sống
được 8 bước hay 40 bước. Không có biến thể nào "lái giỏi hơn" theo nghĩa kiếm
nhiều điểm hơn trên mỗi bước.

**Vì thế return ở đây thực chất là một đồng hồ đo thời gian sống.** `baseline`
được 27.8 vì nó chạy 39.7 bước; `vanilla` được 9.3 vì nó chỉ chạy 11.4 bước rồi
đâm. Cùng một tốc độ kiếm điểm, khác thời gian duy trì.

**Trần thực tế = 40 × 0.70 ≈ 28.** Con số 28.50 mà `ppo` đạt được là sát trần đó
(0.723/bước × 39.4 bước). Muốn vượt 28 thì policy phải vừa sống đủ 40 bước **vừa**
đạt tốc độ cao hơn 0.70/bước, tức phải chạy nhanh hơn trên làn phải. Trong 6 193
episode chạm 38–40 bước, return/bước trung bình là 0.709 chứ không cao hơn, nghĩa
là **chưa biến thể nào học được cách vừa sống lâu vừa chạy nhanh**.

Đây là lý do kết luận 1 nói bài toán bão hoà: không phải "các biến thể ngang nhau
về chất lượng" mà là **trần thời gian 40 bước cộng với mức thưởng 0.70/bước đã
chặn mọi khác biệt**. Muốn phân biệt chúng phải đổi một trong hai thứ đó, không
phải chạy thêm seed.

### Kết luận 2: trọng số quyết định, và bỏ quá khứ là bước nhảy lớn nhất

`vanilla` 9.33 lên `baseline` 27.80 là **3.0 lần**, không thêm network nào, chỉ
đổi công thức `w_t`. Trong đó bước nhảy lớn nhất vẫn là bỏ phần quá khứ khỏi
trọng số: `vanilla` (9.33) lên `vanilla-doc` (19.21) gần **gấp đôi**.

Nhưng lưu ý: `vanilla-doc` không phải biến thể mạnh. Nó học nhanh nhất (xem mục
tiến trình học bên dưới) rồi tụt, và trung bình chỉ 19.21.

### Kết luận 3: hai biến thể yếu nhất không phải "chưa học xong"

`vanilla` 9.33 và `vanilla-doc-b8` 15.17 đứng dưới một nửa `baseline`. Điều này
từng khiến guard của `sweep.py` từ chối xếp hạng, vì nó cho rằng run như vậy là
*chưa train xong*. Đã kiểm tra: **cả 16 run đều đủ 304/304 episode và sidecar
`status=ok`**. Đây là biến thể yếu thật.

Điểm đáng chú ý: `vanilla` chỉ chạy trung bình **11.4 bước** so với 39.7 của
`baseline`. Nó không "kém hơn một chút", nó **hỏng**: policy học được cách
không đâm xe nhưng cũng không dám đi, nên episode kết thúc sớm. Đó là lý do
return thấp, vì return và số bước ở env này gần như đo cùng một thứ.

Bài học: một guard dựa trên điểm số sẽ báo động sai khi có biến thể yếu thật
trong ma trận. Guard nên giữ, nhưng khi nó báo thì phải kiểm tra bằng số episode
và số bước, không được giả định.

### Kết luận 4: `rtg` và `vanilla-doc` bất ổn định, và đó là phát hiện

Hai biến thể này có sd lớn nhất, và không phải nhiễu đo:

| Biến thể | sd | min | max | Khoảng |
|---|---|---|---|---|
| `vanilla-doc` | 7.13 | 10.36 | 27.69 | **17.3 điểm** |
| `rtg` | 5.58 | 13.23 | 27.91 | **14.7 điểm** |
| `vanilla-doc-b8` | 4.86 | 8.39 | 22.18 | 13.8 điểm |
| `baseline` | 0.33 | 27.00 | 27.98 | 0.98 điểm |

Cùng một estimator, cùng 8 seed, cùng 304 episode. `baseline` gần như không đổi
theo seed; `vanilla-doc` có seed học rất tốt (27.5) và có seed kẹt (10.4). Vì
vậy **trung bình của chúng che mất hai chế độ hoàn toàn khác nhau**, và bảng xếp
hạng phải đọc kèm min/max chứ không chỉ mean.

Đây là lý do không được kết luận "`rtg` tốt hơn `vanilla-doc`": hiệu 4.25 nhưng
p = 0.727, trên hai biến thể mỗi cái có sd gấp hơn 1.3 lần hiệu đó.

### Tiến trình học: mỗi episode, không chỉ điểm cuối

![đường học](./figures/sweep_learning_curves.png)

> **Phụ đề:** Trái: return theo episode, trung bình 8 seed, làm mượt. Phải: số
> bước theo episode. Trục x là số episode đã ghi trong CSV, không phải số dòng,
> vì nhóm batch ghi một dòng mỗi 8 episode.

Ba điều chỉ nhìn đường học mới thấy, mà bảng điểm cuối che mất:

1. **Mọi biến thể đều có một cú nhảy sớm rồi mới ổn định.** Trong 40 episode đầu,
   cả `baseline`, `ppo`, `rtg-tbaseline` và `a2c-gae` đều vọt lên ~25 rồi tiếp tục
   lên ~27. Nhưng `vanilla` và `vanilla-doc-b8` cũng vọt lên ~15–17 rồi **rơi
   lại**. Nghĩa là "học được trong 40 episode đầu" chưa nói lên điều gì; điều
   đáng đo là nó có **giữ** được không.
2. **`baseline` giữ được, `vanilla-doc` không.** `baseline` phẳng ở ~27.8 suốt từ
   episode 150 đến 304. `vanilla-doc` lên tới ~27 ở vài seed rồi tụt, kết thúc
   trung bình 19.2. Đây chính là cơ chế tạo ra sd 7.13 ở kết luận 4.
3. **Panel phải giải thích luôn vì sao return bão hoà.** Đường số bước của
   `baseline`, `ppo`, `rtg-tbaseline` đều chạm đúng đường 40 và nằm ở đó. Return
   không tăng thêm được vì episode bị cắt ở 40 bước, không phải vì policy hết
   giỏi. Đây là lý do kết luận 1 nói bài toán đã bão hoà.


## 10e. Độ khó có làm đổi xếp hạng không?

![xếp hạng theo độ khó](./figures/sweep_difficulty.png)

> **Phụ đề:** Bốn biến thể, bốn seed mỗi điểm, 304 episode mỗi run. Trục x là số
> xe trên đường. `ppo` đứng đầu ở cả ba mức, `vanilla-doc` đứng cuối ở cả ba.

| Biến thể | 30 xe | 40 xe | 50 xe |
|---|---|---|---|
| `ppo` | **28.20** ±0.35 | **27.55** ±1.24 | **27.59** ±0.75 |
| `rtg-tbaseline` | 27.69 ±0.38 | 27.01 ±2.24 | 27.02 ±2.18 |
| `a2c-gae` | 26.15 ±1.03 | 26.52 ±1.88 | 26.52 ±1.88 |
| `vanilla-doc` | 22.67 ±13.37 | 25.97 ±3.75 | 21.62 ±10.93 |

> **Đính chính.** Bản đầu của bảng này có `ppo` 24.97 / 24.84 / 24.82 và
> `a2c-gae` 18.21 / 18.62 / 18.62, và nói `rtg-tbaseline` đứng đầu. Đó là cùng
> một lỗi đếm dòng như mục 10d: `ppo` và `a2c-gae` đều là biến thể batch, nên
> "50 dòng cuối" là cả 304 episode chứ không phải 50 episode cuối. Bảng trên là
> bản đã sửa.

**Xếp hạng bền.** `ppo` đứng đầu ở cả ba mức, `vanilla-doc` đứng cuối ở cả ba.
Ba biến thể đầu cách nhau dưới 1.3 điểm ở mọi mức, và với 4 seed thì đó là nhiễu
(p nhỏ nhất đạt được là 0.125), nên đọc đúng là **ba biến thể đầu tương đương**,
không phải `ppo` thắng.

**Điều đáng chú ý: độ khó gần như không làm gì cả.** `ppo` 28.20 ở 30 xe và
27.59 ở 50 xe; `a2c-gae` 26.15 và 26.52. Tăng từ 30 lên 50 xe không làm biến thể
nào tụt đáng kể. Đó là dấu hiệu thứ hai cho thấy **bài toán đang bão hoà ở trần
40 bước**: thêm xe không làm khó hơn, vì policy đã chạm trần thời gian trước khi
hết đường.

Cột ± của `vanilla-doc` vẫn rộng (13.37 ở 30 xe, 10.93 ở 50 xe) vì nó có seed
kẹt, đúng như kết luận 4. Với 4 seed, block này **không thể** tuyên bố ý nghĩa
thống kê cho bất kỳ cặp nào; nó chỉ trả lời được câu nó được thiết kế để trả lời:
thứ tự có giữ nguyên không. Và câu trả lời là có.


## 10f. Phương sai ở 50 xe — và tại sao con số thô đánh lừa

![phương sai gradient](./figures/sweep_variance.png)

> **Phụ đề:** Cột xanh là `trace(Cov)` thô, tính lại theo vanilla. Cột cam là cùng
> đại lượng chia cho bình phương `mean ‖g‖`. Cột xanh tụt xuống 0.36; cột cam
> quay về quanh 1.0, thậm chí trên 1.0 với hai biến thể baseline. Phần lớn "giảm
> phương sai" thực ra là gradient nhỏ đi, và Adam gần như không thấy điều đó.

| Biến thể | `trace(Cov)` | so vanilla | chuẩn hoá theo scale | `mean ‖g‖` |
|---|---|---|---|---|
| `vanilla` | 29.96 | 1.00 | 1.00 | 4.82 |
| `vanilla-doc` | 10.78 | **0.36** | 0.98 | 2.92 |
| `rtg` | 11.97 | 0.40 | 1.00 | 3.05 |
| `baseline` | 18.14 | 0.61 | 1.17 | 3.44 |
| `rtg-tbaseline` | 25.99 | 0.87 | 1.23 | 4.03 |

Con số này khớp với mục 6 (đo ở 20 xe): nhìn cột thô thì tưởng giảm 64% phương
sai, nhìn cột chuẩn hoá thì phần lớn biến thể quay về quanh 1.00. Ở 50 xe kết
luận đó còn rõ hơn, vì `rtg-tbaseline` chuẩn hoá ra **1.23** và `baseline` ra
**1.17**, tức *tệ hơn* vanilla, trong khi `rtg-tbaseline` đứng thứ hai về return.
Chỉ `vanilla-doc` (0.98) là thực sự không tệ đi, và mức 0.98 thì quá nhỏ để gọi
là giảm phương sai thật.

### Một căng thẳng thật, nên viết ra chứ không nên giấu

Hai bảng xếp hạng **không** trùng nhau:

| | return (t1-seed) | phương sai chuẩn hoá (t4) |
|---|---|---|
| `baseline` | **hạng 1** | 1.17 — tệ hơn vanilla |
| `rtg-tbaseline` | hạng 2 | 1.23 — **tệ nhất** trong nhóm đo |
| `ppo` | hạng 3 | không đo (cần critic trong training) |
| `vanilla-doc` | hạng 5 | 0.98 — tốt nhất, nhưng chỉ hơn vanilla 2% |

`vanilla-doc` có phương sai thấp nhất nhưng return thấp hơn `baseline` 8.6 điểm.
`rtg-tbaseline` có phương sai cao nhất nhưng return cao thứ hai. Nghĩa là
**"ít nhiễu" và "học tốt" là hai chuyện khác nhau ở bài toán này**, và báo cáo
không được để người đọc suy ra cái này từ cái kia.

Và cần nói rõ hơn mục 6 một bước: ở 50 xe, sau khi chuẩn hoá theo scale thì
**không biến thể nào thực sự giảm phương sai**. Cái giảm 64% là `trace(Cov)` thô,
tức là gradient nhỏ đi chứ không phải nhiễu ít đi. Phần "light hơn 60%" ở mục 6
đến từ phép đo 20 xe; ở 50 xe với 4 seed, hiệu ứng đó biến mất.

Lý do có thể: episode ở 50 xe rất ngắn (~14 bước, xem mục 5), nên baseline theo
thời gian có ít chỗ để phát huy, trong khi reweight `γ^t` đã lấy đi phần lớn.
Nhưng đây là **giả thuyết**, chưa có phép đo nào kiểm nó. Nói đúng mức: đo được
thì báo, chưa đo thì để là giả thuyết.

---

## 10g. Cách ma trận này được chạy, và tại sao đáng tin

Ghi lại vì một ma trận 112 run qua hai máy có nhiều chỗ để sai lặng lẽ.

- **Một run = một job.** Không run nào dài quá ~5 giờ, nên máy chết chỉ mất một
  run, không mất cả ma trận.
- **`--shard I/N` chia theo run id đã sort**, nên hai máy không thể nhận cùng một
  run. Chia đều 56/56 theo số run.
- **`--machine <tên>`** để mỗi máy ghi log riêng, tránh merge conflict trong file
  append-only.
- **Shard được ghi vào record.** Trước đây `--shard` chỉ quyết định run nào thuộc
  máy nào rồi biến mất, nên không có cách nào chứng minh hai máy không trùng run.
  Nay mỗi record mang `shard="I/N"` và `--status` liệt kê tập shard đã sinh kết
  quả.
- **Kiểm tra chéo ba nguồn.** `experiments/trace_sweep.py` đối chiếu log, số dòng
  CSV, và sidecar cho từng run, đồng thời **tính lại shard từ manifest** thay vì
  tin vào trường đã lưu. Nhờ vậy nó dùng được trên log cũ viết trước khi có
  trường shard.
- **Kết quả cuối: 112/112 complete and consistent, 0 failed, 0 timeout.** 85 run
  train trên máy thứ nhất, 27 run train trên máy thứ hai rồi merge sang, 54 file
  kiểm bằng SHA256 khớp từng byte, 0 run bị trùng.
- **Không commit file stdout.** 83 trong 98 file `stdout_*.txt` chứa đường dẫn
  tuyệt đối của máy chạy. CSV, sidecar và log thì không. Nên bản trong repo chỉ
  có CSV, sidecar, log và hình; stdout ở lại máy chạy.

Lệnh tái tạo hình (chỉ đọc CSV, không cần torch):

```bash
python experiments/plot_sweep.py
```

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
  trace_sweep.py      ← đối chiếu log / CSV / sidecar, tính lại shard
  plot_sweep.py       ← ba hình của ma trận 50 xe (chỉ đọc CSV)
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