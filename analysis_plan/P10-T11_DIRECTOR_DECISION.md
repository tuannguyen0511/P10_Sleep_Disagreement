# P10-T11 — Quyết định khoa học của Director (16/11/2026)

Vai trò: Claude = Director (lập kế hoạch, ra quyết định, viết directive, phân tích, viết bài). GPT = coder. Tuan chạy và gửi REPORT.

```
T11_SCIENTIFIC_ACCEPTANCE=APPROVED (with reporting limitations below)
T11_CANONICAL_MANIFEST=directives/t11_registry_final_hf1.sha256
T11_OLD_MANIFEST=directives/t11_manifest.sha256 -> giữ nguyên, ghi "superseded by t11_registry_final_hf1.sha256" trong directives/T11_MANIFEST_NOTE.txt (file mới, không sửa file cũ)
T11_FOLLOW_UP_CODE=NONE (không chạy thêm phân tích nào)
```

Director đã đọc trực tiếp `cache/t11/t11_registry.json`, `TableT11_ReviewSummary.csv`, `TableE6_hypnogram.csv`.

## 1. "pulls" hay "shifts" → giữ "pulls"

Tiêu chí khai trong directive T11: E1 vượt 99.9% null **và** E2 cho thấy chấp nhận nhãn máy ở epoch người chấm tự tin. Cả hai đạt.

- **E1:** Δf quan sát 0.209; null (thực nghiệm) trung bình 0.056, 99.9% = 0.077; null Dirichlet 0.057, 99.9% = 0.077. Δg quan sát −0.193; null −0.067 (Dirichlet −0.084). p mô phỏng = 0.0005 (giá trị nhỏ nhất có thể với R = 2,000). S10 tương tự (null Δf 0.061–0.067). Phần vượt null: Δf khoảng +0.15, Δg khoảng −0.11 đến −0.13. Hồi quy về trung bình giải thích khoảng một phần tư hiệu ứng, không giải thích được phần còn lại.
- **E4:** vote rời đa số gần như đi thẳng về nhãn máy: Δ stage khác = −0.016 [−0.029, −0.002] (hồi quy thuần sẽ làm vote tán ra, tức Δ khác > 0).
- **E2:** trên epoch scorer khác máy ở phiên manual: chấp nhận 0.51 (median 0.50, 12 scorer 0.31–0.78), giữ nhãn cũ 0.44, nhãn thứ ba 0.05. Ngược lại, ở epoch scorer đã trùng máy, chỉ 0.04 bị sửa khỏi máy. Epoch người chấm tự tin (11 người còn lại cùng nhãn với scorer, khác máy; 444 cặp scorer–epoch): chấp nhận 0.21 (median 0.14, 0–0.70), tức có đổi chủ động sang nhãn máy cả khi cả 12 người đã đồng ý trước đó. Trong S7: chấp nhận 0.35, giữ 0.59.
- **E13:** 3,048 / 5,111 epoch (60%) có cả 12 nhãn semi bằng nhãn máy. Trên 2,063 epoch còn lại, κ cặp 0.496 (manual) → 0.522 (semi). Phần lớn mức tăng κ toàn bài đến từ các epoch mọi người cùng giữ nhãn máy.
- **Cách viết:** "pulls" là mô tả tác động của việc hiển thị nhãn máy; cơ chế (bị thuyết phục hay chấp nhận mặc định) không tách được và được nói rõ là câu hỏi mở. Discussion vẫn nêu nhiễu thứ tự phiên và "house style".

## 2. S4 với M3 trái dấu giữa hai montage → báo là "không có liên hệ", không phải "trái dấu"

- E3b-main (Cz-M1 / C4-M1, chọn trước khi chạy): S4 = 0.010 [−0.044, 0.064], I² 73%. E3b-F4: −0.002 [−0.060, 0.056], I² 77%. Cả hai CI chứa 0 và gần như trùng nhau; khác dấu chỉ là dao động quanh 0, không có ý nghĩa.
- Bài viết: "With a human-level model, the adjusted association was absent under both montages." Không viết "opposite sign".
- Hệ quả cho Discussion: dấu âm của S4 với M1/M2 **không** lặp lại với model mức người, nên bỏ cách đọc post hoc "assistance resolves less where the evidence is mixed". Kết luận chung cho cả ba model: không có bằng chứng rằng hỗ trợ máy xoá bất đồng đúng chỗ tín hiệu mơ hồ (S4 không dương ở model nào). HB3 dương ở cả ba model (M3 0.216 [0.182, 0.250]).

## 3. E3b-main làm M3 chính → chấp nhận

- Montage được chọn trước khi chạy (quyết định Director 16/11). M3 đạt mức người: κ 0.784 với đa số manual; κ_LOO 0.778 (12 tham chiếu 0.770–0.784), nằm trong khoảng người 0.727–0.877.
- PSG_1 dùng Cz-M1: κ PSG_1 = 0.803, không kém các PSG khác. Với F4-M1, PSG_1 chỉ đạt 0.501, nên F4 là montage có vấn đề ở PSG_1, không phải Cz.
- Chồng lấn dữ liệu huấn luyện của YASA: không kiểm bằng code được. Ghi giả định: YASA được huấn luyện trên các cohort NSRR (Vallat & Walker 2021), PSG-IPA là dữ liệu lâm sàng HMC năm 2019, nên trùng bệnh nhân rất khó xảy ra.
- Kết quả M3 đưa vào bài: HB1 ΔAUROC 0.036 [0.006, 0.068]; HB3 0.216; S4 0.010 (CI chứa 0); **HB4 0.364 [0.180, 0.628]**: trong S7, M3 chọn nhãn của đa số thủ công ở 64% epoch và nhãn máy ở 28%. **E8 (M3):** trong 316 epoch S7 mà M3 đứng về phía đa số, vote vẫn dịch về nhãn máy 0.237 [0.197, 0.284]. Đây là phát hiện mới đáng đưa vào Results và Discussion (post hoc).

## 4. E6, E7: báo dạng mô tả / thăm dò

- **E6 (mô tả):** báo số PSG theo từng tham số, không dùng p Wilcoxon làm bằng chứng (60 cặp không độc lập). Kết quả chính:
  - Độ phân tán giữa 12 scorer giảm khi có hỗ trợ ở 5/5 PSG cho TST (median SD 12.1 → 5.3 phút), SE, thời gian thức, N1 (18.0 → 10.8 phút), N2, REM; 4/5 cho sleep latency, REM latency, N3.
  - Giá trị từng scorer gần nhãn máy hơn (median D < 0) ở 5/5 PSG cho TST, SE, W, REM latency, N1 %TST, N2 %TST, REM %TST.
  - Ngoại lệ phải nêu: REM latency ở PSG_1 tăng độ phân tán (SD 3.9 → 19.4 phút).
  - Chú thích: SE tính trên thời lượng có nhãn hợp lệ, không phải lights-off.
  - p Wilcoxon chỉ ghi trong bảng phụ, cột "descriptive".
- **E7 (thăm dò):** S4 với các biến thể giới hạn ΔH: M1 −0.15, M2 −0.06 đến −0.07, M3 +0.08 đến +0.10. Kết luận không đổi: S4 không dương một cách nhất quán ở cả ba model. Không tuyên bố CI hợp lệ theo cluster.
- **E5, E9, E10, E12:** mô tả.
  - E10: không estimand nào đổi dấu khi bỏ từng PSG (HA3 0.200–0.220, HA4 0.039–0.049, S4-M2 −0.089 đến −0.071).
  - E9: S7 tập trung ở N2→N3 (110), W→N1 (82), N3→N2 (67), N1→REM (65), N1→N2 (60). Δf lớn nhất ở N2→N3 (0.31), nhỏ nhất ở N3→N2 (0.08).
  - E12: Δf không phụ thuộc khoảng cách tới chỗ chuyển stage (0.21 / 0.22 / 0.21).
  - E5: hai nhóm 6 người khác đa số ở 4.7% epoch, ở S7 là 10.7%.

## 5. G3, G6, G7 → công bố minh bạch, không làm thêm

- G3: null draws không được lưu từng giá trị; phép chạy lại theo seed tái lập replicate đầu tiên. Đủ, vì kết luận dựa trên quantile đã lưu.
- G6: chồng lấn YASA ghi là giả định (mục 3).
- G7: SHA kiểm trong phạm vi file T11 đọc; manifest T01–T10 gốc vẫn nằm ở `directives/t0x_manifest.sha256`. Ghi trong gói tái lập.

## 6. Manifest

`t11_registry_final_hf1.sha256` là manifest chính thức của T11. Không đổi tên. Tạo `directives/T11_MANIFEST_NOTE.txt` (1–2 dòng) ghi file cũ đã bị thay thế.

## 7. Quy ước p

Bảng và văn bản dùng p bootstrap kiểu (k+1)/(B+1), báo "p < 2×10⁻⁴" khi không replicate nào vượt 0. Holm theo quy ước này: HA2 0.0006, HA3 0.0006, HA4 0.0024, HB3 3.6×10⁻⁸. Ghi chú bảng: quy ước preregistered (A4) cho Holm 0.0003, 0.0003, 0.0024, 3.6×10⁻⁸; kết luận không đổi.

## Bước tiếp theo

Director viết bản thảo v0.5 (một lần) gồm: kết quả T11 (post hoc, có nhãn rõ), bảng E2/E6, M3 trong Table 3, các sửa văn bản theo ma trận phản biện trong `P10-T11_DIRECTIVE.md`.
