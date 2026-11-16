# 00_KE_HOACH_P10_v2 — Nâng cấp P10 để đủ sức được nhận + TIỀN ĐĂNG KÝ giả thuyết

**Ngày khoá tiền đăng ký:** 15/11/2026 (trước khi bất kỳ ai đọc số liệu bất đồng từ file `semiauto` hoặc `auto` của PSG-IPA).
**Cập nhật 15/11/2026 (14:16):** Tuan chốt chỉ chạy 1 seed (42). Ba thay đổi ràng buộc còn lại đã duyệt (mục 8). Deep ensemble bị bỏ khỏi HB2.
**Cập nhật 15/11/2026 (sau T06):** G4 PASS. Thêm sửa đổi A1 (chi tiết phân tích T07, khai trước khi chạy) và A2 (vai trò M0), xem mục 12.
**Cập nhật 15/11/2026 (sau T07):** G5 PASS. Diễn giải T07 và sửa đổi A3 (G6 hai tầng, HB4), xem mục 12.
**Cập nhật 15/11/2026 (sau T08):** G6a PASS, G6b FAIL; M3 không kích hoạt. Sửa đổi A4 (kiểm soát S4 cho HB3), xem mục 12.
**Cập nhật 15/11/2026 (sau T09):** Holm 4/4 đạt; S4 không ủng hộ cơ chế HB3. Định vị novelty và lập luận một câu mới, xem cuối mục 12.
**Thay thế:** bản nháp T05 (đã rút, xem `P10-T05_DIRECTIVE.md`). Kết quả T01–T04 giữ nguyên, báo cáo trung thực như giả thuyết đã đăng ký từ trước.

> **Vai trò (bắt buộc ghi trong mọi kế hoạch):** Claude là Director (lập kế hoạch, ra chỉ thị, quyết định, phân tích, viết bài; tránh tự chạy việc tốn token trừ khi Tuan yêu cầu). GPT là coder làm toàn bộ phần cài đặt. Tuan chạy bằng Git Bash và gửi REPORT về Director. Định dạng trả lời của coder: 1 cell tạo/mở file, 1 cell nội dung file đầy đủ, 1 cell gộp compile + SHA256 + chạy kiểm.

Skill đã dùng để đánh giá: academic-paper-reviewer (5 góc nhìn + Devil's Advocate), academic-pipeline (7 kiểu lỗi nghiên cứu AI, Lu et al. 2026), ieee-experiment (ma trận claim–evidence), nature-writing (lập luận 1 câu, ranh giới claim), karpathy-guidelines và ponytail (chỉ thêm thí nghiệm lấp đúng lỗ hổng chứng minh).

---

## 0. Đánh giá bản hiện tại (T01–T05) — vì sao chưa nộp được

### CRITICAL
- **C1. Novelty của H2 đã có người chứng minh.** Fiorillo 2023 (Sleep, zsad028) đã cho thấy soft-consensus label smoothing tốt hơn uniform LS; Xia et al. (ICLR 2025) giải thích vì sao LS làm hỏng thứ tự độ bất định. "Uniform LS không đủ" là xác nhận, không phải phát hiện.
- **C2. H1 yếu xa so với chuẩn hiện có.** Bakker et al. 2023 (Sleep 46(2): zsac154; 95 PSG, 6–12 người chấm) báo ICC 0.91 giữa hypnodensity AI và xác suất từ nhiều người chấm; SLEEPYLAND (arXiv 2506.08574) đạt ROC AUC tới 0.828 khi dự đoán vùng bất đồng. ρ = 0.066 của ta sẽ bị đọc là mô hình không đạt.
- **C3. Domain shift lấn át mọi kết luận.** Reliability bin trong `t04_results.json`: lớp W có ~36% khối lượng Wake của chuyên gia rơi vào bin p(W) < 0.1; lớp N1 có hàng nghìn epoch p(N1) 0.5–0.85 nhưng chuyên gia chỉ chấm N1 ~13%. Mô hình gọi thiếu Wake và gọi thừa N1 trên PSG-IPA. Chưa từng báo κ của mô hình trên PSG-IPA.

### MAJOR
- M1. κ EDFx = 0.733 bị thổi phồng vì không cắt Wake (W = 63%); quy ước chuẩn cắt còn 30 phút trước/sau giấc ngủ.
- M2. H1 không đồng nhất giữa các PSG: ρ = 0.151, 0.190, 0.063, −0.010, 0.034. Suy luận chính dựa vào p theo epoch (bỏ qua tự tương quan) là không đứng được.
- M3. Weighted CE + LS gây thiếu tự tin nặng trong miền (Hard-ECE EDFx của mô hình soft = 0.225): so sánh H2 bị lẫn yếu tố.
- M4. Chỉ ECE; thiếu proper scoring rule (soft NLL, Brier) và baseline calibration chuẩn (temperature scaling).
- M5. 1 kiến trúc, 1 kênh: không tách được kết luận khỏi mô hình. (Giữ 1 seed theo quyết định của Tuan; độ vững kiểm bằng M1/M2, xem mục 4 và sửa đổi A2.)
- M6. Bỏ phí dữ liệu quý nhất đang có: PSG-IPA có cả 60 file `semiauto` (cùng 12 người chấm, có máy chấm sẵn) và 5 file `auto`. Đây là chỗ có novelty thật.

### Lỗi của chính Director trong bản nháp T05 (kiểu lỗi 6: mô tả lệch log)
- Ghi "Soft-ECE PSG-IPA = 0.218" — sai, 0.218 là Hard-ECE theo đa số; Soft-ECE là 0.147.
- Ghi H1 "nhất quán ở cả 5 bản ghi" — sai (SN4 ρ = −0.010).
- Claim "đầu tiên dùng PSG-IPA" không kiểm chứng được (đã có dự án GitHub chạy LOSO staging trên PSG-IPA; trang PhysioNet liệt kê công trình trích dẫn).

---

## 1. Câu hỏi nghiên cứu mới

**Lập luận một câu:** Trên PSG-IPA, nơi cùng 12 chuyên viên chấm lại cùng 5 PSG theo hai cách (thủ công và có máy chấm sẵn), chúng tôi kiểm tra xem hỗ trợ máy làm giảm bất đồng bằng cách giải quyết các epoch thật sự mơ hồ, hay bằng cách kéo người chấm về phía nhãn của thuật toán (anchoring), và dùng một mô hình độc lập (không dính tới thuật toán chấm sẵn) làm thước đo độ mơ hồ nội tại của tín hiệu; ranh giới: 5 PSG, một trung tâm, phân tích ước lượng hiệu ứng thay vì kiểm định quần thể.

Tại sao đáng đăng ở JSR/Sleep: Alvarez-Estevez & Rijsman 2022 (PLOS ONE) chỉ báo κ tăng từ 0.76 lên 0.80 khi có hỗ trợ; Younes 2016 đã nêu giả thuyết rằng bất đồng ở epoch mơ hồ sẽ "biến mất" khi người chấm sửa một bản chấm có sẵn. Chưa thấy ai đo ở mức epoch xem cái κ tăng đó đến từ đâu. (Cần xác minh lại bằng toàn văn PLOS ONE ở T06-L.)

---

## 2. TIỀN ĐĂNG KÝ (khoá 15/11/2026)

Ký hiệu cho mỗi epoch e của 5 PSG staging: `a_e` = nhãn file auto; `v_man(e)`, `v_semi(e)` = phân bố phiếu 12 người; `H_man`, `H_semi` = entropy (bit); `m_e` = nhãn đa số thủ công; `f_man(e)`, `f_semi(e)` = tỉ lệ phiếu bằng `a_e`; `H_model` = entropy dự đoán của mô hình độc lập.

**Phần A — chỉ dữ liệu người (không mô hình)**
- **HA1 (kiểm tra thao tác, không tính vào họ chính):** trung bình `H_semi` < `H_man`.
- **HA2 (chính):** anchoring tập trung ở epoch mơ hồ. Ước lượng: Δf = f_semi − f_man; so sánh tertile cao vs thấp của `H_man`. Dự đoán Δf(cao) − Δf(thấp) > 0.
- **HA3 (chính, ý nghĩa lâm sàng):** người chấm có hỗ trợ nhận cả lỗi của thuật toán. Trên epoch có `a_e ≠ m_e` và đồng thuận thủ công ≥ 7/12: Δf > 0. Báo thêm tầng đồng thuận mạnh ≥ 10/12.
- **HA4 (chính, theo người chấm, n = 12 cặp):** mức tăng κ(scorer, auto) từ manual sang semi lớn hơn mức tăng κ(scorer, đồng thuận LOO thủ công của 11 người còn lại). Kiểm định Wilcoxon chính xác + Hodges–Lehmann.

**Phần B — mô hình độc lập**
- **HB1 (phụ):** `H_model` phát hiện epoch mơ hồ thủ công (định nghĩa: tỉ lệ đa số < 0.75, tức ≤ 8/12). Thước đo: ΔAUROC khi thêm `H_model` vào logistic(stage đa số + cờ chuyển giai đoạn ±1 epoch), đánh giá leave-one-PSG-out.
- **HB2 (phụ, ước lượng):** calibration theo nhãn mềm thủ công. Chính: soft NLL; phụ: soft Brier, Soft-ECE. So sánh: thô, temperature scaling trên val nguồn, hiệu chỉnh lại leave-one-PSG-out trên nhãn mềm PSG-IPA (≤ 6 tham số). Với n = 5 PSG không thể đạt p < 0.05 bằng Wilcoxon; chỉ báo hiệu ứng, CI, và số PSG cùng chiều. *(Deviation 15/11, trước khi có dữ liệu: bỏ ensemble 5 seed vì chỉ chạy 1 seed.)*
- **HB3 (chính, nối A và B):** hỗ trợ máy xoá bất đồng đúng chỗ tín hiệu mơ hồ. Ước lượng: Spearman(H_man − H_semi, H_model) trong từng PSG, gộp Fisher-z hiệu ứng ngẫu nhiên. Dự đoán > 0.

**Họ giả thuyết chính:** {HA2, HA3, HA4, HB3}, hiệu chỉnh Holm. HA1, HB1, HB2 báo cáo không hiệu chỉnh, ghi rõ là phụ.
**Kết quả nào cũng công bố**, kể cả âm tính. Mọi thay đổi định nghĩa sau ngày khoá phải ghi "deviation from pre-registration" kèm lý do.

---

## 3. Dữ liệu (đã có trên PC-A, không tải thêm)

| Dataset | Vai trò |
|---|---|
| PSG-IPA `Sleep_stages` manual (60), semiauto (60), auto (5) | Đánh giá; Phần A toàn bộ; nhãn mềm |
| HMC 1.1 (151 PSG, 2018, cùng trung tâm và montage) | Huấn luyện mô hình trong miền (M1, M2) |
| Sleep-EDFx (197 bản ghi, 100 người) | Mô hình đối chứng M0 (không có rủi ro trùng bệnh nhân) |

Rủi ro trùng bệnh nhân HMC 2018 vs PSG-IPA 2019 (bệnh nhân tái khám) không loại trừ được. Xử lý: mọi kết quả Phần B báo cả M0 (EDFx) dạng mô tả; rủi ro trùng lặp ghi ở Limitations (sửa đổi A2, mục 12).

---

## 4. Mô hình (tối thiểu cần thiết, 1 seed = 42)

- **M0:** TinyCNN1D EDFx đã đóng băng (T03).
- **M1:** cùng kiến trúc, HMC, F4-M1 1 kênh. Tách riêng ảnh hưởng montage/trung tâm.
- **M2:** cùng kiến trúc, `in_channels = 3` (F4-M1, E1-M2, chin EMG). Thay đổi duy nhất là số kênh vào.
- Loss: CE **không** trọng số lớp (trọng số lớp làm méo xác suất, đã thấy ở T04). Chọn checkpoint theo κ val.
- Không huấn luyện lại LS (H2 đã trả lời).
- **Độ vững thay cho nhiều seed:** kết luận Phần B chỉ được nêu khi M1 và M2 cùng chiều; M0 chỉ báo mô tả (sửa đổi A2). Ghi "single seed" vào Limitations.
- **M3 (có điều kiện):** đầu chuỗi ±7 epoch, chỉ làm nếu M2 trượt G6.

---

## 5. Thống kê

- Không dùng p theo epoch làm suy luận chính. CI chính: bootstrap hai tầng (lấy lại PSG, rồi moving-block 10 epoch trong PSG; độ nhạy block 20 và 40), B = 10 000.
- Luôn kèm forest plot theo từng PSG.
- Mức người chấm: Wilcoxon chính xác n = 12, Hodges–Lehmann, CI.
- Hoà phiếu đa số: loại khỏi κ, báo số lượng.
- Số đếm 1–9 ghi "<10".

---

## 6. Cổng

| Cổng | Điều kiện | Nếu trượt |
|---|---|---|
| G4 toàn vẹn (T06) | Tái lập số T04 sai lệch ≤ 1e-6; ánh xạ nhãn và lưới epoch manual/semiauto/auto khớp | Dừng, sửa trước mọi phân tích mới |
| G5 (T07) | Phần A chạy đúng tiền đăng ký | Không có ngưỡng "pass": kết quả nào cũng viết |
| G6 năng lực mô hình (T08) | G6a: κ(M2, LOO 11 người) ≥ 0.65; G6b: trong [0.727, 0.877] (sửa đổi A3) | Trượt G6a: chạy M3; vẫn trượt thì Phần B chỉ còn là limitation |
| G7 toàn vẹn cuối (T10) | 7 kiểu lỗi đều CLEAR; mỗi con số trong bài truy được về JSON | Không nộp |

---

## 7. Trình tự task (CPU PC-A, ≤ 8 luồng)

| Task | Nội dung | Ước lượng |
|---|---|---|
| T06 | Kiểm toàn vẹn + số còn thiếu (κ PSG-IPA, benchmark người, cắt Wake EDFx, proper score); kiểm cấu trúc semiauto/auto (không tính bất đồng) | ~1 h |
| T07 | Phần A theo tiền đăng ký | ~1 h |
| T08 | Trích HMC + huấn luyện M1, M2 (1 seed mỗi mô hình) | 2–3 h |
| T09 | Phần B (HB1–HB3, temperature scaling, LOPO recalibration) | ~2 h |
| T10 | Hình + kiểm G7 + ma trận claim–evidence | ~1 h |
| T11 | Director viết bài; mô phỏng 5 reviewer + Devil's Advocate; sửa; Tuan và mentor đọc | — |

---

## 8. Ràng buộc

**Giữ nguyên:** DL chỉ 1 seed (42) — Tuan chốt 15/11; không tải dữ liệu mới; không gửi dữ liệu bệnh nhân thô; số 1–9 ghi "<10"; env `pn`; không đụng EIT; không sửa file cũ trong `common\` và file đã đóng băng của P10; Git Bash; manifest SHA256; chỉ CPU.

**Đã duyệt thay đổi (15/11/2026):**
1. HMC: từ "loại khỏi huấn luyện" sang "được dùng"; M0 báo mô tả, rủi ro trùng lặp ghi ở Limitations (A2).
2. Dùng `semiauto` và `auto` của PSG-IPA (đã có trên đĩa).
3. PSG-IPA: cho phép khớp ≤ 6 tham số hiệu chỉnh theo kiểu leave-one-PSG-out; PSG đánh giá luôn nằm ngoài lần khớp. Không huấn luyện trọng số mạng trên PSG-IPA.

---

## 9. Ma trận claim–evidence (mục tiêu)

| Claim | Bằng chứng cần | Task |
|---|---|---|
| Hỗ trợ máy giảm bất đồng | HA1 | T07: CÓ |
| Phần giảm đó là anchoring ở epoch mơ hồ | HA2, HA4 | T07: HA4 có; HA2 không tách được khỏi giảm nhiễu (S1) |
| Người chấm dịch về nhãn máy khi máy khác đồng thuận thủ công | HA3, S2 | T07: CÓ (+0.21 về máy, −0.19 khỏi đa số) |
| Máy hay người đúng ở các epoch đó | HB4 (thăm dò) | T09: KHÔNG KẾT LUẬN (CI chứa 0) |
| Mô hình độc lập đủ năng lực làm thước đo | G6, benchmark người | T08: G6a đạt, G6b trượt (dưới mức người) |
| Độ bất định mô hình thêm thông tin về epoch mơ hồ | HB1 | T09: CÓ (ΔAUROC +0.042) |
| Bất đồng bị xoá đúng chỗ tín hiệu mơ hồ | HB3 + S4, cùng chiều ở M1/M2 | T09: KHÔNG (HB3 dương nhưng S4 âm) |
| Hiệu chỉnh theo nhãn mềm đích có ích | HB2 | T09: KHÔNG (temperature scaling nguồn tốt nhất) |
| Uniform LS không đủ (xác nhận Fiorillo 2023) | T04 H2 | đã có |

---

## 10. Kiểm 7 kiểu lỗi (Lu et al. 2026) — trạng thái hiện tại

| Kiểu | Trạng thái | Việc |
|---|---|---|
| 1 Bug lọt tự kiểm | CLEAR cho T04: T06 tái lập chênh lệch 0 | T07-R kiểm tiếp pipeline Phần A |
| 2 Trích dẫn ảo | SUSPECTED ở T05 | Kiểm từng DOI ở T11 |
| 3 Kết quả ảo | CLEAR cho T04 (khớp JSON); T05 có số sai | Đã rút T05 |
| 4 Shortcut | XÁC NHẬN cho M0: κ PSG-IPA 0.369, dưới khoảng người | Không dùng M0 cho claim; G6 với M1/M2 |
| 5 Bug thành "phát hiện" | CLEAR một phần: kết quả H2 có văn liệu dự đoán trước (Fiorillo 2023, Xia 2025) | T06-E kiểm ánh xạ nhãn |
| 6 Methods lệch log | SUSPECTED ở T05 | Methods T11 sinh từ JSON cấu hình |
| 7 Khoá khung sớm | SUSPECTED: khung "LS + calibration" yếu | Bản v2 này |

---

## 11. Tạp chí

Chính: *Journal of Sleep Research* (Research Paper). Nếu HA2/HA3 cho hiệu ứng rõ: cân nhắc *SLEEP*. Dự phòng: *J Clin Sleep Med*, *Sleep Advances*. Quyết định sau T07.

---

## 12. Sửa đổi sau ngày khoá

**Kết quả T06 (15/11/2026, G4 PASS):** tái lập T04 chênh lệch 0; 0 nhãn lạ; 0 file lệch lưới. Trên PSG-IPA (5 006 epoch, loại 120 epoch hoà): hard CNN acc 0.490, κ 0.369, macro-F1 0.462; soft CNN κ 0.305. Người: κ LOO 0.727–0.877 (trung vị 0.839), κ từng cặp trung bình 0.765. Hard CNN với đồng thuận LOO 11 người: κ 0.366. EDFx test: κ 0.733 không cắt Wake, 0.636 khi cắt Wake chuẩn (W 56.9% xuống 25.3%). Proper score: hard tốt hơn soft ở soft NLL (1.519 vs 1.637), soft Brier (0.569 vs 0.633), KL (1.255 vs 1.373).

**A1 — chi tiết phân tích T07 (khai 15/11/2026, trước khi tính bất kỳ thống kê nào từ semiauto/auto; không đổi giả thuyết):**
- Epoch được đưa vào khi có ≥ 10 phiếu hợp lệ ở cả hai phiên và nhãn auto hợp lệ.
- Ngưỡng tertile: epoch đúng bằng ngưỡng xếp vào nhóm thấp hơn.
- Bootstrap hai tầng: lấy lại PSG, rồi circular moving-block 10 epoch; p hai phía từ phân bố bootstrap.
- HA4 dùng LOO từ phiên manual làm tham chiếu cố định; nếu không chứng minh được scorer k là cùng người ở hai phiên thì HA4 chuyển sang dạng không ghép cặp.
- Ba kiểm soát khai trước: S1 tách HA2 theo `a_e = m_e` và `a_e ≠ m_e` (hồi quy về trung bình); S2 báo Δg (theo đa số thủ công) cạnh Δf trên S7 (giảm nhiễu hay theo máy); S3 Spearman liên tục gộp Fisher-z.
- Kiểm tái lập văn liệu: κ trung bình từng cặp và Fleiss κ so với 0.76/0.80 đã công bố.

**A2 — vai trò M0 (do kết quả T06, chỉ ảnh hưởng Phần B; chưa có dữ liệu Phần B nào được xem):**
- M0 có κ 0.369 trên PSG-IPA, dưới hẳn khoảng của người. Đòi M0 cùng chiều với M1/M2 là đòi một mô hình không đạt năng lực xác nhận kết quả, nên bỏ điều kiện này.
- Claim Phần B dựa trên M2, cần M1 cùng chiều. M0 chỉ báo mô tả.
- Rủi ro trùng bệnh nhân HMC–PSG-IPA giữ ở Limitations. Ước lượng thô: 5 bệnh nhân × tỉ lệ tái khám giả định ~10% × 151/2801 ≈ 3% khả năng có ít nhất 1 người trùng. Giả định tỉ lệ tái khám là của Director, chưa có nguồn.

**Kết quả T07 (15/11/2026, G5 PASS, 5 111/5 126 epoch, 12 người ghép cặp):**
- R: κ từng cặp 0.765 (manual) và 0.815 (semi); Fleiss 0.765 và 0.815; khớp 0.76/0.80 đã công bố (lệch +0.005 và +0.015). Pipeline đúng.
- HA1: ΔH = −0.085 bit [−0.127, −0.049].
- HA2: +0.164 [0.151, 0.179].
- HA3: Δf(S7) = +0.209 [0.181, 0.253], 494 epoch; S10 +0.227, 146 epoch.
- HA4: Wilcoxon chính xác p = 0.0024; Hodges–Lehmann +0.044 [0.015, 0.080].
- S1 (tương phản tertile của HA2, tách tập): `a = m` +0.138; `a ≠ m` −0.003 (CI chứa 0). S2 trên S7: Δf +0.209, Δg −0.193. S3: ρ gộp +0.625.

**Diễn giải của Director (khoá trước T08):**
1. **Phát hiện chính là HA3 + S2 + HA4.** Ở các epoch mà nhãn máy khác đa số thủ công rõ ràng (≥ 7/12), khi có hỗ trợ, người chấm dịch khoảng 21 điểm phần trăm về phía nhãn máy, đồng thời rời đa số thủ công cũ khoảng 19 điểm. Theo từng người, mức tăng đồng thuận với máy vượt mức tăng đồng thuận với đồng nghiệp (HA4). Đây là bằng chứng anchoring vào nhãn máy.
2. **HA2 dương nhưng không được diễn giải là anchoring.** S1 cho thấy gradient theo độ mơ hồ chỉ có ở epoch mà máy đã đồng ý với đa số người; ở đó anchoring, giảm nhiễu và hồi quy về trung bình không phân biệt được. Ở epoch máy khác người, mức dịch về phía máy không phụ thuộc độ mơ hồ. Bài viết phải nói rõ điều này. S3 (ρ 0.625) chịu cùng giới hạn.
3. **Không gọi là "lỗi của máy".** Đa số thủ công không phải chân lý; máy có thể đúng ở một số epoch S7. Gọi là "nhãn máy khác đồng thuận thủ công".
4. **Nhiễu thứ tự phiên:** phiên manual luôn đi trước phiên semi (cách nhau ≥ 4 tháng), không đối trọng. Hỗ trợ máy và thời gian/học tập lẫn vào nhau. HA4 so với tham chiếu đồng nghiệp làm giảm, nhưng không loại hẳn, nhiễu này. Ghi ở Limitations.
5. p bootstrap = 0 báo là p < 1/10 000 (độ phân giải của B), không phải 0.
6. Lệch chính sách hiển thị ô nhỏ "<10" mà GPT ghi nhận: ghi vào nhật ký deviation; bản bài báo áp chính sách.

**A3 — làm rõ trước khi có bất kỳ đầu ra nào của M1/M2 (15/11/2026):**
- **G6 tách hai tầng** (bản cũ ghi "≥ 0.65 và trong khoảng người" là mâu thuẫn, vì khoảng người bắt đầu ở 0.727):
  - G6a, năng lực tối thiểu: κ(M2, đồng thuận LOO 11 người, trung bình 12 lần) ≥ 0.65. Đạt thì được làm claim Phần B, kèm ghi "dưới mức người".
  - G6b, mức người: κ nằm trong [0.727, 0.877]. Chỉ đạt G6b mới được viết "tương đương người".
  - Trượt G6a: chạy M3 như kế hoạch; nếu vẫn trượt, Phần B chỉ còn là limitation.
- **HB4 (phụ, thăm dò, khai mới trước khi có dữ liệu mô hình):** trên tập S7, mô hình độc lập M2 đồng ý với `m_e` hay với `a_e` nhiều hơn? Ước lượng: tỉ lệ argmax(M2) = `m_e` trừ tỉ lệ argmax(M2) = `a_e`, bootstrap hai tầng. Giới hạn: M2 học từ nhãn chấm lâm sàng HMC (có thể cùng nhóm kỹ thuật viên), còn thuật toán auto có thể cũng huấn luyện trên dữ liệu HMC, nên M2 không độc lập hoàn toàn với cả hai phía.
- **Tạp chí:** giữ JSR là đích chính. Cân nhắc SLEEP sau T09 và sau khi kiểm văn liệu xem đã có ai báo anchoring/automation bias trong chấm giấc ngủ có hỗ trợ máy chưa.

**Kết quả T08 và quyết định G6 (15/11/2026):**
- κ với đồng thuận LOO 11 người: M1 0.7065, M2 0.7068 (M2 − M1 = +0.0003). Thấp hơn cận dưới của người (0.7275) 0.021.
- G6a PASS, G6b FAIL. Theo A3: Phần B được làm claim với ghi rõ "mô hình dưới mức người". Không viết "tương đương người". **M3 không kích hoạt** (A3 chỉ kích hoạt M3 khi trượt G6a; chạy M3 bây giờ là tối ưu theo kết quả).
- "G6_OVERALL: FAIL" trong REPORT của GPT là đọc sai A3; không dùng nhãn này.
- Ghi nhận mô tả: thêm EOG và EMG cằm gần như không tăng κ. Giả thuyết giải thích của Director (chưa kiểm, không chạy thêm): z-score theo từng epoch và từng kênh xoá biên độ tuyệt đối của EMG cằm, vốn là tín hiệu chính để nhận REM. Ghi vào Limitations; chỉ xem F1 từng lớp M1 so với M2 ở REPORT T09.

**A4 — khai trước T09 (15/11/2026, trước khi tính bất kỳ chỉ số Phần B nào):**
- **S4, kiểm soát cho HB3:** ΔH = H_man − H_semi có quan hệ cơ học với H_man (entropy cao thì còn nhiều chỗ để giảm), và H_model lại tương quan với H_man. HB3 có thể chỉ phản ánh H_man. Thêm tương quan Spearman riêng phần (partial) giữa ΔH và H_model khi khống chế H_man, theo từng PSG, gộp Fisher-z DerSimonian–Laird. Chỉ được viết "hỗ trợ máy xoá bất đồng đúng chỗ tín hiệu mơ hồ, ngoài phần do độ mơ hồ của người" khi cả HB3 và S4 dương với CI không chứa 0.
- H_model tính từ xác suất thô (chưa hiệu chỉnh), log cơ số 2.
- p bootstrap đưa vào Holm: lấy max(p tính được, 1/B).
- Mô hình chính của Phần B: M2. M1 phải cùng chiều. M0 chỉ mô tả.

**Kết quả T09 (15/11/2026, không huấn luyện lại):**
- HB3: M2 ρ gộp 0.146 [0.097, 0.195]; M1 0.092; M0 −0.001. S4 (M2, riêng phần theo H_man): −0.077.
- Holm {HA2, HA3, HA4, HB3}: cả 4 đạt ở α = 0.05 (p Holm 0.0003, 0.0003, 0.0024, 3.6e-8).
- HB1: AUROC LOPO 0.815 → 0.857 khi thêm H_model (M2); ΔAUROC +0.042 [0.023, 0.068].
- HB2 (M2, soft NLL): thô 0.722; temperature scaling nguồn 0.690; hiệu chỉnh LOPO đích 0.725 (Soft-ECE giảm nhưng soft NLL không giảm).
- HB4 (M2, S7): +0.134 [−0.067, 0.373], CI chứa 0.

**Diễn giải của Director (khoá trước T10):**
1. **HB3 đạt kiểm định chính nhưng không được dùng để claim cơ chế.** Theo A4, S4 phải dương; S4 = −0.077. Mối liên hệ giữa mức giảm bất đồng và độ bất định mô hình được giải thích bởi mức bất đồng thủ công ban đầu. Bài báo báo HB3 và S4 cạnh nhau, nói rõ cơ chế "xoá bất đồng đúng chỗ tín hiệu mơ hồ" **không** được ủng hộ.
2. Dấu âm của S4 gợi ý: với cùng mức bất đồng thủ công, hỗ trợ máy làm giảm bất đồng ít hơn ở epoch mà mô hình độc lập cũng không chắc. Đây là quan sát **hậu nghiệm**, chỉ được viết dạng thăm dò, và chỉ khi CI của S4 không chứa 0 và M1 cùng dấu (chờ số ở T10 bước 0).
3. **HB1 dương:** độ bất định của mô hình độc lập thêm thông tin về epoch mơ hồ ngoài giai đoạn và vị trí chuyển giai đoạn. Liên quan trực tiếp tới hướng "review có hướng dẫn bằng độ bất định" (Bechny 2024, Nat Sci Sleep).
4. **HB2 âm cho giả thuyết "nhãn mềm đích":** hiệu chỉnh trên PSG-IPA không cải thiện soft NLL; temperature scaling trên val nguồn là đủ và tốt nhất. Báo đúng như vậy.
5. **HB4 không kết luận được:** không xác định được máy hay đồng thuận thủ công đúng ở các epoch S7.
6. Với 5 PSG, p bootstrap rất nhỏ phản ánh độ phân giải thống kê theo epoch. Bằng chứng thật nằm ở **số PSG cùng chiều**; bài báo phải trình forest plot theo PSG cho HA1–HA3, HB3, S4.

**Định vị novelty (kiểm văn liệu 15/11/2026):**
- Đã có công trình đi trước: Younes et al. 2016 (JCSM, 56 PSG, 2 kỹ thuật viên) cho thấy sửa bản chấm tự động (Edited-Auto) nâng đồng thuận lên 86.5% từ 78.9%; Punjabi et al. (Somnolyzer, 97 PSG) cho thấy tỉ lệ N1 và N3 vẫn lệch theo máy ngay cả sau khi chuyên gia sửa; Anderer et al. ghi nhận chuyên gia chỉ sửa khoảng 4% epoch.
- **Không** claim "đầu tiên phát hiện anchoring". Claim được phép: lần đầu định lượng ở mức epoch, trên dữ liệu công khai, với 12 người chấm ghép cặp thủ công và có hỗ trợ, rằng (i) khi nhãn máy khác đồng thuận thủ công rõ, người chấm dịch về nhãn máy và rời đồng thuận cũ; (ii) mức tăng đồng thuận với máy vượt mức tăng đồng thuận với đồng nghiệp; (iii) độ bất định của một mô hình độc lập thêm thông tin về epoch mơ hồ. Tất cả tái lập được vì PSG-IPA công khai.
- **T06-L xong (Director đọc toàn văn, 15/11/2026):** Alvarez-Estevez & Rijsman 2022 không báo κ từng người với bản chấm sẵn, không báo số epoch bị sửa, chỉ báo κ tổng (không phân tích theo giai đoạn hay độ mơ hồ trong bài chính; phụ lục S2 chưa kiểm), không phân tích anchoring. Thứ tự phiên không đối trọng và tác giả tự thừa nhận (tr. 14). Đơn vị thống kê là 330 cặp người chấm không độc lập. Claim (i) và (ii) giữ được.

**Kết quả T10 và quyết định (15/11/2026):** T10 PASS kỹ thuật (G7-1 đến G7-4 PASS), còn 9 mục thiếu. Director phân loại 9 mục trong `P10-T10b_DIRECTIVE.md`: C (thành phần của S1 đã đăng ký, phải khớp giá trị đóng băng), D (mô tả theo PSG), R (chạy lại LOPO của HB1 để vẽ ROC, phải khớp AUROC đóng băng), I (kiểm trùng header), và T06-L đã xong. G7 chỉ PASS khi không còn mục nào thiếu.

**Lập luận một câu của bài (cập nhật):** Trên 5 PSG được 12 chuyên viên chấm hai lần (thủ công, rồi có bản chấm sẵn của thuật toán), hỗ trợ máy làm tăng đồng thuận; ở các epoch mà thuật toán khác đồng thuận thủ công, người chấm dịch về phía thuật toán và rời đồng thuận cũ, và mức tăng đồng thuận với thuật toán vượt mức tăng với đồng nghiệp; một mô hình độc lập (dưới mức người) giúp nhận diện epoch mơ hồ nhưng không chứng minh được rằng hỗ trợ máy xoá bất đồng đúng chỗ tín hiệu mơ hồ.
