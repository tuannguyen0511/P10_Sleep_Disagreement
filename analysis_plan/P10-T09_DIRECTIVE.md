# Chỉ thị P10-T09: Phần B theo tiền đăng ký (HB1–HB4, S4) + Holm cho họ chính

**Dự án:** P10_Sleep_Disagreement (kế hoạch v2: `claude/00_KE_HOACH_P10_v2.md`, mục 2 và sửa đổi A1–A4)
**Người thực hiện:** GPT (coder) viết code; Tuan chạy bằng Git Bash; gửi REPORT cho Director.
**Định dạng trả lời của GPT:** 1 cell tạo/mở file; 1 cell nội dung file đầy đủ; 1 cell gộp compile + SHA256 + chạy kiểm.
**Phụ thuộc:** T07 COMPLETE, T08 COMPLETE (G6a PASS). Ngày phát: 15/11/2026.

---

## Quyết định Director về G6 (đọc trước khi code)

G6a PASS, G6b FAIL. Theo sửa đổi A3: Phần B **được chạy và được làm claim**, kèm ghi "mô hình dưới mức người". M3 **không** kích hoạt. Không có "G6_OVERALL". Không huấn luyện lại, không đổi checkpoint M1/M2.

## Nguyên tắc

- Chạy **đúng một lần** theo định nghĩa dưới đây. Lỗi kỹ thuật được sửa; định nghĩa thống kê không được đổi.
- Không huấn luyện trọng số mạng. Chỉ khớp tham số hiệu chỉnh như mục HB2.
- Không sửa file cũ. Import lại hàm bootstrap hai tầng, entropy, Fisher-z DerSimonian–Laird, κ từ `src/partA_t07.py`; soft NLL/Brier từ `src/audit_t06.py`; Soft-ECE từ `src/compute_calibration.py`.

## File mới

```
src/partB_t09.py
directives/run_t09.py            (--preflight-only | --run --preflight-reviewed)
directives/test_t09_synthetic.py
directives/T09_README.txt
directives/t09_manifest.sha256
```

## Đầu vào

`cache/t07_votes.npz`, `cache/t07_partA.json`, `cache/t08_pred_psgipa.npz`, `cache/t08_val_logits.npz`, `cache/t06_pred_psgipa.npz`, `cache/t08_metrics.json`.

## Đầu ra

`cache/t09_partB.json` (chỉ số tổng hợp).

---

## 0. Preflight

- Ghép epoch theo (`psg_id`, `epoch_idx`) giữa `t07_votes.npz` và các file dự đoán. Tập phân tích = đúng 5 111 epoch đã đưa vào T07. Báo số ghép được; thiếu epoch nào thì dừng.
- Kiểm: xác suất mỗi epoch cộng lại bằng 1 (sai số ≤ 1e-5); thứ tự lớp [W, N1, N2, N3, REM].

## 1. Định nghĩa (khoá)

- `q_man(e)` = tỉ lệ phiếu manual hợp lệ theo 5 lớp (nhãn mềm).
- `H_man`, `H_semi`, `m_e`, `a_e`, S7: y hệt T07.
- `H_model(e) = −Σ p log2 p` từ xác suất **thô** của mô hình.
- `ΔH = H_man − H_semi`.
- Epoch mơ hồ: `y_e = 1` nếu (số phiếu của nhãn đông nhất / số phiếu hợp lệ) < 0.75.
- Cờ chuyển giai đoạn `t_e = 1` nếu `m_e` khác `m_{e−1}` hoặc `m_{e+1}` trong cùng PSG; `m` không xác định (hoà) tính là khác. Epoch đầu/cuối PSG chỉ xét phía có.
- Mô hình chính: M2. Đối chiếu: M1. Mô tả: M0.
- Bootstrap hai tầng: như T07 (B = 10 000, seed 42, block 10; độ nhạy block 20, 40).

---

## 2. Phân tích

**HB3 (chính).** Với M2, M1, M0: Spearman(ΔH, H_model) trong từng PSG; gộp Fisher-z hiệu ứng ngẫu nhiên DerSimonian–Laird (trọng số theo n − 3); CI 95% và p từ z gộp. Báo ρ từng PSG, τ², I².

**S4 (kiểm soát cho HB3, A4).** Như HB3 nhưng dùng Spearman riêng phần: tương quan Pearson giữa phần dư hạng của ΔH và phần dư hạng của H_model, sau khi hồi quy tuyến tính mỗi biến (dạng hạng) theo hạng của H_man, trong từng PSG. Gộp như HB3.

**Holm cho họ chính {HA2, HA3, HA4, HB3}.** p của HA2, HA3 lấy từ `t07_partA.json` (p bootstrap; nếu = 0 thì dùng 1/10 000); p của HA4 = 0.002441; p của HB3 lấy từ M2. Báo p thô, p Holm, và kết luận ở α = 0.05 cho từng giả thuyết.

**HB1 (phụ).** Leave-one-PSG-out: với mỗi PSG k, khớp logistic trên 4 PSG còn lại, dự đoán cho PSG k.
- Baseline: one-hot `m_e` (thêm một mức "hoà") + `t_e`.
- Mở rộng: baseline + `H_model` (M2; lặp lại với M1).
- Gộp dự đoán ngoài fold của 5 PSG, tính AUROC cho baseline và mở rộng, ΔAUROC.
- CI của ΔAUROC: bootstrap hai tầng trên các dự đoán ngoài fold (không khớp lại).
- Báo thêm AUROC của riêng `H_model` (để so với SLEEPYLAND) và tỉ lệ epoch mơ hồ.
- Logistic: `sklearn` `LogisticRegression(penalty=None, max_iter=1000)`; nếu không có `penalty=None` thì `C=1e6`.

**HB2 (phụ).** Với M2 và M1, so với `q_man`:
- (a) Thô.
- (b) Temperature scaling: một nhiệt độ T, khớp trên logit val HMC (`t08_val_logits.npz`) bằng tối thiểu NLL nhãn cứng, tìm T trong [0.05, 20] bằng `scipy.optimize.minimize_scalar` (bounded).
- (c) Hiệu chỉnh LOPO trên PSG-IPA: logit' = logit / T + b, với b ∈ R⁵ và b_W = 0 (tổng 5 tham số); khớp trên 4 PSG bằng tối thiểu soft NLL theo `q_man` (L-BFGS-B, khởi đầu T = 1, b = 0); áp cho PSG còn lại.
- Chỉ số: soft NLL (chính), soft Brier, Soft-ECE (định nghĩa T04). Toàn bộ và theo từng PSG.
- So sánh (c) − (a) và (c) − (b): ước lượng, CI bootstrap hai tầng (không khớp lại trong bootstrap), số PSG cải thiện trên 5. Không báo p.
- Báo T của (b) và (T, b) từng fold của (c).

**HB4 (phụ, thăm dò).** Trên S7: `P(argmax M2 = m_e) − P(argmax M2 = a_e)`, CI bootstrap hai tầng; kèm tỉ lệ argmax không trùng cả hai. Lặp lại với M1.

**Mô tả (không phải giả thuyết).**
- Spearman(H_model, H_man) theo PSG, gộp Fisher-z, cho M2, M1, M0 (so với ρ = 0.066 của T04).
- Từ `t08_metrics.json`: F1 từng lớp trên PSG-IPA và HMC test của M1 so với M2; kết quả kiểm toàn vẹn F4; kiểm trùng mở rộng; số tham số M1, M2; best epoch, κ val.

---

## 3. Test tổng hợp (`test_t09_synthetic.py`)

1. Spearman riêng phần: dữ liệu giả trong đó ΔH chỉ phụ thuộc H_man → S4 ≈ 0 trong khi HB3 > 0.
2. Fisher-z DL: 5 nghiên cứu cùng ρ = 0.3 → gộp = 0.3, τ² = 0.
3. LOPO: không fold nào có PSG đánh giá nằm trong tập khớp.
4. Temperature scaling: logit giả có T thật = 2 → ước lượng trong [1.9, 2.1].
5. Holm: p = [0.01, 0.02, 0.03, 0.04] → p Holm = [0.04, 0.06, 0.06, 0.06].

## 4. Lệnh chạy

```bash
cd [WORKSPACE_PARENT]
source envs/pn/Scripts/activate
python -I P10_Sleep_Disagreement/directives/test_t09_synthetic.py
python -I P10_Sleep_Disagreement/directives/run_t09.py --preflight-only
python -I P10_Sleep_Disagreement/directives/run_t09.py --run --preflight-reviewed
sha256sum P10_Sleep_Disagreement/src/partB_t09.py P10_Sleep_Disagreement/directives/run_t09.py P10_Sleep_Disagreement/directives/test_t09_synthetic.py
```

## 5. REPORT gửi Director

Return code; 5 test; preflight; HB3 + S4 (ρ gộp, CI, p, theo PSG, τ², I²) cho M2/M1/M0; bảng Holm; HB1; HB2; HB4; mô tả; độ nhạy block; SHA256. Chỉ số tổng hợp.

## 6. Còn nợ (gửi kèm, không chạy lại)

- Bổ sung T07 (mục 8 của `P10-T08_DIRECTIVE.md`).
- Bổ sung T06 (ma trận nhầm lẫn, F1, κ từng PSG, kênh) và **T06-L** (Tuan đọc bài PLOS ONE 2022). T06-L phải có trước T11.
