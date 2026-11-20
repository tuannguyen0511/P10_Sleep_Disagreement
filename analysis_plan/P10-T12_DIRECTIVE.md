# P10-T12 — Phân tích bổ sung theo phản biện vòng 2 (v0.5.1) — DIRECTIVE cho GPT

Ngày: 17/11/2026. Nguồn: `paper/P10_Review_Report_v0.5.1_SleepMedicine.md` (Minor Revision; F1–F13, X1–X7).
Vai trò: Claude = Director (lập kế hoạch, ra quyết định, viết directive, phân tích, viết bài; không chạy tác vụ nặng). GPT = coder (viết và chạy toàn bộ code). Tuan chạy lệnh bằng Git Bash trên PC-A, env `pn`, rồi gửi REPORT.

Định dạng trả lời của coder: (1) một cell tạo/mở file, (2) một cell chứa toàn bộ nội dung file, (3) một cell gộp chạy + SHA + kiểm tra.

## 0. Khai báo trước khi chạy (time-stamp 17/11/2026)
- Mọi phân tích T12 là **post hoc (review, vòng 2)**. Không thay thế kết quả preregistered hay kết quả T11.
- Không sửa artefact T01–T11 (kể cả `cache/t11/`). Output vào `cache/t12/` và `paper/tables/t12/`.
- Không huấn luyện mô hình. **Không làm X7** (thêm seed): quyết định giữ 1 seed của Tuan vẫn giữ nguyên.
- Dùng lại đúng loader, định nghĩa và hàm của T07, T09, T11 (S7, Δf, Δg, entropy, DL Fisher-z, bootstrap hai tầng block 10, B = 10,000, seed 42). Không viết lại công thức.
- Chỉ xuất số tổng hợp; số đếm 1–9 ghi "<10".

## 1. Phân tích

| ID | Câu hỏi | Định nghĩa | Output |
|---|---|---|---|
| **X1** (P0) | CI cho các biến thể S4 (E7) | Với M1, M2, M3-main, M3-F4, và hai biến thể (i) epoch `H_man > 0`, (ii) outcome `ΔH/H_man` trên epoch `H_man > 0`: ρ từng PSG, ρ gộp DerSimonian–Laird Fisher-z, 95% CI, p giải tích (z test), I². Đồng thời in **p giải tích** (không phải bootstrap) của HB3 và S4 gộp cho M1, M2, M3-main, M3-F4. Phải tái lập đúng giá trị điểm E7 đã có trong T11 (lệch ≤ 1e-6). | `t12_X1.json` |
| **X2** (P1) | Null hồi quy về trung bình có giữ cấu trúc người chấm | R = 2,000 replicate, seed 42. Mỗi replicate: rút **hai mẫu độc lập 12 chỉ số scorer có hoàn lại** (A và B). "Phiên 1 giả" = nhãn manual của các scorer trong A; "phiên 2 giả" = nhãn manual của các scorer trong B (cùng epoch). Áp quy tắc S7 trên phiên 1 giả (đa số ≥ 7 phiếu hợp lệ, bỏ hoà, `a_e ≠ m_e*`, giữ điều kiện ≥ 10 phiếu hợp lệ), tính Δf*, Δg* trên S7* (phiên 2 − phiên 1). Làm tương tự cho S10. Báo mean, 97.5%, 99.9% của null, \|S7*\| trung bình, p mô phỏng = (#{null ≥ quan sát}+1)/(R+1). Lưu toàn bộ 2,000 giá trị null Δf và Δg của S7 (CSV, để vẽ hình nếu cần). | `t12_X2.json`, `X2_null_draws.csv` |
| **X3** (P0) | Tham số hypnogram theo từng PSG, thước đo phân tán bền | Với 5 PSG × 14 tham số của E6 (cùng định nghĩa E6): mean manual, mean semi, giá trị auto, **SD, IQR, MAD** của 12 scorer ở mỗi phiên, median D. Bảng tóm tắt theo tham số: số PSG có SD giảm, số PSG có IQR giảm, số PSG có MAD giảm, **median qua 5 PSG của tỉ số SD_semi/SD_manual** và của IQR_semi/IQR_manual (IQR_manual = 0 thì ghi n.a.), số PSG có median D < 0. Kiểm tra lại: cột "median SD qua 5 PSG" của REM latency có thật là 3.9 → 19.4 không, và in ra 5 cặp SD của REM latency và sleep latency. | `TableX3_per_recording.csv`, `TableX3_summary.csv`, `t12_X3.json` |
| **X4** (P1) | Người lệch máy nhiều có chấp nhận máy nhiều hơn? | 12 scorer: acceptance (E2, mọi epoch man_k ≠ a_e) với (a) κ(man_k, auto), (b) κ(man_k, LOO manual). Spearman ρ, exact p (n = 12), và bảng 12 dòng. | `t12_X4.json`, `TableX4_scorers.csv` |
| **X5** (P1) | Kết quả có phụ thuộc ngưỡng 7/12? | Lặp HA3 và S2 với tập S_k: epoch `a_e ≠ m_e`, m_e nhận ≥ k phiếu, k ∈ {7, 8, 9, 10, 11, 12}. Báo n epoch, Δf, Δg, CI bootstrap hai tầng, số PSG cùng dấu. k = 7 phải trùng HA3 (0.209, n = 494), k = 10 trùng S10 (0.227, n = 146). | `t12_X5.json`, `TableX5_threshold.csv` |
| **X6** (P2) | Mỗi người tự đổi bao nhiêu giữa hai phiên | 12 scorer: κ(man_k, semi_k), κ(man_k, auto), κ(semi_k, auto); median [min, max]. | `t12_X6.json` |

## 2. Script và lệnh
- `src/analysis_t12.py`, `directives/run_t12.py --preflight-only | --run --preflight-reviewed`, `directives/test_t12_synthetic.py`.
- Test tổng hợp: (X2) với dữ liệu không có hiệu ứng thật, Δf quan sát nằm trong null; (X3) IQR/MAD đúng với ví dụ biết trước; (X5) k = 7 và k = 10 tái lập HA3/S10 trên dữ liệu thật.
- Cuối: `cache/t12/t12_registry.json` (khoá phẳng, kèm SHA nguồn), `directives/t12_manifest.sha256`.

## 3. Cổng nghiệm thu (PASS/FAIL)
1. X1 tái lập giá trị điểm E7 của T11 (≤ 1e-6) và HB3/S4 gộp của T09/T11 (≤ 1e-6).
2. X2: replicate đầu tái lập được với seed 42; file null đủ 2,000 dòng.
3. X3: SD trong `TableX3_per_recording.csv` trùng `TableE6_hypnogram.csv` (≤ 1e-6).
4. X5: k = 7 → n = 494, Δf = 0.2090 (±0.0005); k = 10 → n = 146, Δf = 0.2270 (±0.0005).
5. Không file nào trong T01–T11 đổi SHA.

## 4. REPORT (chỉ số tổng hợp)
Trạng thái, SHA-8 script, PASS/FAIL 1–5, rồi:
`X1: bảng model × biến thể: ρ, CI, p, I²; p giải tích HB3 và S4` · `X2: null mean/97.5%/99.9% Δf, Δg (S7, S10), |S7*|, p_sim` · `X3: bảng tóm tắt 14 tham số; 5 cặp SD REM latency và sleep latency` · `X4: ρ, p` · `X5: bảng 6 ngưỡng` · `X6: median [min, max]` · cảnh báo.

Sau REPORT, Director viết bản thảo v0.6 (một lượt, gồm mọi sửa F1–F13 và kết quả X1–X6).
