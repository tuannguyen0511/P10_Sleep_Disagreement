# P10-T12 — Quyết định khoa học của Director (17/11/2026)

Vai trò: Claude = Director (lập kế hoạch, ra quyết định, viết directive, phân tích, viết bài). GPT = coder. Tuan chạy và gửi REPORT.

```
T12_SCIENTIFIC_ACCEPTANCE=APPROVED
T12_FOLLOW_UP_ANALYSIS=NONE
T12R_RELEASE=AUTHORIZED (mục 3)
```

## 1. Quyết định D1–D4

- **D1 (F1, F2):** Bảng 2 dùng p giải tích cho các tương quan gộp (HB3 M2 8.9×10⁻⁹, M1 0.013; S4 M2 3.7×10⁻⁸, M1 3.0×10⁻⁴; S3 và HB3-M3 < 10⁻¹⁰). Biến thể S4 của M3 báo kèm CI (0.100 [−0.019, 0.216]; 0.103 [−0.009, 0.213]; I² 87–89%). Câu kết luận đổi thành "not met in the primary specification with any model".
- **D2 ("pulls"):** Giữ tiêu đề. Tiêu chí khai trong T11 dựa trên null E1 và đã đạt; X2 là null thứ ba, có cùng trung bình (0.055) nhưng đuôi rộng hơn vì rút scorer có hoàn lại. Bài báo báo X2 đầy đủ: S7 vượt phân vị 97.5% (0.134) nhưng không vượt 99.9% (0.233), p = 0.003; S10 p = 0.001. Không viết câu "vượt 99.9% của mọi null" (bỏ gợi ý F7 của review). Câu "close to four times the expected shift" đúng với cả ba null.
- **D3 (F3):** Số REM latency đúng. Bảng hypnogram thay cột "median SD" bằng median của tỉ số SD và IQR từng recording; bỏ cột "spread down". Bảng theo từng recording đưa vào bản release mới (mục 3), không làm supplementary.
- **D4:** X4 (ρ = −0.62, p = 0.037, ghi rõ ràng buộc chung tham chiếu nhãn máy), X5 (Δf 0.209–0.227 với k = 8–12), X6 (κ semi–auto 0.842 > κ man–semi 0.825) mỗi phân tích một câu trong Results + dòng Bảng 2 cho X5.

## 2. Bản thảo v0.6
Đã viết: `paper/latex_SleepMedicine/main_v0.6.tex` (F1–F5, F8–F12 và X1–X6). F6 giữ hình trong bài (đổi tên file Fig5–7 khi nộp). F13 làm lúc đóng gói nộp.

## 3. T12R — release mới (GPT làm, Tuan push)
- Không sửa hay gắn lại tag `v1.0.0-submission`.
- Thêm vào `release/`: `results/t12/` (t12_registry.json, t12_X1–X6.json, các CSV trong `paper/tables/t12/` gồm `X2_null_draws.csv`, `TableX3_per_recording.csv`), `src/analysis_t12.py`, `runners/run_t12.py`, `test_t12_synthetic.py`, `manifests/t12_manifest.sha256`, `analysis_plan/P10-T12_DIRECTIVE.md` và file quyết định này, `src/figures_director_v2.py`, README thêm mục T12. Cập nhật `CITATION.cff` version `v1.1.0-submission`.
- Lặp lại 6 cổng của T11R v2 (không file dữ liệu cấp epoch, không đường dẫn máy, SHA khớp, QA hình PASS bằng `figures_director_v2.py`, 3 link dữ liệu, manifest tự kiểm).
- `git commit`, `git tag -a v1.1.0-submission`, `git push origin main v1.1.0-submission`. Tuan tạo GitHub Release từ tag mới → Zenodo cấp DOI phiên bản mới → gửi Director để thay DOI trong bài và cover letter.
- REPORT: số file, PASS/FAIL 6 cổng, commit hash, URL tag.
