# Chỉ thị P10-T06: Kiểm toàn vẹn + các số còn thiếu (không huấn luyện)

**Dự án:** P10_Sleep_Disagreement (kế hoạch v2: `claude/00_KE_HOACH_P10_v2.md`)
**Người thực hiện:** GPT (coder) viết code; Tuan chạy bằng Git Bash; gửi REPORT cho Director.
**Định dạng trả lời của GPT:** 1 cell tạo/mở file; 1 cell nội dung file đầy đủ; 1 cell gộp compile + SHA256 + chạy kiểm.
**Phụ thuộc:** T04 xong. Không phụ thuộc các đề xuất đổi ràng buộc (T06 chỉ kiểm cấu trúc semiauto/auto).

---

## Mục tiêu

Cổng G4: chứng minh số T04 tái lập được, ánh xạ nhãn và lưới epoch đúng; bổ sung các số reviewer chắc chắn đòi.

## Khoá tiền đăng ký (bắt buộc)

Với file `Annotations/semiauto` và `Annotations/auto`: **chỉ** kiểm số file, chuỗi nhãn thô, ánh xạ nhãn, số epoch, độ lệch lưới 30 s. **Không** tính entropy, κ, tỉ lệ đồng thuận, hay bất kỳ thống kê so sánh nào từ hai thư mục này. Code phải có hằng `PREREG_LOCK = True` và hàm kiểm cấu trúc không trả về nhãn theo epoch ra ngoài.

---

## File mới (không sửa file cũ)

```
src/audit_t06.py
directives/run_t06.py          (--preflight-only | --run --preflight-reviewed)
directives/test_t06_synthetic.py
directives/T06_README.txt
directives/t06_manifest.sha256
```
Import lại hàm đã đóng băng từ `src/` (model_cnn, train_cnn.SleepRawDataset hoặc chuẩn hoá z-score theo epoch y hệt, compute_calibration, extract_psgipa). Không viết lại logic đã có.
`torch.set_num_threads(4)`. Seed 42. Ghi file kiểu no-replace như T04.

## Đầu vào

`cache/cnn_hard_s42.pt`, `cache/cnn_soft_s42.pt`, `cache/psg_ipa_data.h5`, `cache/sleep_edfx_raw.h5` + `cache/edfx_splits_s42.json` (chỉ split test), `cache/t04_results.json`, thư mục `[DATA_ROOT]\psg-ipa\1.0.0\Sleep_stages`.

## Đầu ra

- `cache/t06_audit.json` (chỉ số tổng hợp)
- `cache/t06_pred_psgipa.npz`: xác suất 5 lớp của cả hai mô hình, id bản ghi, chỉ số epoch (dùng cho T07–T09, không gửi cho Director)
- `cache/t06_pred_edfx_test.npz`: tương tự cho EDFx test

---

## Các bước

**A. Tái lập T04.** Chạy lại suy luận hai mô hình trên EDFx test và PSG-IPA; tính lại mọi giá trị trong `t04_results.json` (h1, h2, h3, psgipa_summary, edfx_test_summary). Báo max |chênh lệch|. Ngưỡng: ≤ 1e-6. Vượt ngưỡng: dừng ở bước này, báo key lệch.

**B. Lưu dự đoán theo epoch** (hai file npz ở trên).

**C. Hiệu năng trên PSG-IPA so với đa số 12 người (manual).** Hoà phiếu: loại khỏi κ, báo số epoch hoà. Cho từng mô hình: accuracy, κ, macro-F1, F1 từng lớp, ma trận nhầm lẫn 5×5 (ô 1–9 ghi "<10"), κ từng PSG.

**D. Benchmark người (manual).** Với mỗi người chấm s: κ(s, đa số của 11 người còn lại), loại hoà. Báo min, trung vị, max qua 12 người và trung bình κ từng cặp. Mô hình: trung bình qua 12 lần κ(mô hình, đa số 11 người) để so sánh công bằng. Báo vị trí của mô hình trong khoảng của người.

**E. Kiểm ánh xạ nhãn.** Liệt kê mọi chuỗi nhãn thô trong manual, semiauto, auto kèm số lần xuất hiện (1–9 ghi "<10") và nhãn đích {W, N1, N2, N3, REM, OTHER}. Xác nhận thứ tự đầu ra mô hình là [W, N1, N2, N3, REM] và trùng với ánh xạ dùng khi tạo `labels_soft`.

**F. Kiểm lưới epoch.** Với từng PSG: số epoch mỗi file manual/semiauto/auto; độ lệch onset so với đầu EDF theo mod 30 s; số file lệch. Xác nhận cả ba nguồn cùng lưới với `psg_ipa_data.h5`.

**G. EDFx với cắt Wake chuẩn.** Mỗi bản ghi test: chỉ giữ W trong 30 phút trước epoch ngủ đầu tiên và 30 phút sau epoch ngủ cuối. Báo accuracy, κ, macro-F1, F1 từng lớp, tỉ lệ W, cho mô hình hard; kèm bản không cắt (phải khớp T03).

**H. Proper score trên PSG-IPA (nhãn mềm manual).** Cho cả hai mô hình: soft NLL = −Σ q log p (log tự nhiên, kẹp p ≥ 1e-7), soft Brier = Σ (p − q)², KL(q‖p). Toàn bộ và theo từng PSG.

**I. Kênh.** Nhãn kênh và tần số đã dùng cho từng PSG-IPA; kênh EDFx.

**L. Văn liệu (Tuan, không phải GPT).** Mở toàn văn Alvarez-Estevez & Rijsman 2022 (PLOS ONE, doi 10.1371/journal.pone.0275530), trả lời 3 câu: (1) có phân tích đồng thuận của người chấm với bản chấm sẵn của thuật toán không; (2) có phân tích theo epoch hoặc theo giai đoạn chỗ bất đồng giảm không; (3) thuật toán chấm sẵn là gì, dùng kênh nào. Chỉ cần câu trả lời ngắn và số trang.

---

## Test tổng hợp (`test_t06_synthetic.py`)

1. κ LOO: 3 người chấm giả, kết quả tính tay đã biết.
2. Cắt Wake: chuỗi nhãn giả có W dài ở hai đầu; kiểm số epoch giữ lại.
3. Soft NLL và Brier: trường hợp p = q phải cho KL = 0.
4. `PREREG_LOCK`: hàm kiểm cấu trúc semiauto không trả về mảng nhãn theo epoch.

## Lệnh chạy

```bash
cd [WORKSPACE_PARENT]
source envs/pn/Scripts/activate
python -I P10_Sleep_Disagreement/directives/test_t06_synthetic.py
python -I P10_Sleep_Disagreement/directives/run_t06.py --preflight-only
python -I P10_Sleep_Disagreement/directives/run_t06.py --run --preflight-reviewed
sha256sum P10_Sleep_Disagreement/src/audit_t06.py P10_Sleep_Disagreement/directives/run_t06.py P10_Sleep_Disagreement/directives/test_t06_synthetic.py
```

## REPORT gửi Director

Return code; kết quả 4 test; A (max chênh lệch); C, D, G, H (bảng số); E (bảng ánh xạ); F (số file lệch); I; L; SHA256. Chỉ số tổng hợp, không dữ liệu theo epoch.

## Tiêu chí PASS của G4

A ≤ 1e-6; E không có nhãn chưa ánh xạ ngoài nhãn đã biết (ghi rõ); F không file lệch lưới; 4 test pass; manifest đủ.
