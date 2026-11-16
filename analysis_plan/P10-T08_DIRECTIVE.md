# Chỉ thị P10-T08: Trích HMC + huấn luyện M1, M2 (1 seed) + cổng G6

**Dự án:** P10_Sleep_Disagreement (kế hoạch v2: `claude/00_KE_HOACH_P10_v2.md`, mục 4 và sửa đổi A2, A3)
**Người thực hiện:** GPT (coder) viết code; Tuan chạy bằng Git Bash; gửi REPORT cho Director.
**Định dạng trả lời của GPT:** 1 cell tạo/mở file; 1 cell nội dung file đầy đủ; 1 cell gộp compile + SHA256 + chạy kiểm.
**Phụ thuộc:** T07 COMPLETE. Ngày phát: 15/11/2026.

---

## Nguyên tắc

- 1 seed duy nhất (42). Không tuning siêu tham số. Không huấn luyện trọng số mạng trên PSG-IPA.
- **Khoá Phần B:** T08 chỉ được tính chỉ số phân loại (κ, accuracy, F1) trên PSG-IPA để xét G6. **Không** tính entropy mô hình so với bất đồng người, không đụng `t07_votes.npz`, không tính HB1–HB4. Những việc đó thuộc T09.
- Không sửa file cũ. Import lại parser EDF/annotation đã PASS ở T01/T04/T06 (`src/extract_features.py`, `src/extract_psgipa.py`, `src/audit_t06.py`). HMC và PSG-IPA cùng trung tâm, cùng định dạng EDF+.
- ≤ 8 luồng CPU (mặc định `torch.set_num_threads(4)`; tăng tối đa 8 nếu EIT không chạy).

## File mới

```
src/extract_hmc.py
src/model_cnn_v2.py          (TinyCNN1D có tham số in_channels; mọi thứ khác giữ nguyên T03)
src/train_t08.py
directives/run_t08.py        (--preflight-only | --extract | --train M1|M2 | --evaluate)
directives/test_t08_synthetic.py
directives/T08_README.txt
directives/t08_manifest.sha256
```

## Đầu ra

```
cache/hmc_raw3.h5            epoch HMC 3 kênh [N,3,3000] float32, nhãn, record_id
cache/psgipa_raw3.h5         epoch PSG-IPA 3 kênh, cùng lưới với psg_ipa_data.h5
cache/hmc_splits_s42.json
cache/m1_hmc_f4_s42.pt
cache/m2_hmc_3ch_s42.pt
cache/t08_val_logits.npz     logit + nhãn val HMC của M1, M2 (cho temperature scaling ở T09)
cache/t08_pred_psgipa.npz    logit + xác suất PSG-IPA của M1, M2, psg_id, epoch_idx
cache/t08_metrics.json       chỉ số tổng hợp
```

---

## 0. Preflight

- Dung lượng trống ổ D (cần ≥ 10 GB). Báo con số.
- HMC: số file PSG và file `_sleepscoring`; nhãn kênh và tần số của F4-M1, E1-M2, EMG chin ở từng file; số file thiếu kênh nào (1–9 ghi "<10").
- PSG-IPA `Sleep_stages/PSG`: kênh và tần số của F4-M1, E1-M2, EMG chin.
- Chuỗi nhãn thô trong annotation HMC, kèm ánh xạ về {W, N1, N2, N3, REM, OTHER} giống T06-E.
- **Kiểm trùng mở rộng:** so hash trường patient và chuỗi (số record, thời lượng record, số tín hiệu) trong header của toàn bộ 151 HMC với 5 PSG-IPA staging. Báo số khớp. Không in nội dung trường patient.

## 1. Trích tín hiệu (`--extract`)

- Kênh M1: F4-M1. Kênh M2 theo thứ tự: [F4-M1, E1-M2, EMG chin]. Thiếu kênh thì bỏ bản ghi và báo.
- Tiền xử lý **y hệt T04** cho PSG-IPA: `resample_poly(up=25, down=64)` từ 256 Hz xuống 100 Hz (kênh có tần số khác 256 Hz thì tính tỉ lệ tương ứng và báo), cắt epoch 30 s = 3 000 mẫu theo lưới annotation. Không lọc thêm.
- Chỉ giữ epoch có nhãn thuộc 5 lớp.
- Chuẩn hoá z-score theo từng epoch và từng kênh, đúng cách `SleepRawDataset` của T03, thực hiện lúc nạp dữ liệu (không lưu dạng đã chuẩn hoá).
- **Kiểm toàn vẹn:** kênh F4-M1 trong `psgipa_raw3.h5` phải trùng với `psg_ipa_data.h5` (max |chênh lệch| ≤ 1e-6, cùng số epoch, cùng thứ tự).

## 2. Chia tập

Theo bản ghi (mỗi SNxxx của HMC xem là một bệnh nhân; ghi giả định này vào README), 80/10/10, seed 42. Báo số bản ghi và số epoch mỗi tập, phân bố lớp.

## 3. Huấn luyện (`--train M1`, `--train M2`)

- Kiến trúc: TinyCNN1D của T03, chỉ đổi `in_channels`. Kiểm: M1 có đúng 84 837 tham số; M2 báo số tham số.
- Loss: `nn.CrossEntropyLoss()` **không** trọng số lớp, không label smoothing.
- Adam lr 1e-3, StepLR(step_size=20, gamma=0.1), batch 256, tối đa 50 epoch, early stopping patience 10 theo κ val, chọn checkpoint κ val cao nhất. Seed 42 cho torch, numpy, random và DataLoader.
- Lưu lịch sử loss và κ val mỗi epoch, thời gian huấn luyện.

## 4. Đánh giá (`--evaluate`)

- **HMC test:** accuracy, κ, macro-F1, F1 từng lớp, ma trận nhầm lẫn, cho M1 và M2. Đánh giá test đúng một lần.
- **HMC val:** lưu logit (cho T09).
- **PSG-IPA, nhãn đa số manual (loại hoà):** accuracy, κ, macro-F1, F1 từng lớp, ma trận nhầm lẫn 5×5 (ô 1–9 ghi "<10"), κ từng PSG, cho M1 và M2.
- **G6 (sửa đổi A3):** κ của mô hình với đồng thuận LOO 11 người, trung bình qua 12 lần, cùng cách T06-D. In:
  - `G6a = PASS` nếu κ(M2) ≥ 0.65, ngược lại FAIL.
  - `G6b = PASS` nếu κ(M2) nằm trong [0.727473, 0.877124], ngược lại FAIL.
  - Báo thêm cùng con số cho M1 (mô tả, không quyết định cổng).

## 5. Test tổng hợp (`test_t08_synthetic.py`)

1. `model_cnn_v2` với `in_channels=1` cho đúng số tham số 84 837 và cùng shape đầu ra như T03.
2. Resample: sóng sin 10 Hz ở 256 Hz sau resample còn đúng 10 Hz, đúng 3 000 mẫu mỗi 30 s.
3. Chia tập: không bản ghi nào nằm ở hai tập.
4. Khoá Phần B: module T08 không import, không đọc `t07_votes.npz`.

## 6. Lệnh chạy

```bash
cd [WORKSPACE_PARENT]
source envs/pn/Scripts/activate
python -I P10_Sleep_Disagreement/directives/test_t08_synthetic.py
python -I P10_Sleep_Disagreement/directives/run_t08.py --preflight-only
python -I P10_Sleep_Disagreement/directives/run_t08.py --extract
python -I P10_Sleep_Disagreement/directives/run_t08.py --train M1
python -I P10_Sleep_Disagreement/directives/run_t08.py --train M2
python -I P10_Sleep_Disagreement/directives/run_t08.py --evaluate
sha256sum P10_Sleep_Disagreement/src/extract_hmc.py P10_Sleep_Disagreement/src/model_cnn_v2.py P10_Sleep_Disagreement/src/train_t08.py P10_Sleep_Disagreement/directives/run_t08.py P10_Sleep_Disagreement/directives/test_t08_synthetic.py
```

Có thể gửi REPORT preflight trước rồi mới chạy `--extract`.

## 7. REPORT gửi Director

Return code từng bước; 4 test; preflight (dung lượng, kênh, nhãn, kiểm trùng mở rộng); kiểm toàn vẹn F4; chia tập; lịch sử huấn luyện tóm tắt (best epoch, κ val, thời gian); HMC test; PSG-IPA; G6a/G6b; SHA256. Chỉ số tổng hợp.

---

## 8. Bổ sung T07 (in từ `t07_partA.json`, không chạy lại)

1. S1 là tương phản tertile (cao − thấp) trong từng tập `a = m` và `a ≠ m`, đúng không? Kèm mean Δf mỗi tertile trong từng tập.
2. Ước lượng từng PSG của HA1, HA2, HA3.
3. Ngưỡng tertile và kích thước 3 nhóm.
4. Số epoch S7 và S10 theo PSG.
5. CI với block 20 và 40 cho HA1–HA3.
6. 12 giá trị D(k) và số D(k) > 0.
7. Mục D: % epoch đồng thuận 12/12 ở mỗi phiên; κ(auto, đa số manual).
8. Preflight 0.1: câu trả lời và nguồn về việc ghép người chấm.

## 9. Bổ sung T06 còn nợ

Ma trận nhầm lẫn, F1 từng lớp, κ từng PSG, kênh đã dùng (từ `t06_audit.json`), và T06-L (Tuan đọc bài PLOS ONE 2022).
