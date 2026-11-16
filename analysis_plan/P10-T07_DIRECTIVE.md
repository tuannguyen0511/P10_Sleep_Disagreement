# Chỉ thị P10-T07: Phần A theo tiền đăng ký (chỉ dữ liệu người, không mô hình)

**Dự án:** P10_Sleep_Disagreement (kế hoạch v2: `claude/00_KE_HOACH_P10_v2.md`, mục 2 và sửa đổi A1)
**Người thực hiện:** GPT (coder) viết code; Tuan chạy bằng Git Bash; gửi REPORT cho Director.
**Định dạng trả lời của GPT:** 1 cell tạo/mở file; 1 cell nội dung file đầy đủ; 1 cell gộp compile + SHA256 + chạy kiểm.
**Phụ thuộc:** T06 PASS (G4). Ngày phát: 15/11/2026.

---

## Nguyên tắc

- Đây là lần **đầu tiên** được tính bất đồng/đồng thuận từ `semiauto` và `auto`. Chạy **đúng một lần** theo định nghĩa dưới đây. Không thử nhiều định nghĩa rồi chọn.
- Code chạy hết rồi mới in kết quả. Nếu có lỗi giữa chừng: sửa lỗi kỹ thuật (crash, đường dẫn) thì được; đổi định nghĩa thống kê thì không.
- Không dùng mô hình, không dùng `t06_pred_*.npz` trong T07.
- Không sửa file cũ. Import lại parser, ánh xạ nhãn và kiểm lưới epoch đã PASS ở T06 (`src/audit_t06.py`, `src/extract_psgipa.py`). Tắt `PREREG_LOCK` chỉ trong module mới của T07.

## File mới

```
src/partA_t07.py
directives/run_t07.py            (--preflight-only | --run --preflight-reviewed)
directives/test_t07_synthetic.py
directives/T07_README.txt
directives/t07_manifest.sha256
```

## Đầu ra

- `cache/t07_votes.npz`: theo epoch, gồm `V_man` [E,12], `V_semi` [E,12] (nhãn 0–4, −1 = không hợp lệ), `a` [E], `psg_id` [E], `epoch_idx` [E]. Dùng cho T09, không gửi Director.
- `cache/t07_partA.json`: chỉ số tổng hợp.

---

## 0. Preflight (trước khi tính bất cứ thống kê nào)

**0.1 Ghép người chấm.** Kiểm tên file `..._manual_scorer{k}` và `..._semiauto_scorer{k}`. Tuan đọc trang PhysioNet hoặc README của PSG-IPA và trả lời: chỉ số k có phải cùng một người ở hai phiên không? Ghi câu trả lời và trích nguồn vào `T07_README.txt`.
- Có: HA4 chạy dạng ghép cặp như dưới.
- Không hoặc không rõ: HA4 chuyển sang dạng không ghép cặp (Mann–Whitney trên 12 giá trị mỗi phiên), ghi `HA4_MODE=UNPAIRED`.

**0.2 Đếm.** Số epoch mỗi PSG; số phiếu hợp lệ mỗi epoch ở mỗi phiên; số epoch có nhãn auto không hợp lệ. Chỉ in phân bố số phiếu, chưa in thống kê.

---

## 1. Định nghĩa (khoá)

- Phiếu hợp lệ: thuộc {W, N1, N2, N3, REM}. Nhãn khác (OTHER, unscored) loại khỏi phiếu.
- **Epoch được đưa vào:** ≥ 10 phiếu hợp lệ ở **cả hai** phiên **và** `a_e` hợp lệ. Báo số bị loại theo PSG.
- `p_man(e)`, `p_semi(e)`: tỉ lệ phiếu trên số phiếu hợp lệ.
- `H(e) = −Σ_c p_c log2 p_c` (0·log0 = 0).
- `m_e`: nhãn đa số thủ công; hoà (≥ 2 nhãn cùng số phiếu cao nhất) thì `m_e` = không xác định.
- `f_man(e)`, `f_semi(e)`: tỉ lệ phiếu bằng `a_e`. `Δf = f_semi − f_man`.
- `g_man(e)`, `g_semi(e)`: tỉ lệ phiếu bằng `m_e` (chỉ khi `m_e` xác định). `Δg = g_semi − g_man`.
- Tertile của `H_man`: ngưỡng là quantile 1/3 và 2/3 trên toàn bộ epoch được đưa vào. Epoch đúng bằng ngưỡng xếp vào nhóm thấp hơn. Báo kích thước 3 nhóm và giá trị ngưỡng.

## 2. Suy luận (khoá)

- **Bootstrap hai tầng**, B = 10 000, seed 42: (i) lấy lại 5 PSG có hoàn lại; (ii) trong mỗi PSG được chọn, circular moving-block bootstrap, block 10 epoch. Thống kê tính lại trên toàn bộ epoch gộp của mẫu bootstrap. CI 95% kiểu percentile. p hai phía = 2 × min(tỉ lệ bootstrap ≤ 0, tỉ lệ ≥ 0), chặn trên ở 1.
- Độ nhạy: block 20 và 40 (chỉ báo CI).
- Luôn báo ước lượng riêng từng PSG.
- Holm cho họ {HA2, HA3, HA4, HB3} sẽ làm sau T09. T07 báo p thô.

---

## 3. Phân tích

**R. Kiểm tái lập văn liệu (kiểm tính đúng của pipeline, không phải giả thuyết).**
Trung bình κ Cohen từng cặp giữa 12 người (gộp 5 PSG) và Fleiss κ, cho phiên manual và semi. Alvarez-Estevez & Rijsman 2022 báo κ staging 0.76 (manual) và 0.80 (semi). Báo cả hai chỉ số và chênh lệch so với 0.76/0.80. Lệch > 0.03 thì ghi cờ `REPRO_FLAG` nhưng vẫn chạy tiếp.

**D. Mô tả.**
- % epoch đồng thuận hoàn toàn (12/12 phiếu hợp lệ giống nhau) ở mỗi phiên.
- Trung bình `H_man` và `H_semi` theo giai đoạn (theo `m_e`) và theo PSG.
- κ(auto, `m_e`) loại hoà; vị trí so với khoảng κ LOO của người ở T06 (0.727–0.877).

**HA1 (kiểm tra thao tác).** Ước lượng: mean(`H_semi − H_man`). CI, p, theo PSG.

**HA2 (chính).** Ước lượng: mean(Δf | tertile cao) − mean(Δf | tertile thấp). CI, p, theo PSG. Báo kèm mean Δf từng tertile.

**HA3 (chính).** Tập S7: `m_e` xác định, số phiếu của `m_e` ≥ 7, `a_e ≠ m_e`. Ước lượng: mean(Δf) trên S7. CI, p, theo PSG. Báo thêm tập S10 (số phiếu của `m_e` ≥ 10) và số epoch của S7, S10 theo PSG (1–9 ghi "<10"). Nếu tổng S7 < 30 epoch: ghi `HA3_UNDERPOWERED`, vẫn báo ước lượng.

**HA4 (chính, theo người chấm).** Với mỗi người k, gộp 5 PSG:
- `κA_man(k)` = κ(V_man[:,k], a); `κA_semi(k)` = κ(V_semi[:,k], a).
- `LOO(k)` = đa số manual của 11 người còn lại (loại hoà). `κL_man(k)` = κ(V_man[:,k], LOO(k)); `κL_semi(k)` = κ(V_semi[:,k], LOO(k)). Tham chiếu LOO **luôn lấy từ phiên manual**.
- `D(k) = [κA_semi(k) − κA_man(k)] − [κL_semi(k) − κL_man(k)]`.
- Kiểm định Wilcoxon signed-rank chính xác hai phía trên 12 giá trị D(k); ước lượng Hodges–Lehmann và CI chính xác 95%. Báo đủ 12 giá trị D(k) (gắn nhãn scorer 1–12, không có thông tin cá nhân).
- Nếu `HA4_MODE=UNPAIRED`: Mann–Whitney so {κA_semi − κL_semi} với {κA_man − κL_man}, ghi rõ.

**Kiểm soát đã khai trước (sửa đổi A1, không phải giả thuyết mới).**
- **S1. Hồi quy về trung bình:** báo HA2 tách riêng hai tập `a_e = m_e` và `a_e ≠ m_e`.
- **S2. Giảm nhiễu hay theo máy:** trên S7 báo mean(Δg) cạnh mean(Δf). Anchoring vào lỗi máy biểu hiện là Δf > 0 cùng lúc Δg < 0.
- **S3. Tương quan liên tục:** Spearman(Δf, `H_man`) trong từng PSG, gộp Fisher-z hiệu ứng ngẫu nhiên (DerSimonian–Laird).

---

## 4. Test tổng hợp (`test_t07_synthetic.py`)

1. Entropy: 12 phiếu giống nhau → H = 0; 6/6 hai lớp → H = 1.
2. Hoà đa số → `m_e` không xác định.
3. Bộ dữ liệu giả có anchoring cài sẵn (phiên semi chép nhãn auto ở epoch mơ hồ) → HA2 > 0 và HA3 > 0. Bộ không có anchoring → CI chứa 0.
4. Wilcoxon chính xác trên 12 giá trị cùng dấu → p = 2/4096.
5. Bootstrap hai tầng: thống kê hằng số → CI rỗng tại đúng giá trị đó.

## 5. Lệnh chạy

```bash
cd [WORKSPACE_PARENT]
source envs/pn/Scripts/activate
python -I P10_Sleep_Disagreement/directives/test_t07_synthetic.py
python -I P10_Sleep_Disagreement/directives/run_t07.py --preflight-only
python -I P10_Sleep_Disagreement/directives/run_t07.py --run --preflight-reviewed
sha256sum P10_Sleep_Disagreement/src/partA_t07.py P10_Sleep_Disagreement/directives/run_t07.py P10_Sleep_Disagreement/directives/test_t07_synthetic.py
```

## 6. REPORT gửi Director

Return code; 5 test; preflight 0.1 (câu trả lời + nguồn) và 0.2; R; D; HA1–HA4 (ước lượng, CI, p, theo PSG); S1–S3; độ nhạy block 20/40; số epoch bị loại; SHA256. Chỉ số tổng hợp, không dữ liệu theo epoch.

## 7. Bổ sung T06 (in từ `t06_audit.json`, không chạy lại)

Ma trận nhầm lẫn 5×5 của hard CNN trên PSG-IPA (ô 1–9 ghi "<10"); F1 từng lớp; κ từng PSG; proper score theo PSG; kênh PSG-IPA đã dùng (mục I). Kèm mục T06-L (Tuan đọc bài PLOS ONE 2022).
