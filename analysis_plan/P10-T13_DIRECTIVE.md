# P10-T13 — HA4 với mask chung (sensitivity, post hoc) — DIRECTIVE cho GPT

Ngày: 08/12/2026. Nguồn: review mô phỏng vòng 1 (Sleep Medicine F08, Journal of Sleep Research F12): κ với máy và κ với đồng thuận 11 người còn lại trong HA4 tính trên các tập epoch khác nhau (5110 đến 5111 so với 5048 đến 5072).
Vai trò: Claude = Director (lập kế hoạch, ra quyết định, viết directive, phân tích, viết bài; không chạy tác vụ nặng). GPT = coder (viết và chạy toàn bộ code, báo cáo kết quả).

Định dạng trả lời của coder: (1) một cell tạo/mở file, (2) một cell chứa toàn bộ nội dung file, (3) một cell gộp biên dịch + SHA + chạy + kiểm tra.

## 0. Khai báo trước khi chạy
- Toàn bộ T13 là post hoc (review vòng 1). Không thay HA4 gốc của T07, không đổi Table 2.
- Không sửa artefact T01–T12 và không sửa file cũ trong `common\`. Output vào `cache/t13/` và `paper/tables/t13/`.
- Không train mô hình, không tải dữ liệu mới, không đụng thư mục EIT. Môi trường `pn`, chạy trong Git Bash.
- Dùng lại đúng loader và hàm của T07 (`src/partA_t07.py`: `_kappa`, `_majority`, `_exact_signed_rank`, `_compute_arrays`). Chỉ import, không viết lại, không sửa file đó. Votes lấy từ `cache/t07_votes.npz`.
- Chỉ xuất số tổng hợp. Số đếm 1 đến 9 ghi "<10".

## 1. Phân tích

Ký hiệu cho scorer k (1 đến 12): `inc` = tập epoch đưa vào phân tích của T07; `man_k`, `semi_k` ≥ 0 là phiếu hợp lệ; `loo_k` = đa số của 11 scorer còn lại trong phiên manual, `tied_k` = hòa. `D_k = (κ(semi_k, auto) − κ(man_k, auto)) − (κ(semi_k, loo_k) − κ(man_k, loo_k))`.

| ID | Câu hỏi | Định nghĩa | Output |
|---|---|---|---|
| H1 (cổng) | Tái lập HA4 gốc | Chạy lại `_ha4` trên mask gốc của T07 | D_k, HL, CI, p khớp T07 |
| H2 | HA4 trên mask riêng chung cho 4 κ | `mask_k = inc & man_k≥0 & semi_k≥0 & ~tied_k`. Cả 4 κ dùng `mask_k`. | `D_k^M`, n_k |
| H3 | HA4 trên mask chung toàn bộ scorer | `mask = ∩_k mask_k` (cùng một tập epoch cho cả 12 scorer) | `D_k^G`, n |
| H4 | Thước đo không phụ thuộc prevalence | Như H2 nhưng thay κ bằng tỷ lệ đồng ý thô | `D_k^raw` |
| H5 (mô tả) | Dư địa (ceiling) | Spearman giữa D_k và κ(man_k, loo_k) (nền), và giữa D_k và κ(man_k, auto) (12 scorer) | ρ, p (ghi là mô tả) |

Với H2, H3, H4: báo D_k từng scorer, số D_k > 0, Hodges–Lehmann với CI chính xác, p signed-rank chính xác (hàm T07), chênh `D_k` so với bản gốc (max |Δ|), và scorer nào đổi dấu.

## 2. Script và lệnh
- `src/analysis_t13.py`, `directives/run_t13.py --preflight-only | --run --preflight-reviewed`, `directives/test_t13_synthetic.py`.
- Test tổng hợp: (a) dữ liệu không hòa, không thiếu phiếu thì H2 = D gốc đến 1e-9; (b) dữ liệu có hiệu ứng bằng 0 thì HL ≈ 0 và D>0 khoảng một nửa; (c) H3 có n ≤ min n_k.
- Cuối: `cache/t13/t13_registry.json` (khóa phẳng, kèm SHA nguồn), `directives/t13_manifest.sha256`.

## 3. Cổng nghiệm thu (PASS/FAIL)
1. H1 tái lập T07: HL = 0.044244 (±1e-6), 11/12 dương, p = 0.00244141.
2. n_k của H2 trùng `epochs_for_loo_kappa` của T07 cho từng scorer.
3. Test tổng hợp (a), (b), (c) đều PASS.
4. Không file nào trong T01–T12 đổi SHA.
5. Mọi số đếm 1 đến 9 hiển thị "<10".

## 4. REPORT (chỉ số tổng hợp)
Trạng thái, SHA-8 script, PASS/FAIL 1 đến 5, rồi: bảng 12 scorer × (n_k, D gốc, D^M, D^G, D^raw); với từng biến thể: số D>0, HL, CI, p; max |Δ| so với gốc; scorer đổi dấu; H5 (ρ, p); n của mask chung H3.

## 5. Cách dùng kết quả (Director quyết định sau)
Mọi kết quả là sensitivity post hoc. Bảng đầy đủ đặt vào Supplementary (Table S4). Trong bài chỉ thêm khoảng 20 từ. Nếu dấu và độ lớn không đổi, ghi như thế; nếu có scorer đổi dấu, ghi rõ và hạ giọng câu HA4 trong Abstract.
