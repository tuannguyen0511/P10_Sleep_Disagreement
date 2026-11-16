# Chỉ thị P10-T10: Sổ số liệu duy nhất + hình + bảng + kiểm toàn vẹn G7

**Dự án:** P10_Sleep_Disagreement (kế hoạch v2: `claude/00_KE_HOACH_P10_v2.md`, mục 12)
**Người thực hiện:** GPT (coder) viết code; Tuan chạy bằng Git Bash; gửi REPORT và hình cho Director.
**Định dạng trả lời của GPT:** 1 cell tạo/mở file; 1 cell nội dung file đầy đủ; 1 cell gộp compile + SHA256 + chạy kiểm.
**Phụ thuộc:** T09 COMPLETE. Ngày phát: 15/11/2026.

---

## Nguyên tắc

- **Không có thống kê suy luận mới.** T10 chỉ gom số đã có, vẽ hình, dựng bảng. Vẽ phân bố hoặc đường cong từ dữ liệu theo epoch đã lưu là được (đó là trực quan hoá, không phải kiểm định mới).
- **Một nguồn số duy nhất:** mọi con số trong hình, bảng và bài báo phải lấy từ `t10_registry.json`. Script vẽ không được gõ tay số liệu.
- Không huấn luyện, không hiệu chỉnh lại, không đổi file đóng băng.

## File mới

```
src/registry_t10.py
src/figures_t10.py
src/tables_t10.py
directives/run_t10.py              (--registry | --figures | --tables | --check)
directives/test_t10_synthetic.py
directives/T10_README.txt
directives/t10_manifest.sha256
paper/figures/                     (PDF + PNG 600 dpi)
paper/tables/                      (CSV + Markdown)
cache/t10_registry.json
cache/t10_registry.md
```

---

## Bước 0. Sổ số liệu (`--registry`)

Mỗi mục có: `key`, `value`, `source_file`, `json_path`, `source_sha256`. Đọc từ: `t02_metrics.json`, `t03_metrics.json`, `t04_results.json`, `t04_soft_training.json`, `t06_audit.json`, `t07_partA.json`, `t08_metrics.json`, `t09_partB.json`.

Phải có đủ các nhóm sau. Mục nào không có trong JSON thì ghi `MISSING`, **không tự tính**, Director sẽ quyết.

1. Dữ liệu: số epoch PSG-IPA từng PSG, số được đưa vào T07, số bị loại; HMC số bản ghi và epoch mỗi tập; EDFx số bản ghi, số người.
2. Hiệu năng: M0, M1, M2 trên test nguồn và trên PSG-IPA (acc, κ, macro-F1, F1 từng lớp, ma trận nhầm lẫn); κ LOO 11 người của từng mô hình; khoảng κ LOO của người (min, trung vị, max); κ từng cặp; EDFx cắt Wake.
3. Phần A: R; D (đồng thuận 12/12 mỗi phiên, κ auto với đa số manual); HA1–HA4 (ước lượng, CI block 10/20/40, p); S1 (từng tertile, từng tập); S2; S3; ngưỡng và kích thước tertile; S7, S10 theo PSG; 12 giá trị D(k) và số D(k) > 0.
4. **Ước lượng theo từng PSG** cho HA1, HA2, HA3, HB3, S4 (cho M2 và M1).
5. Phần B: HB1 (AUROC baseline, mở rộng, ΔAUROC, CI, AUROC của riêng H_model, cho M2 và M1); HB2 (3 phương pháp × 3 chỉ số × M2/M1, theo PSG, T và tham số LOPO); HB3 và **S4 đầy đủ** (ρ gộp, CI, p, τ², I², cho M2/M1/M0); HB4 (M2, M1); Holm (p thô, p hiệu chỉnh).
6. Kết quả cũ (T02–T04): κ LightGBM, κ CNN hard/soft, H1, H2, H3, proper score T06.
7. Toàn vẹn: kiểm F4 (T08), kiểm trùng mở rộng, số tham số M1/M2, best epoch, κ val, thời gian huấn luyện.

Xuất thêm `t10_registry.md` (bảng key | value | source) để Director đọc.

---

## Bước 1. Hình (`--figures`)

**Phong cách chung:** bảng màu Okabe–Ito; màu giai đoạn cố định W `#E69F00`, N1 `#56B4E9`, N2 `#0072B2`, N3 `#000000`, REM `#D55E00`; phiên manual `#999999`, phiên semi `#009E73`, nhãn auto `#CC79A7`. Chữ sans-serif 8 pt, nhãn panel a, b, c đậm. Không đặt tiêu đề trong hình (để ở caption). Rộng 174 mm (hai cột) hoặc 84 mm (một cột). Xuất PDF vector + PNG 600 dpi. CI vẽ bằng thanh lỗi; điểm từng PSG vẽ dạng chấm rỗng.

- **Hình 1 — thiết kế nghiên cứu (174 mm).** Sơ đồ khối: PSG-IPA 5 PSG × 12 người × 2 phiên (manual → semi, cách nhau ≥ 4 tháng) + bản chấm auto; HMC → M1, M2; Sleep-EDFx → M0; mũi tên tới các phân tích Phần A (HA1–HA4) và Phần B (HB1–HB4). Không có số liệu kết quả.
- **Hình 2 — Phần A (174 mm, 4 panel).**
  - (a) Hypnodensity của **SN1** (chọn theo quy tắc trung lập: PSG có số epoch là trung vị). Hai dải xếp chồng theo thời gian: tỉ lệ phiếu 5 giai đoạn ở phiên manual và phiên semi; đường hypnogram auto chồng lên.
  - (b) HA1: ΔH theo PSG (5 chấm) + ước lượng gộp có CI.
  - (c) HA3/S2: trên S7, tỉ lệ phiếu theo nhãn auto và theo đa số manual, ở hai phiên; đường nối theo PSG.
  - (d) HA4: biểu đồ dốc cho 12 người: κ với auto và κ với LOO đồng nghiệp, manual → semi.
- **Hình 3 — S1 (84 mm).** Δf theo 3 tertile của H_man, tách hai tập `a = m` và `a ≠ m`, có CI. Hình này cho thấy vì sao HA2 không được diễn giải là anchoring.
- **Hình 4 — Phần B (174 mm, 2 panel).** (a) Forest plot theo PSG: HB3 và S4 cho M2 và M1, kèm ước lượng gộp. (b) ROC LOPO của HB1: baseline và baseline + H_model (M2).

**Hình bổ sung:**
- S1: ma trận nhầm lẫn M0, M1, M2 trên PSG-IPA (chuẩn hoá theo hàng).
- S2: reliability diagram theo nhãn mềm cho M2 (thô, temperature scaling, LOPO).
- S3: phân bố H_man theo giai đoạn (violin), hai phiên.
- S4: kết quả cũ T04 (H1, H2) để minh bạch.

## Bước 2. Bảng (`--tables`)

- **Bảng 1:** theo PSG: số epoch, số được đưa vào, κ từng cặp manual và semi, % đồng thuận 12/12 mỗi phiên, κ auto với đa số manual.
- **Bảng 2:** toàn bộ giả thuyết đã đăng ký: HA1–HA4, HB1–HB4, S1–S4. Cột: định nghĩa ngắn, ước lượng, CI 95%, p thô, p Holm (nếu thuộc họ chính), số PSG cùng chiều trên 5, kết luận.
- **Bảng 3:** hiệu năng M0, M1, M2 (test nguồn, PSG-IPA với đa số, với LOO 11 người) so với khoảng người.
- **Bảng S1:** HB2 đầy đủ.

## Bước 3. Kiểm G7 (`--check`)

1. Hash của mọi file nguồn khớp với `source_sha256` trong sổ.
2. Script hình và bảng không chứa hằng số thập phân từ 3 chữ số trở lên (trừ tham số kiểu dáng như kích thước, dpi); kiểm bằng regex, liệt kê mọi vi phạm.
3. Mọi giá trị in trên hình hoặc trong bảng đều có `key` tương ứng trong sổ.
4. Số đếm 1–9 trong bảng hiển thị "<10".

## Test tổng hợp (`test_t10_synthetic.py`)

1. Sổ: JSON giả có một key thiếu → ghi `MISSING`, không crash.
2. Regex G7-2 bắt được `0.146` gõ tay trong một script giả.
3. Hiển thị "<10" cho số đếm 7.

## Lệnh chạy

```bash
cd [WORKSPACE_PARENT]
source envs/pn/Scripts/activate
python -I P10_Sleep_Disagreement/directives/test_t10_synthetic.py
python -I P10_Sleep_Disagreement/directives/run_t10.py --registry
python -I P10_Sleep_Disagreement/directives/run_t10.py --figures
python -I P10_Sleep_Disagreement/directives/run_t10.py --tables
python -I P10_Sleep_Disagreement/directives/run_t10.py --check
sha256sum P10_Sleep_Disagreement/src/registry_t10.py P10_Sleep_Disagreement/src/figures_t10.py P10_Sleep_Disagreement/src/tables_t10.py P10_Sleep_Disagreement/directives/run_t10.py
```

## REPORT gửi Director

Return code; 3 test; danh sách key `MISSING`; kết quả G7-1 đến G7-4; đường dẫn hình và bảng; SHA256. Tuan gửi kèm `t10_registry.md`, các file PNG của Hình 1–4 và Bảng 1–3 để Director duyệt. Nếu muốn, Director có thể đọc thẳng các file này trong thư mục `paper/` trên PC-A.

## Còn nợ

**T06-L** (Tuan đọc toàn văn Alvarez-Estevez & Rijsman 2022): bài có phân tích người chấm đồng thuận với bản chấm sẵn của thuật toán, hoặc phân tích theo epoch chỗ bất đồng giảm không. Bắt buộc có trước T11.
