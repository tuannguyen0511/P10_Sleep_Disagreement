# P10-T11 — Phân tích bổ sung theo phản biện mô phỏng (v0.4) — DIRECTIVE cho GPT

Ngày: 16/11/2026. Director: Claude. Coder: GPT. Người chạy: Tuan (Git Bash, PC-A, env `pn`).
Vai trò: Claude = Director (lập kế hoạch, ra quyết định, viết directive, phân tích, viết bài; không chạy tác vụ nặng). GPT = coder (viết và chạy toàn bộ code). Tuan chạy lệnh và gửi REPORT.

Định dạng trả lời của coder: (1) một cell tạo/mở file, (2) một cell chứa toàn bộ nội dung file, (3) một cell gộp chạy + SHA + kiểm tra.

Nguồn: `paper/P10_Review_Report_SleepMedicine_v0_4.md` (EIC, R1–R3, DA). Quyết định của Tuan (16/11): **giữ 1 seed** (không làm E3a); **cho cài YASA vào env `pn`** để làm M3 (E3b).

---

## 0. Khai báo trước khi chạy (time-stamp 16/11/2026)

- Mọi phân tích T11 là **post hoc, do phản biện yêu cầu**, làm sau khi đã biết kết quả T07–T10. Bài báo sẽ ghi loại phân tích là "post hoc (review)". Không phân tích nào trong T11 được thay thế kết quả preregistered.
- Không sửa bất kỳ artefact T01–T10 nào. Output T11 ghi vào `cache/t11/` và `paper/tables/t11/`.
- Không huấn luyện thêm mô hình. Không có trọng số nào được fit trên PSG-IPA (YASA chỉ inference).
- Bootstrap giữ như T07/T09: hai tầng (PSG có hoàn lại, rồi circular block 10 epoch), B = 10,000, seed 42; sensitivity block 20/40 chỉ cho E1 và E10 nếu rẻ.
- Báo cả hai quy ước p bootstrap: (a) quy ước preregistered A4 `max(p, 1/B)`; (b) `p = 2·min(k+1, B−k+1)/(B+1)` với k = số replicate ≤ 0. Holm tính lại cho {HA2, HA3, HA4, HB3} theo (b) để đưa vào ghi chú bảng.
- Output chỉ số tổng hợp; số đếm 1–9 ghi "<10" trong REPORT và bảng.

## 1. Thí nghiệm (theo thứ tự chạy)

| ID | Câu hỏi | Định nghĩa chính xác | Output |
|---|---|---|---|
| **E4** | Vote rời đa số đi thẳng về nhãn máy hay tán ra? | Trong S7 (494 epoch): Δ share của a_e (=Δf), của m_e (=Δg), của mọi stage khác (Δo = −Δf − Δg). Pooled + từng PSG, CI bootstrap. Thêm ma trận chuyển nhãn 5×5 man_k→semi_k gộp 12 scorer trên S7 (đếm, dạng "<10"), và tỉ lệ chuyển theo 3 đích {a_e, m_e, khác}. | `t11_E4.json`, `TableE4_transition.csv` |
| **E1** | Regression to the mean có tạo ra HA3/S2 không? | Null đơn giản: với mỗi epoch, lấy p_man(e) (phân bố vote thủ công). Mỗi replicate r (R = 2,000, seed 42): sinh phiên 1 và phiên 2 độc lập, mỗi phiên 12 vote ~ Multinomial(12, p_man(e)) (giữ số vote hợp lệ thật của epoch nếu < 12). Chọn S7* trên **phiên 1 giả** đúng như S7 (đa số ≥7, a_e ≠ m_e*, bỏ hoà). Tính Δf*, Δg* trên S7* (phiên 2 − phiên 1). Biến thể 2 (thận trọng hơn): mỗi replicate rút p(e) ~ Dirichlet(counts_man(e) + 0.5) rồi mới sinh hai phiên. Báo: mean, 2.5%, 97.5%, 99.9% của null cho Δf, Δg và cho S10; p mô phỏng = (#{null ≥ quan sát}+1)/(R+1); kích thước S7* trung bình. | `t11_E1.json`, `FigE1_null_data.csv` |
| **E2** | Chấp nhận mặc định (omission) hay đổi chủ động (commission)? | Với từng scorer k, trên tất cả epoch phân tích: (a) P(semi_k = a_e). Trên epoch man_k ≠ a_e: (b) acceptance = P(semi_k = a_e), retention = P(semi_k = man_k), third = P(semi_k ∉ {a_e, man_k}). (c) Như (b) nhưng chỉ trong S7. (d) Như (b) tách theo epoch manual unanimous-trừ-k (11 người còn lại cùng nhãn man_k, tức người chấm rất tự tin) và còn lại. (e) Đối chứng: trên epoch man_k = a_e, P(semi_k ≠ a_e) (tỉ lệ sửa khỏi máy). Báo 12 giá trị, median [min, max], và pooled. | `t11_E2.json`, `TableE2_per_scorer.csv` |
| **E13** | Bao nhiêu phần κ tăng do mọi người cùng giữ nhãn máy? | Epoch U = mọi vote semi hợp lệ = a_e. Tính κ cặp trung bình và Fleiss κ của phiên manual và semi **trên cùng tập epoch không thuộc U**; báo cả |U|. | `t11_E13.json` |
| **E6** | Tác động lâm sàng | Cho mỗi scorer × phiên và cho auto, mỗi PSG: TST (phút), SE (%), sleep latency (từ đầu bản ghi tới epoch ngủ đầu), WASO, REM latency (từ sleep onset), N1, N2, N3, REM (phút và % TST). Epoch không hợp lệ: bỏ, ghi số. Báo theo PSG: (i) SD giữa 12 scorer, manual vs semi; (ii) |mean semi − auto| so với |mean manual − auto|; (iii) theo scorer×PSG (60 cặp): D_k = |semi_k − auto| − |man_k − auto|, Wilcoxon signed-rank (60 cặp, kèm cảnh báo không độc lập theo PSG) và số PSG có median D < 0. | `t11_E6.json`, `TableE6_hypnogram.csv` |
| **E3b** | Model mức người có cho cùng kết luận Part B? | M3 = YASA SleepStaging (pip `yasa` trong env `pn`, ghi version; kèm `mne`, `lightgbm` sẵn có). Inference-only trên 5 PSG PSG-IPA: EEG C4-M1 (nếu không có thì C3-M2; ghi kênh dùng), EOG E1-M2, EMG cằm; tín hiệu đúng như file gốc (YASA tự resample). Lấy `predict_proba` 5 lớp, căn epoch đúng với 5,111 epoch phân tích (kiểm số epoch, độ lệch thời gian = 0). Tính: κ vs đa số manual, κ_LOO (trung bình 12), F1 từng lớp, H_model (log2, xác suất thô), HB1 ΔAUROC, HB3, S4, HB4, ρ(H_model, H_man) — dùng đúng hàm của T09, không viết lại công thức. Gắn nhãn competence: human-level nếu κ_LOO ∈ [0.727, 0.877], nếu không là below/above. | `t11_E3b.json` |
| **E7** | S4 có vững trước giới hạn ΔH ≤ H_man? | Lặp S4 (M2, M1, M3) với: (i) chỉ epoch H_man > 0; (ii) outcome ΔH/H_man trên epoch H_man > 0; (iii) chia H_man thành 5 bin theo phân vị trong từng PSG, Spearman(ΔH, H_model) trong từng bin rồi gộp Fisher-z DL qua PSG×bin. | `t11_E7.json` |
| **E8** | Trong S7, model đứng về phía nào thì vote chạy ra sao? | Chia S7 theo argmax M2: = m_e / = a_e / khác; báo n và Δf, Δg từng nhóm (bootstrap CI). Lặp với M3 nếu có. | `t11_E8.json` |
| **E9** | S7 nằm ở biên giới stage nào? | Cross-tab m_e × a_e trên S7 (đếm, "<10"), Δf theo từng cặp có n ≥ 20. | `TableE9_S7_pairs.csv` |
| **E10** | Ổn định khi bỏ một PSG? | Jackknife leave-one-PSG-out cho HA1, HA2, HA3, S2, HA4 (Hodges–Lehmann trên 12 scorer với 4 PSG), HB3, S4 (M2): báo min, max của 5 ước lượng và có đổi dấu không. | `t11_E10.json` |
| **E5** | Đa số 12 người mong manh đến đâu? | 1,000 lần chia ngẫu nhiên 12 scorer manual thành 2 nhóm 6; tỉ lệ epoch hai nhóm có đa số khác nhau (bỏ hoà), theo tertile H_man và trong S7. | `t11_E5.json` |
| **E11** | Dữ liệu cho forest plot HA4 | Mỗi scorer: Δκ_auto, Δκ_LOO, hiệu D_k, CI bootstrap theo PSG-block (như T07). | `FigE11_data.csv` |
| **E12** | Khoảng cách tới chuyển stage | Trong S7: khoảng cách (epoch) từ e tới chuyển stage gần nhất của hypnogram auto, nhóm {0–1, 2–5, >5}; Δf, Δg từng nhóm. | `t11_E12.json` |

## 2. Script và lệnh

- `src/analysis_t11.py` (E1, E2, E4, E5, E6, E8–E13), `src/yasa_t11.py` (E3b, E7 cho M3), `directives/run_t11.py --preflight-only | --run --preflight-reviewed | --yasa`, `directives/test_t11_synthetic.py` (dữ liệu tổng hợp nhỏ: kiểm E1 cho null không có hiệu ứng thật thì Δf quan sát nằm trong null; E2 với scorer luôn giữ nhãn máy cho acceptance = 1; E6 với hypnogram biết trước cho TST/SE/latency đúng).
- Cài YASA (chỉ env `pn`): `conda run -n pn python -m pip install yasa` → in version yasa, mne, lightgbm. Nếu cài làm đổi version numpy/scipy/torch/lightgbm đang dùng: **DỪNG**, báo Director, không chạy tiếp.
- Đọc nhãn từng scorer và auto bằng đúng loader của T06/T07 (không viết parser mới). Tín hiệu PSG-IPA cho YASA đọc từ `data_raw/psg-ipa/1.0.0/Sleep_stages/`.
- Cuối cùng: `cache/t11/t11_registry.json` (khoá phẳng như T10, kèm SHA nguồn), `directives/t11_manifest.sha256`.

## 3. Cổng nghiệm thu (in PASS/FAIL)

1. Tái lập: từ cùng loader, Δf(S7) = 0.209, Δg = −0.193, |S7| = 494, |S10| = 146, κ cặp 0.765/0.815 (lệch ≤ 0.001).
2. E4: Δf + Δg + Δo = 0 (|sai| < 1e-9).
3. E1: null replicate đầu tiên tái lập được với seed 42; báo |S7*| trung bình.
4. E2: với mỗi scorer, acceptance + retention + third = 1.
5. E6: tổng phút các stage + phút W = thời lượng hợp lệ; auto TST tính 2 lần cho cùng kết quả.
6. E3b: số epoch YASA khớp 5,111 sau căn; xác suất mỗi epoch cộng = 1; không có epoch PSG-IPA nào trong dữ liệu huấn luyện của YASA (ghi rõ YASA huấn luyện trên NSRR theo tài liệu gói; không kiểm được bằng code → ghi là giả định).
7. Không file nào trong T01–T10 bị đổi SHA.

## 4. REPORT (chỉ số tổng hợp)

Trạng thái, SHA-8 hai script, version yasa/mne, PASS/FAIL 1–7, và các dòng:
`E4: dO pooled [CI], per-PSG` · `E1: null mean/97.5%/99.9% cho Δf, Δg (2 biến thể), p_sim` · `E2: median[min,max] acceptance, retention, third (tất cả / S7 / tự tin)` + `P(semi=auto)` + tỉ lệ sửa khỏi máy · `E13: |U|, κ cặp & Fleiss man/semi trên non-U` · `E6: mỗi tham số: SD man vs semi (5 PSG), số PSG |semi−auto| < |man−auto|, Wilcoxon 60 cặp p` · `E3b: kênh, κ, κ_LOO, competence, F1 N1/REM, HB1, HB3, S4, HB4` · `E7: 3 biến thể × 3 model` · `E8, E9, E10, E5, E12: số chính` · Holm theo quy ước (b) · cảnh báo.

---

## Phụ lục — Ma trận xử lý ý kiến phản biện (Director)

| Ý kiến | Quyết định | Cách xử lý |
|---|---|---|
| M1/DA-2 RTM trong S7 | Làm | E1 + E4; 3 câu Methods, 1 câu Results, dòng Table 2, hình phụ |
| D1/DA-1 omission vs commission | Làm | E2 + E13; đoạn Results mới; câu cơ chế trong Discussion (review §5.5) |
| EIC-1/E6 tác động lâm sàng | Làm | E6; bảng mới + đoạn Results + 2 câu Discussion |
| P1/DA-4 model yếu, 1 seed | Làm một phần | **Không** multi-seed (quyết định của Tuan, giữ 1 seed, ghi trong Limitations). E3b YASA (M3) inference-only |
| M2 độ phủ CI với 5 cluster | Làm | E10 jackknife + 1 câu thừa nhận trong Limitations |
| M3/DA-6 quy ước p | Làm | Báo cả hai quy ước; bảng dùng (b), ghi chú quy ước preregistered |
| M4 S4 bị chặn | Làm | E7 |
| M5 HB2 overfit | Làm | 1 câu trong Results/Limitations |
| D2 thành phần S7 | Làm | E9 bảng |
| D3/DA-3 house style, order | Làm | Đoạn Limitations/Discussion (review §5.4) + E5 |
| D4 văn liệu human factors | Làm | Thêm Skitka 1999, Parasuraman & Manzey 2010 (kiểm DOI trước khi thêm) |
| P2 HB4 bỏ phí | Làm | E8 |
| P3 khuyến nghị giao diện | Làm | Câu cụ thể (review §5.6) |
| EIC-2 tiêu đề "pulls" | Quyết sau T11 | Giữ nếu E1 cho Δf quan sát vượt 99.9% null và E2 cho acceptance đáng kể ở epoch người chấm tự tin; nếu không đổi thành "shifts" |
| EIC-4 hai mục availability, placeholder GitHub | Làm | Gộp thành "Data and code availability"; URL điền khi có repo (T11R) |
| DA-5 timestamp không công khai | Tuan làm | Đưa kế hoạch + SHA256 lên OSF/Zenodo trước khi nộp, ghi rõ "deposited retrospectively with hashes" (không có bằng chứng thời gian độc lập ngoài manifest SHA và file mtime) |
| Minor: Table 1 dòng All, "Unanimous (%)", lý do "<10", định nghĩa ambiguous, caption Fig 1 và Fig 4a, nhắc S7 trong caption Table 2 | Làm | Ở bản v0.5 |
| `\bibliography{cas-refs}` | Không phải lỗi | Overleaf của Tuan dùng `cas-refs.bib`; gói PC sẽ đổi `refs.bib` → `cas-refs.bib` cho khớp |
| Phiên bản AASM của HMC | Làm nếu tra được | Chỉ ghi khi có nguồn |

Sau khi có REPORT T11, Director viết bản thảo v0.5 (một lần, gồm mọi sửa ở trên) và vẽ hình phụ mới bằng `figures_director.py`.
