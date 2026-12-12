# Kế hoạch làm đẹp slide cuối kỳ (8/12/2026; Quân duyệt "làm cho xong" 9/12, đã làm 9/12)

Nguồn: Quân chê "một màu, đơn giản, không nổi bật; toàn chữ, thiếu ảnh"; hỏi cỡ chữ, bố cục, nội dung đủ chưa, phần thừa. Đo trên bản 6cff769 (29 trang, chụp 1280×720) + Neon chấm (`~/.cache/xuong-phim/agy_trong/visionprof/cham_neon2.json`).

## Đo hiện trạng
| Hạng mục | Số đo |
|---|---|
| Chữ mỗi trang (trừ lời nói) | 104–255 từ; 8 trang trên 180 từ (8, 9, 11, 14, 19, 27, 28, 24) |
| Ảnh thật | 1 ảnh (dashboard trang 23, chữ trong ảnh không đọc được) |
| Trang không có hình nào | 2, 3, 4, 5, 7, 9, 15, 16, 17, 19, 22, 24 |
| Chữ < 16 px | trang 8 (166 từ, nhỏ nhất 11 px), 9 (179 từ), 10 (150), 11 (94), 14 (80), 20 (76) |
| Cỡ chữ thân bài | lệch 15–27 px giữa các trang do khung tự phóng 0,75–1,3 |
| Nhãn "Bước n/6" | nhảy 1→2→5→6→3→4→5 vì đã xếp lại người nói |
| Màu biểu đồ | mỗi phần một kiểu (xanh+đỏ / xanh thép+nâu / xanh xám+nâu) |

## Mức "đạt" (đo được, máy kiểm trong chup.py)
1. Trang chính ≤ 90 từ trên màn (phụ lục được dày hơn); chi tiết dời sang lời nói.
2. Không chữ nào < 16 px; chú thích chân ≥ 14 px; thân bài một cỡ chung (khung phóng chỉ 0,95–1,1).
3. Mỗi trang chính có ít nhất 1 hình (biểu đồ, sơ đồ hoặc ảnh thật).
4. Một bảng màu nghĩa cho mọi biểu đồ: xám = trước/chạy thường, cam = phí/chờ, xanh cobalt = sau tối ưu.
5. Vẫn 9/8/7 trang, mỗi người nói liền một mạch; không trang nào tràn; test, verify_rules xanh.

## Việc làm
**A. Màu, độ nổi bật (Codex sửa khung.py, bieu_do.py):** bìa, 3 trang mở phần (mỗi người một trang nền tối có tên, vai trò, câu hỏi phần mình) và trang cảm ơn dùng nền navy đậm; trang nội dung giữ nền sáng nhưng có dải màu người nói ở mép, thẻ số lớn (KPI) cho kết quả chính của mỗi ca A, B, C, tô nền dòng khuyến nghị trong bảng. Bỏ "Bước n/6", thay bằng "Phần 1/3 · Trí · mức Model".
**B. Ảnh thật từ project (Claude dựng script từ dữ liệu, không ảnh minh họa bịa):**
- Dòng thời gian GPU thật một vòng ResNet FP16 batch 1 (từ `variant_kernels.csv.gz`): chạy thường 9,3 ms mà GPU chỉ bận 1,9 ms; CUDA Graph + channels_last còn 2,3 ms. Dùng ở bìa (dải mờ) và trang 6, 15.
- Ảnh dữ liệu thật trang 4: 1 ảnh Imagenette, 1 ảnh COCO có khung, 1 câu SST-2.
- Ảnh COCO có khung phát hiện CPU vs GPU đặt cạnh nhau (trang 20, "khung giữ nguyên").
- Roofline thật (điểm layer dưới mái) trang 11; dashboard cắt cận cảnh RH-01 trang 23.
- Sơ đồ kiến trúc VisionProf (hook → bộ thu → results/ → bộ luật → dashboard).
**C. Chữ (Hydrogen rút gọn, Claude soát số):** mỗi trang còn 1 tiêu đề + tối đa 3 ý ngắn; bỏ mã nội bộ khỏi tiêu đề (CH10, TN8, T1.2…) hoặc giải nghĩa một lần.
**D. Nội dung, giữ 9/8/7:**
- Trí: gộp 2+3 thành "Giữa kỳ → cuối kỳ: một vòng đo khép kín"; chỗ trống thành trang **kiến trúc VisionProf** (đang thiếu).
- Quân: trang 12 (BatchNorm xóa L2) xuống phụ lục; thêm trang **dòng thời gian GPU trước/sau** (ảnh mạnh nhất của bài).
- Tuân: trang 22 (huấn luyện) xuống phụ lục; thêm trang **tổng hợp 3 ca trước → sau** đặt trước kết luận.
- Thêm trang cảm ơn / hỏi đáp (không tính vào 9/8/7).

## Thứ tự, cổng soát
1. Ảnh B (script, ảnh chụp) → 2. Codex khung A → 3. Hydrogen chữ C, D → 4. Claude soát số, chạy chup.py đo 5 mức đạt, xem tờ ảnh → 5. Neon chấm lại → 6. PDF, commit, Artifact.

## Kết quả 9/12 (đo bằng chup.py, máy kiểm mức đạt)
- 34 trang: 27 chính (Trí 1–9, trang chuyển 10, Quân 11–18, trang chuyển 19, Tuân 20–26, cảm ơn 27) + 7 phụ lục; không trang nào tràn.
- Không còn chữ < 16 px (chú thích ≥ 14 px), kể cả chữ trong hình. Ảnh thật: dòng thời gian kernel (bìa, trang 15), ảnh Imagenette, coco128 có khung YOLOv8n thật (trang 4, 22; anh_that.py), Roofline điểm (12), kiến trúc (3), dashboard cắt cận (24).
- Chữ mỗi trang chính 47–141 âm tiết (trước 104–255); 7 trang còn > 90: 2, 4, 9, 18, 21, 25, 26 (bảng, kết luận). Trang 9, 17, 18, 26 là bảng hoặc chữ, không có hình.
- Lời nói (Hydrogen viết, Claude soát số): Trí 8:51, Quân 8:13, Tuân 7:41.

## Vòng 2 (9/12, Quân: "làm xong cho tôi luôn")
- Mọi trang chính đều có hình: thanh dữ liệu trong ô bảng (trang 9, 17), nhãn Giữ/Đổi/Bác + biểu đồ tiền xử lý CPU (18), kết luận thành 3 thẻ (26).
- Hydrogen rút chữ trang 2, 4, 21, 25, 26; Claude trả lại ý bị mất (chạy thường, lúc biên dịch, giữa kỳ). Còn > 90 âm tiết: 2 (100), 4 (95), 9 (95), 18 (103), 21 (137, 5 thẻ luật), 25 (97).
- Neon chấm lại (`cham_neon3.json`): màu 7, hình 7, chữ 7, bố cục 6, nội dung 8, thừa 7. Đã sửa lỗi thật nó bắt: dòng thời gian s15 vẽ vòng dài bất thường (GPU bận 81%, lệch bảng 57%) → hàng dài đúng P50, số bận lấy từ bảng; nhãn đỉnh Roofline mất vì `.replace(".", ",", 1)` đổi nhầm tọa độ y; nhãn mái đè điểm; chú thích mái L2 (trung vị 4–16 MB) khác đỉnh 1,47 TB/s; hệ số 2,67× là tỉ số trung bình còn ms là trung vị; số A/B cùng phiên khác TN8 đo riêng. Không theo: dời trang luật ra sau tối ưu (vòng đo đặt luật trước tối ưu), chụp lại dashboard toàn màn (chữ quá nhỏ khi chiếu).
- Sửa thêm: thẻ RH-04 ghi "0 lỗi" mà có 6 cảnh báo; ảnh Imagenette bị cắt mất xe; tiêu đề trang 25 ngắt giữa "1,4–3,4".

## Vòng 3 (9/12, Quân: "tiếp tục")
- Rút chữ trang 2 (100 → 90), 4 (95 → 88), 9 (95 → 89, tên mô hình gộp ô), 18 (103 → 91), 25 (97 → 90), 21 (137 → 124). Hydrogen đề xuất (`rut_chu4_out.json`) nhưng phần lớn cụt kiểu điện tín ("50 cấu hình: 3 đúng, 2 lỗi đo"), Claude chỉ lấy câu còn đủ ý, tự bớt từ đệm. Bảng dày (dense) bỏ thụt lề cột đầu.
- Cố ý giữ trên 90: trang 18 (bảng 4 kết luận × 2 GPU, 91) và trang 21 (5 thẻ luật, 124). Mỗi thẻ luật cần tên, số lỗi/cảnh báo và một dòng bằng chứng; bớt nữa thì mất bằng chứng.

## Vòng 4 (9/12, Quân hỏi "tiêu đề có dài quá không, trình bày chuẩn chưa")
- Luật tiêu đề: một câu kết luận, tối đa ~15 chữ, tối đa một con số; số còn lại để lời nói đọc. Hydrogen viết lại 21 tiêu đề (`tieu_de_v4_out.json`), Claude sửa 6 lỗi cứng: trang 9 gộp sai "batch lớn cần channels_last" (batch 8 chạy thường), trang 22 mất ý "khung giữ nguyên", trang 26 lặp thẻ Bài học. Đo: tiêu đề trang nội dung trung bình 16,6 → 13 chữ, dài nhất 22 → 15; tiêu đề 2 dòng 17 → 10 trang.
- Ngắt dòng: `text-wrap: balance` không biết từ ghép tiếng Việt (đã ngắt "số ⏎ liệu", "lý ⏎ do", "đổi ⏎ layout"). Tiêu đề 2 dòng ghi điểm ngắt bằng `|`; khung bọc mỗi đoạn thành `span.seg` (inline-block, đoạn dài vẫn tự xuống dòng nên không tràn).
- Bố cục: trang 2 số bước lớn theo màu người làm + đường vòng 6 → 1; trang 16, 25 thêm thanh trước (xám) / sau (xanh) trong thẻ số (`khung.pair_bar`); trang 24 chụp lại dashboard ở cửa sổ 1000 px (trước 1550), chữ trên slide to hơn ~1,3 lần, chỉ giữ thẻ RH-01. Bìa bỏ chữ thừa "phần cứng" để tiêu đề còn 2 dòng.
- Không đổi: khung đặt nội dung sát tiêu đề (không canh giữa), nên trang 2, 24 vẫn còn chỗ trống dưới.

## Kiểm A/B ca C (12/12, Quân: "làm nốt")
- Thêm 2 cặp A/B xen kẽ cùng phiên trên RTX 4060, mỗi cặp 10 vòng, 0 vòng hạ xung (`ab_them.py --bo-da-co`, chạy qua `dieuhanh chay-nang`):
  - BERT FP16 batch 1 chạy thường → CUDA Graph: 5,70 → 2,24 ms (2,54×), chênh 3,46 ms, khoảng tin cậy 95% 3,17–3,95 ms. TN8 đo riêng ra 10,59 → 2,15 ms (4,9×): lượt chạy thường của TN8 chậm bất thường.
  - BERT batch 1 FP32 → FP16: 7,45 → 6,90 ms, khoảng tin cậy −1,61–2,10 ms chứa 0. Câu cũ "FP16 chậm hơn FP32 (10,59 so với 8,41 ms)" không đứng vững; sửa thành "FP16 không nhanh hơn FP32", khớp ca A (trang 18).
- Sửa theo số đo: trang 7 (thẻ CUDA Graph, câu nghịch lý, chú thích nguồn), trang 25 (ca C dùng cặp CUDA Graph thay cặp torch.compile vốn hạ xung cả 10 vòng; tiêu đề 1,4–3,4 → 2,5–3,4 lần), lời nói trang 7, 25, 26.
