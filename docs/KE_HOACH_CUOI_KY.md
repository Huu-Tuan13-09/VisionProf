# Kế hoạch cuối kỳ VisionProf

> Dành cho cả nhóm: Võ Trần Anh Quân (TV1), Trương Công Trí (TV2), Phạm Hữu Tuân (TV3).
> Kế hoạch này kế thừa [huong_phat_trien.md](huong_phat_trien.md) của Tuân. Nó cắt bớt phạm vi, sửa vài điểm sai, và buộc mọi phần vào một câu chuyện chung.
> Không đặt hạn chót. Nhóm đi theo **giai đoạn**: mỗi giai đoạn có mức "đạt" đo được và một cổng soát, qua cổng mới sang giai đoạn sau.
> Chỉ Quân có GPU riêng (RTX 4060 Laptop). Trí và Tuân chạy Colab T4. Việc đã chia theo ràng buộc này (mục 5, 8).

---

## 1. Thầy nhận xét gì ở giữa kỳ, cuối kỳ trả lời thế nào

| Nhận xét giữa kỳ | Gốc của vấn đề | Cuối kỳ làm gì |
|---|---|---|
| "Làm có vẻ rời rạc, không liên quan gì tới nhau" | Mỗi người một mức đo, một thí nghiệm, 6 câu hỏi đứng riêng, 8 mô hình rải đều | Cả bài trả lời **một câu hỏi trung tâm**, đi qua **một vòng khép kín** đo → giải thích → chẩn đoán → tối ưu → đo lại, trên **3 mô hình nòng cốt** dùng chung cho cả 3 người |
| "Tập trung vào phần cứng, doanh nghiệp cần phân tích và tối ưu phần cứng, tối ưu vận hành" | Giữa kỳ dừng ở "chậm ở layer nào", chưa nói phần cứng bị phí ở đâu và sửa xong được bao nhiêu | Đi xuống tầng **kernel và bộ nhớ**, đo trần thật của máy, theo dõi **đường đi của dữ liệu** từ đĩa tới GPU, rồi **chứng minh bằng số đo trước → sau** rằng mỗi cách tối ưu lấy lại được bao nhiêu ms, ảnh/giây, Jun/ảnh |

## 2. Câu hỏi trung tâm

> **Khi chạy suy luận trên GPU, phần cứng đang bị phí ở đâu, vì sao, và mỗi cách tối ưu lấy lại được bao nhiêu?**

CH1–CH6 của giữa kỳ giữ làm **nền**. Cuối kỳ thêm 4 câu hỏi nối tiếp nhau; câu sau dùng kết quả của câu trước:

| CH | Người chính | Câu hỏi | Dùng kết quả của |
|---|---|---|---|
| **CH7** | TV1 | Thời gian GPU đi vào loại kernel nào (Tensor Core, CUDA core thường, chuyển layout, phép từng phần tử)? Mỗi layer đạt bao nhiêu % **trần đo thật** của máy? | CH1 |
| **CH8** | TV2 | Bao nhiêu % thời gian GPU **ngồi chờ CPU gửi lệnh**? CUDA Graphs, `channels_last`, `torch.compile` lấy lại được bao nhiêu ms, ảnh/giây, Jun/ảnh, và sau bao nhiêu lần gọi thì **hòa vốn** chi phí biên dịch? Kết quả đầu ra có giữ nguyên không? | CH7, CH3, CH4 |
| **CH9** | TV3 | Dữ liệu đi từ đĩa → RAM → PCIe → VRAM mất bao nhiêu, ngoài mô hình (tiền xử lý, NMS, optimizer) phí bao nhiêu, và tối ưu lấy lại bao nhiêu? Bộ luật có **tự phát hiện đúng** các điểm nghẽn ở CH7–CH9 không? | CH5, CH6, CH7, CH8 |
| **CH10** | Cả nhóm, Quân chạy máy | Các kết luận trên còn đúng trên **GPU thế hệ khác** (RTX 4060 Laptop, kiến trúc Ada) không? | CH7–CH9 |

## 3. Ba mô hình nòng cốt, mỗi mô hình là một ca nghiên cứu

Cả 3 người đo **cùng 3 mô hình** này. 5 mô hình còn lại chỉ giữ ở phụ lục.

| Ca | Mô hình | Điểm lạ đã thấy trong số liệu giữa kỳ (đã kiểm trong `results/`) | Câu hỏi của ca |
|---|---|---|---|
| A | **ResNet-50** | Trên T4 ở batch 1, FP16 đo cả mô hình **6.88 ms, chậm hơn FP32 (5.96 ms)**. Trong khi đó tổng thời gian GPU tính ở FP16 chỉ 3.35 ms so với 5.68 ms ở FP32: khoảng một nửa thời gian GPU ngồi chờ. Ở batch 32, `layer2.1.conv2` đạt **114%** trần FP32 lý thuyết | FP16 lẽ ra nhanh hơn, vì sao lại chậm? Tensor Core có được dùng không? Vì sao một layer "vượt trần"? |
| B | **YOLOv8n** | 41% thời gian nằm ngoài mô hình (CH6). FP16 đo cả mô hình 9.76 ms, trong khi GPU chỉ tính 3.88 ms | Pipeline thật phí ở đâu, từ lúc đọc ảnh tới lúc ra khung? Đưa tiền xử lý và NMS lên GPU lấy lại được bao nhiêu? |
| C | **BERT-base** | Linear chiếm 95% (CH1), FP16 tăng tốc tốt (CH4) | Ca **đối chứng**: mô hình đã dùng tốt phần cứng thì các tối ưu trên còn giúp gì không? |

**Đổi so với giữa kỳ: dùng trọng số đã train và dữ liệu thật** cho 3 mô hình này.
- Trọng số: ResNet-50 của torchvision, YOLOv8n của Ultralytics, `bert-base-uncased` của HuggingFace.
- Dữ liệu: vài trăm ảnh thật cho ResNet-50 (bộ nhỏ như Imagenette), bộ `coco128` cho YOLOv8n, vài trăm câu SST-2 cho BERT.
- Tốc độ phần mô hình gần như không đổi, nhưng có hai lợi:
  1. NMS của YOLO chạy trên số khung thật, nên số đo ca B mới đáng tin. Giữa kỳ phải ghi hạn chế này.
  2. Kiểm được tối ưu có làm sai kết quả không (T2.6).

Mỗi ca đi trọn vòng ở mục 4. Báo cáo và slide kể theo **ca**, không kể theo người: mỗi ca có phần của cả 3 người nối tiếp nhau.

## 4. Vòng khép kín

```mermaid
flowchart LR
    M["① Đo sạch mức Model<br/>(TV2)"] --> L["② Phân rã Layer → Kernel<br/>đặt lên Roofline đo thật (TV1)"]
    L --> P["③ Phân rã Giai đoạn<br/>đường đi dữ liệu, pipeline (TV3)"]
    P --> D["④ Luật chẩn đoán<br/>chỉ ra nghẽn, gợi ý cách sửa (TV3)"]
    D --> O["⑤ Áp dụng tối ưu<br/>A/B có kiểm định (TV2, TV3)"]
    O --> R["⑥ Đo lại cả 3 mức<br/>bảng trước → sau, kiểm kết quả đầu ra"]
    R -.->|"nghẽn mới lộ ra"| L
```

Ví dụ ca A chạy hết vòng:
1. TV2 đo: FP16 chậm hơn FP32.
2. TV1 chỉ ra: GPU tính FP16 nhanh hơn khoảng 1.7 lần, phần thua là do chờ CPU gửi lệnh. Ngoài ra chỉ x% thời gian kernel chạy trên Tensor Core, phần còn lại là chuyển layout NCHW ↔ NHWC.
3. Luật của TV3 tự bật cảnh báo "nghẽn do gửi lệnh" và "Tensor Core dùng ít", gợi ý CUDA Graphs và `channels_last`.
4. TV2 áp dụng hai gợi ý, đo lại: ms, ảnh/giây, Jun/ảnh trước → sau; kiểm đầu ra trên ảnh thật vẫn khớp.
5. TV1 đo lại mức kernel: kernel chuyển layout biến mất chưa, % Tensor Core tăng bao nhiêu.

## 5. Phần cứng và cách chạy Colab

| Máy | Ai dùng | Dùng để | Ghi chú |
|---|---|---|---|
| **Colab T4** (Turing, sm_75) | Cả 3 người | Máy chính của mọi thí nghiệm | Theo [huong_phat_trien.md](huong_phat_trien.md), Colab không cho đọc hardware counter (`ERR_NVGPUCTRPERM`) và không khóa được xung nhịp; giai đoạn 0 kiểm lại. Không có BF16, FP8 phần cứng |
| **RTX 4060 Laptop** (Ada, sm_89) | Chỉ Quân | CH10; thử đọc hardware counter | Có BF16, FP8 Tensor Core, L2 cache lớn hơn T4 nhiều. Thông số thật lấy từ bước đo trần (T1.2), không chép từ trang quảng cáo |
| CPU laptop, Colab CPU | Như giữa kỳ | Đối chứng | Không mở rộng thêm |

**Quy tắc chạy Colab**, vì Colab miễn phí có thể ngắt giữa chừng và không phải lúc nào cũng cấp được T4:
- Mọi thí nghiệm chạy bằng **một lệnh script trong repo**, không viết logic đo trong notebook. Notebook chỉ có các bước: clone repo, cài, chạy lệnh, chép kết quả.
- Script **tự bỏ qua cấu hình đã có kết quả**: Colab ngắt thì chạy lại đúng lệnh cũ, nó làm tiếp phần còn thiếu.
- Mỗi cấu hình xong là ghi ngay vào Google Drive, không đợi chạy hết.
- Chia lượt chạy thành khối ngắn (mỗi khối một mô hình). Đừng gom cả ma trận vào một phiên dài.
- Script nào cũng có cờ `--device` để Quân chạy lại y nguyên trên RTX 4060. Trí và Tuân **không cần máy của Quân**: viết script và chạy trên T4, Quân chạy bản RTX 4060.

## 6. Giao thức đo chung

Mọi người đo theo đúng giao thức này, để số của 3 người ghép được vào một bảng.

1. **Tách lượt đo** như giữa kỳ: số ms, ảnh/giây chỉ lấy từ lượt **không gắn hook, không gắn profiler**. Lượt có hook hoặc `torch.profiler` chỉ để phân rã tỷ lệ.
2. **Warmup 15 vòng, đo 50 vòng**, báo P50 và P99. Riêng `torch.compile` và CUDA Graphs: warmup tới khi biên dịch xong, ghi riêng thời gian biên dịch.
3. **A/B xen kẽ trong cùng một phiên Colab**: A-B-A-B, ít nhất **3 vòng** mỗi bên. Báo trung vị chênh lệch kèm khoảng tin cậy 95% bootstrap (dùng lại `src/analyzer/ab_testing.py`). Chỉ kết luận "nhanh hơn" khi khoảng tin cậy không chứa 0. Riêng các so sánh chính của 3 ca: chạy lại thêm ở **một phiên Colab khác** để chắc kết quả không phụ thuộc một máy ảo.
4. **Thời gian GPU ngồi chờ** = 1 − (thời gian GPU bận lấy từ trace kernel) ÷ (P50 đo sạch ở bước 1). Không lấy mẫu số từ lượt có profiler, vì profiler làm CPU gửi lệnh chậm đi nên số chờ sẽ bị phóng to.
5. **Ghi trạng thái GPU mỗi lượt**: xung nhịp SM, nhiệt độ, cờ throttle (NVML). Lượt có throttle thì đánh dấu và chạy lại, không bỏ âm thầm.
6. **Năng lượng**: ưu tiên bộ đếm năng lượng tích lũy của NVML (`nvmlDeviceGetTotalEnergyConsumption`), lấy hiệu trước/sau. Nếu máy không hỗ trợ (có thể xảy ra ở GPU laptop hoặc máy ảo Colab), tính bằng **tích phân công suất lấy mẫu mỗi 100 ms**, chạy ít nhất 10 giây mỗi lượt, và ghi rõ đang dùng cách nào. Cả hai cách đều không được thì ghi `null`, bỏ chỉ số Jun/ảnh của máy đó, không ước đoán.
7. **Kiểm kết quả đầu ra** mỗi biến thể so với bản FP32 eager, trên dữ liệu thật:
   - ResNet-50 và BERT: tỷ lệ dự đoán trùng với bản FP32;
   - YOLOv8n: mAP trên `coco128`.
8. **Ghi phiên bản**: PyTorch, CUDA, cuDNN, driver vào `env.json`. Một bảng so sánh chỉ dùng số cùng phiên bản.
9. Thư mục kết quả mới: `results/{device}/{model}/TN8/{config}_{variant}/`, với `variant` ∈ `eager`, `channels_last`, `cuda_graph`, `compile`, `cuda_graph+channels_last`.

## 7. Dữ liệu dùng chung (hợp đồng giữa 3 người)

Thống nhất ở giai đoạn 0. Đổi tên cột sau đó phải báo cả nhóm.

| File, trường | Ai ghi | Ai đọc | Nội dung |
|---|---|---|---|
| `hw_calibration.json` (mỗi máy) | TV1 | TV1, TV3 | Trần đo thật: GFLOP/s FP32, FP16 Tensor Core; GB/s ở các kích thước dữ liệu (thấy bậc L2 → DRAM); ngưỡng sàn CUDA Event |
| `kernels.csv` | TV1 | TV1, TV2, TV3 | Mỗi kernel: layer cha (ở `eager`), tên kernel, nhóm (`tensor_core`, `cuda_core_gemm`, `winograd`, `layout`, `elementwise`, `other`), thời gian bắt đầu, thời lượng |
| `layer_meta.json` thêm `tensor_core_pct`, `layout_pct` | TV1 | TV2, TV3 | % thời gian kernel theo nhóm |
| `summary.json` thêm `variant`, `gpu_idle_pct`, `compile_s`, `energy_j_per_sample`, `energy_method`, `fps_per_watt`, `sm_clock_mhz_p50`, `throttled`, `output_match` | TV2 | TV3 | Số vận hành của từng cấu hình |
| `phases.csv` thêm `cpu_ms`, `gpu_ms`, `overlap_ms` | TV3 | TV3 | Thời gian từng giai đoạn trên CPU và trên GPU, và phần chạy chồng lên nhau |

## 8. Việc của từng người

Quy tắc chung: mỗi file dưới 300 dòng, mỗi người chỉ sửa trong thư mục mình phụ trách (xem `CLAUDE.md`). Mỗi việc có test, và `python3 scripts/verify_rules.py` phải chạy sạch.

Phần **lõi** là các việc không đánh dấu: làm xong lõi là đủ một đồ án mạnh. Việc đánh dấu ➕ là **mở rộng**, chỉ làm khi lõi đã qua cổng giai đoạn 3.

### 🟧 TV1 · Quân · `src/layer/` · trả lời CH7 · có RTX 4060

| Mã | Việc | Đạt khi |
|---|---|---|
| T1.1 | Sửa `flops.py`: byte tính **theo từng lần gọi** (module dùng chung như ReLU của ResNet, SiLU của YOLO không lấy trung bình các lần gọi); Embedding chỉ tính số hàng được tra; view (không có kernel) 0 byte. In-place **vẫn tính đọc + ghi**, vì kernel vẫn đọc rồi ghi đủ mọi phần tử (khác `activation_mb` của `memory.py`, nơi in-place không tạo bộ nhớ mới) | Test cho từng trường hợp; không còn layer vượt 100% vì đếm sai. Layer elementwise nhỏ vượt trần DRAM vì dữ liệu nằm trong L2 là cache hit thật, để T1.2, T1.5 xử lý. Đã xong: nhánh `fix/tv1-flops-per-call-bytes` |
| T1.2 | Viết `hw_calibrate.py`: đo trần tính bằng GEMM lớn (FP32, FP16) và băng thông bằng phép chép với kích thước tăng dần; đo ngưỡng sàn CUDA Event | Chạy trên T4, RTX 4060, CPU; đo lại 3 lần lệch nhau < 5%; đường băng thông theo kích thước thấy rõ bậc L2 → DRAM |
| T1.3 | **Ánh xạ layer → kernel** bằng `torch.profiler` ở biến thể `eager`: gắn `record_function` theo tên layer trong hook, gom kernel về layer cha, phân nhóm kernel theo tên. Bộ quy tắc phân nhóm soát tay trên trace mẫu của cả T4 và RTX 4060 | Tổng thời gian kernel mỗi layer khớp thời gian CUDA Event của layer đó ±10%; có `tensor_core_pct` cho 3 mô hình × FP32, FP16; **xác nhận hoặc bác** giả thuyết Winograd cho layer 114% bằng tên kernel thật |
| T1.4 | Hàm dùng chung `gpu_busy_ms(trace)`: hợp các khoảng kernel trong một vòng, viết sẵn cho TV2 dùng | Có test với trace giả có kernel chồng nhau |
| T1.5 | `roofline.py`: Roofline đúng `precision` của lượt đo, hai mái tính (FP32, FP16 Tensor Core) từ `hw_calibration.json`. Layer "vượt trần" thì ghi rõ đang dùng **FLOP danh nghĩa** (công thức Conv thường) và lý do thật lấy từ T1.3, không báo hiệu suất vô lý | Không còn layer nào > 100% mà không kèm lý do; dữ liệu đủ cho TV3 vẽ |
| T1.6 | Đo lại mức kernel sau tối ưu (vòng ⑥): ở `channels_last`, `compile`, `cuda_graph` chỉ phân nhóm **theo kernel**, không gán về layer | Bảng kernel trước → sau cho 3 ca: % chuyển layout, % Tensor Core, số kernel mỗi vòng |
| T1.7 | **Chạy bản RTX 4060** của mọi script lõi (của cả nhóm) cho CH10 | Có thư mục `results/rtx4060_laptop/` đủ 3 ca; báo kèm nhiệt độ, xung nhịp |
| T1.8 ➕ | Nsight Compute trên RTX 4060 (giới hạn **1 buổi** thử ở giai đoạn 0; không được thì bỏ). Nếu được: lượng dữ liệu thật qua L2 và DRAM cho top-5 kernel ca A, để vẽ **mái L2** bằng số đo thật | Roofline nhiều tầng chỉ vẽ ở máy đo được counter; T4 chỉ có mái DRAM |
| T1.9 ➕ | `TorchDispatchMode` bắt phép toán dạng hàm (phép cộng shortcut, `torch.cat`) | Phần thời gian không thuộc layer nào giảm từ 4–10% xuống dưới 2% |

### 🟦 TV2 · Trí · `src/model/`, `src/zoo/`, `configs/`, `scripts/` · trả lời CH8 · Colab

| Mã | Việc | Đạt khi |
|---|---|---|
| T2.1 | Mở rộng `resources.py`: xung nhịp SM và bộ nhớ, % bộ điều khiển bộ nhớ, nhiệt độ, cờ throttle, năng lượng theo mục 6.6; tính `energy_j_per_sample`, `fps_per_watt` | Chạy được trên T4 (và RTX 4060 khi Quân chạy); chỉ số không hỗ trợ thì `null`, không làm hỏng lượt đo |
| T2.2 | Thêm `variant` vào `benchmark.py`: `eager`, `channels_last`, `cuda_graph`, `compile`, `cuda_graph+channels_last`; ghi `compile_s`. Thêm cờ `--device`, tự bỏ qua cấu hình đã có kết quả | Mỗi biến thể chạy được trên T4; Colab ngắt giữa chừng thì chạy lại tiếp được |
| T2.3 | `zoo/`: nạp **trọng số đã train** và **dữ liệu thật** cho 3 mô hình nòng cốt (mục 3) | Cùng một lệnh chạy được cả trọng số ngẫu nhiên (để so với giữa kỳ) và trọng số đã train |
| T2.4 | Chạy **TN8** trên T4 theo ma trận rút gọn (bên dưới), theo giao thức A/B mục 6 | Bảng trước → sau có khoảng tin cậy; trả lời được "FP16 chậm hơn ở ResNet-50 batch 1 có đảo ngược được không" |
| T2.5 | Tính `gpu_idle_pct` theo mục 6.4 (dùng `gpu_busy_ms` của T1.4) cho mọi cấu hình TN8 | Ca A, FP16 batch 1 khớp chiều với số đã thấy ở mục 3 (khoảng một nửa thời gian chờ) |
| T2.6 | **Kiểm kết quả đầu ra** mọi biến thể (mục 6.7) và tính **điểm hòa vốn**: số lần gọi = `compile_s` ÷ (thời gian eager − thời gian biến thể) | Bảng: biến thể nào giữ đúng kết quả, sau bao nhiêu lần gọi thì đáng biên dịch |
| T2.7 | `env.py`: ghi kiến trúc GPU, phiên bản cuDNN, driver, tập lệnh CPU, backend BLAS | `env.json` của mọi lượt mới có đủ trường |
| T2.8 ➕ | INT8 trên T4 | Chỉ làm khi lõi qua cổng |

**Ma trận TN8 rút gọn** (khoảng 45 cấu hình, chia khối mỗi mô hình một phiên Colab):

| Mô hình | Độ chính xác | Batch | Biến thể |
|---|---|---|---|
| ResNet-50, YOLOv8n | FP32, FP16 | 1, 32 | `eager`, `channels_last`, `cuda_graph`, `compile`; thêm `cuda_graph+channels_last` ở FP16 batch 1 (ca A, ca B) |
| BERT-base | FP32, FP16 | 1, 32 | `eager`, `cuda_graph`, `compile` (không có `channels_last` vì không có Conv) |

Batch 8 chỉ chạy `eager`, để nối với CH4 của giữa kỳ.

### 🟩 TV3 · Tuân · `src/phase/`, `src/analyzer/`, `src/dashboard/` · trả lời CH9 · Colab

| Mã | Việc | Đạt khi |
|---|---|---|
| T3.1 | `PhaseTimer` đo **cả hai đồng hồ**: CPU (thời gian CPU bận ở giai đoạn đó) và GPU (CUDA Event), ghi thêm phần chạy chồng lên nhau. Giữ chế độ cũ có `synchronize()` làm đối chứng | Chế độ cũ và mới cho cùng tổng thời gian vòng ±5%; chế độ mới chỉ ra được phần CPU và GPU chạy song song |
| T3.2 | **Đường đi dữ liệu** ca B (YOLOv8n, ảnh thật `coco128`): đọc đĩa → giải mã → tiền xử lý → chép sang GPU → mô hình → NMS. So bộ nhớ thường với `pin_memory` + `non_blocking`; tiền xử lý và NMS trên CPU với trên GPU (`torchvision.ops.nms`) | Có % từng chặng trước → sau (giữa kỳ: 41% ngoài mô hình); kết quả phát hiện khớp bản CPU |
| T3.3 | TN6 bản 2: `AdamW` thường, `foreach`, `fused`; có và không có `autocast` | Thời gian optimizer và cả bước train trước → sau, có khoảng tin cậy |
| T3.4 | Nhóm luật phần cứng **RH-01…RH-05**: nghẽn do gửi lệnh, Tensor Core dùng ít, throttle, năng lượng kém, layer "vượt trần" cần giải thích. Mỗi gợi ý trỏ tới thí nghiệm A/B chứng minh nó. Viết trước bằng dữ liệu mẫu, có số TN8 thật thì chạy lại | Mỗi luật có test với ít nhất 1 ca bật đúng và 1 ca không bật; trên toàn bộ TN8: luật gợi ý cách nào thì cách đó phải thực sự nhanh hơn theo A/B |
| T3.5 | Dashboard: sửa Roofline (đang lấy cứng trần FP32 ở `layer_charts.py:71`) sang trần đo thật đúng `precision`; thêm trang **"Ca nghiên cứu"** hiện vòng ①→⑥ và bảng trước → sau của từng ca | Chọn một ca là thấy đủ 3 mức, chẩn đoán, tối ưu và kết quả trên một trang |

### Cả nhóm

| Mã | Ai dẫn | Việc |
|---|---|---|
| C1 | Tuân | Báo cáo và slide kể theo 3 ca (mục 3), mỗi ca đi trọn vòng (mục 4). Mỗi phần kết bằng một câu chuyển sang mức kế tiếp |
| C2 | Trí | Bảng **khuyến nghị vận hành** cuối bài: với mỗi mô hình và mỗi GPU, cấu hình tốt nhất theo độ trễ, theo ảnh/giây, theo Jun/ảnh, kèm điểm hòa vốn |
| C3 | Quân | Đọc bài báo ở mục 12 (đọc bản gốc trước khi trích); soát chéo số liệu cả bài trước khi nộp |

### Khối lượng sau khi cân

| Người | Việc lõi | Phần khó nhất | Phụ thuộc người khác |
|---|---|---|---|
| Quân | 7 | Ánh xạ kernel (T1.3), chạy toàn bộ bản RTX 4060 (T1.7) | Cần script của Trí, Tuân để chạy T1.7 |
| Trí | 7 | Biến thể `cuda_graph`, `compile` và chạy TN8 (T2.2, T2.4) | Cần `gpu_busy_ms` của Quân (T1.4, việc nhỏ, làm sớm) |
| Tuân | 5 + dẫn báo cáo | Đồng hồ CPU, GPU (T3.1), đường đi dữ liệu (T3.2), dashboard | Cần số TN8 cho T3.4: trong lúc chờ, viết luật bằng dữ liệu mẫu |

## 9. Các giai đoạn và cổng soát

| Giai đoạn | Việc | Cổng soát (cả nhóm cùng xem) |
|---|---|---|
| **0 · Chuẩn bị** | Thống nhất mục 6, 7; T1.1; T1.4; thử Nsight Compute trên RTX 4060 (tối đa 1 buổi); kiểm trên Colab: bộ đếm năng lượng NVML, `torch.compile` chạy được trên T4, quyền đọc counter | Hợp đồng dữ liệu chốt; biết chắc chỉ số nào đo được trên máy nào |
| **1 · Nền đo** | T1.2, T1.3, T2.1, T2.2, T2.3, T2.7, T3.1, T3.2 (bản trước tối ưu), T3.3 (bản trước tối ưu) | Có `hw_calibration.json` của 2 GPU; `kernels.csv` của 3 ca; các biến thể chạy ra kết quả; test xanh |
| **2 · Tối ưu và đo lại** | T2.4, T2.5, T2.6, T3.2, T3.3 (bản sau tối ưu), T1.5, T1.6 | Bảng trước → sau của 3 ca có khoảng tin cậy và kiểm đầu ra; mọi kết luận "nhanh hơn" có kiểm định |
| **3 · Chẩn đoán và so GPU** | T3.4, T1.7 | Luật bật đúng chỗ; trả lời được CH10. **Xong giai đoạn này là xong phần lõi** |
| **4 · Tổng hợp** | T3.5, C1, C2, C3; mở rộng ➕ nếu còn sức | Dashboard và slide kể trọn 3 ca; tập dượt trình bày |

## 10. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Colab ngắt phiên hoặc không cấp được T4 | Quy tắc chạy Colab ở mục 5: script tự làm tiếp, lưu Drive từng cấu hình, chia khối nhỏ |
| Hook đo layer không chạy bên trong CUDA Graphs; `torch.compile` gộp nhiều layer thành một kernel | Phân rã theo layer chỉ làm ở `eager`; biến thể tối ưu báo theo kernel và theo cả mô hình (T1.6). Đây là giới hạn của phép đo, ghi rõ trong báo cáo |
| Không đọc được bộ đếm năng lượng | Dùng tích phân công suất (mục 6.6); không được nữa thì bỏ Jun/ảnh ở máy đó, không ước đoán |
| Không đọc được hardware counter (cả T4 lẫn RTX 4060) | Roofline chỉ có mái DRAM, ghi rõ AI tính theo lượng dữ liệu lý thuyết; mái L2 thành phần mở rộng |
| Colab đổi phiên bản PyTorch giữa các phiên | Ghi `env.json` mỗi lượt; một bảng so sánh chỉ dùng số cùng phiên bản |
| Laptop GPU tự hạ xung khi nóng | Ghi xung nhịp, nhiệt độ mỗi lượt; cắm sạc; chạy xen kẽ A/B |
| Làm lan man lại thành rời rạc | Việc nào không phục vụ 3 ca ở mục 3 thì vào phần mở rộng ➕ |

**Ngoài phạm vi**: dự đoán hiệu năng cho GPU không có trong tay, nhiều GPU, auto-tuner tự chọn cấu hình (để ở phần hướng phát triển của báo cáo).

## 11. Làm chung trên Git, tránh xung đột

Repo: <https://github.com/Huu-Tuan13-09/VisionProf>. Từ giai đoạn 0, cả nhóm làm theo các luật sau:

1. **Không push thẳng lên `main`.** Mỗi việc một nhánh, tạo từ `main` mới nhất, tên `<loại>/<tvX>-<việc>`, ví dụ `feat/tv1-hw-calibrate`, `feat/tv2-tn8-variants`, `fix/tv3-roofline-fp16`. Xong việc thì mở Pull Request; **một người khác trong nhóm xem** rồi mới merge (PR #7 của Tuân đã làm đúng cách này).
2. **Chỉ sửa thư mục của mình:**

   | Người | Được sửa |
   |---|---|
   | Quân | `src/layer/`, `tests/` của phần layer, `results/rtx4060_laptop/`, `hw_calibration.json`, `kernels.csv` |
   | Trí | `src/model/`, `src/zoo/`, `configs/`, `scripts/`, `results/*/*/TN8/` |
   | Tuân | `src/phase/`, `src/analyzer/`, `src/dashboard/`, `results/*/*/TN6/`, `results/*/*/TN7/` |

3. **File dùng chung** (`src/core/`, `requirements.txt`, `.gitignore`, `README.md`, kế hoạch này): báo nhóm trước khi sửa, sửa trong **một PR riêng, nhỏ**, không trộn với việc khác. Đổi hợp đồng dữ liệu ở mục 7 cũng làm theo cách này, cả 3 người đồng ý mới merge.
4. **Trước khi mở PR:** `git fetch origin && git rebase origin/main`, chạy `python3 scripts/run_tests.py` và `python3 scripts/verify_rules.py`. Có xung đột thì **người mở PR tự gỡ** trên nhánh của mình. Không bao giờ `git push --force` lên `main`.
5. **Kết quả chạy trên Colab:** chép từ Google Drive về máy rồi commit từ máy. **Không lưu token GitHub trong notebook Colab.**
6. **File lớn không vào Git:** trace profiler thô, ảnh, dữ liệu tải về, trọng số. Để chúng trên Drive; Git chỉ giữ file tóm tắt (`.csv`, `.json` nhỏ). Ở giai đoạn 0, Quân thêm `results/**/trace*.json` và `data/` vào `.gitignore` (theo mục 3, đây là PR riêng).
7. **Commit** theo Conventional Commits, có mã việc: `feat(layer): T1.2 đo trần GEMM và băng thông`.

## 12. Bài báo nên đọc thêm

Đọc bản gốc trước khi trích; số liệu chỉ lấy từ bài.

| Bài | Dùng cho |
|---|---|
| Yang, Kurth, Williams, *Hierarchical Roofline analysis for GPUs*, 2020 | T1.5, T1.8: Roofline nhiều tầng bộ nhớ trên GPU, và vì sao cần đo lượng dữ liệu thật ở mỗi tầng |
| Jia và cộng sự, *Dissecting the NVIDIA Turing T4 GPU via Microbenchmarking*, 2019 | T1.2: cách đo trần và số đo tham chiếu của T4 |
| Lavin, Gray, *Fast Algorithms for Convolutional Neural Networks*, CVPR 2016 | T1.3, T1.5: vì sao Winograd làm Conv 3×3 "vượt trần" khi tính bằng FLOP danh nghĩa |
| Ansel và cộng sự, *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024 | T2.2, T2.6: `torch.compile` gộp kernel thế nào, chi phí biên dịch |
| Schwartz và cộng sự, *Green AI*, CACM 2020 | T2.1, C2: vì sao báo năng lượng cạnh độ trễ |
