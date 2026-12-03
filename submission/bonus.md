# Báo cáo Bonus — Ngày 19 (Data-Centric AI)

## ⭐ So sánh C (`v1 + đêm giả`) với A (`D19-v1`) và B (`D19-v2`) trên lát tối

Trong thử nghiệm mở rộng (`RUN_C = True`), mô hình **C** được huấn luyện trên `D19-v1` cộng thêm `27` khung ban ngày làm tối nhân tạo (`lam_toi`, cùng số lượng với `27` khung thật từ pool ở `D19-v2`, nhưng không tốn suất gán nhãn). Tất cả cùng chạy theo `GIAO_THUC` cố định (`yolo26n.pt`, `imgsz=640`, `epochs=15`, `seed=0`, `conf=0.25`) và đo trên cùng tập test niêm phong (`test_sha: 85e9b4cd...`).

### 1. Bảng số liệu đối chiếu

| Mô hình | `mAP50_tat_ca` | `mAP50_sang` | `mAP50_toi` | `recall_toi` | `recall_nguoi_toi` | `fp_moi_khung_toi` | `fp_nguoi_moi_khung_toi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A · D19-v1** | 0.297 | 0.298 | 0.296 | 0.334 | 0.294 | 16.000 | 8.667 |
| **B · D19-v2 (thêm 27 khung thật từ pool)** | **0.304** | **0.301** | **0.313** | **0.347** | 0.299 | **13.714** | 8.976 |
| **C · v1 + 27 khung đêm giả (`lam_toi`)** | 0.293 | 0.292 | 0.300 | 0.343 | **0.303** | 15.952 | 9.405 |

### 2. Nhận xét kết quả
- **So với A (`D19-v1`):** C giúp cải thiện nhẹ trên lát tối (`mAP50_toi`: `0.296 → 0.300`, `recall_toi`: `0.334 → 0.343`, `recall_nguoi_toi`: `0.294 → 0.303`), nhưng làm giảm nhẹ hiệu năng lát sáng (`mAP50_sang`: `0.298 → 0.292`) và toàn test (`mAP50_tat_ca`: `0.297 → 0.293`), đồng thời báo động giả trên lát tối vẫn rất cao (`fp_moi_khung_toi = 15.952`, `fp_nguoi_moi_khung_toi` tăng từ `8.667` lên `9.405`).
- **So với B (`D19-v2`):** B vượt trội C rõ rệt về độ chính xác chung và độ sạch dự đoán trên lát tối: `mAP50_toi` của B đạt **`0.313`** (cao hơn C `0.300` tới `+0.013`), `mAP50_tat_ca` đạt **`0.304`** (cao hơn C `0.293` tới `+0.011`), `recall_toi` cao hơn (`0.347` vs `0.343`), và đặc biệt `fp_moi_khung_toi` giảm mạnh xuống **`13.714`** (so với `15.952` của C). C chỉ nhỉnh hơn B một chút ở `recall_nguoi_toi` (`0.303` vs `0.299`) nhưng phải đánh đổi bằng nhiều dự đoán người giả hơn (`9.405` vs `8.976` FP/khung).

### 3. Vì sao "đêm giả" thay được một phần nhưng không thay được đêm thật?
- **Phần thay được:** Phép `lam_toi` làm giảm độ sáng của ảnh ban ngày, giúp mô hình bớt phụ thuộc vào mức sáng cao và tăng khả năng phát hiện vật thể ở độ tương phản thấp, nhờ đó kéo nhẹ `recall_toi` và `recall_nguoi_toi` của C lên so với A.
- **Phần không thay được:** `lam_toi` chỉ giảm sáng **đồng đều** trên khung cảnh ban ngày nên không tái tạo được **khoảng cách miền (domain gap)** của ảnh đêm thật: các nguồn sáng điểm mạnh (đèn đường, đèn pha/hậu xe gây chói lóa), độ tương phản cục bộ cực gắt giữa vùng sáng đèn và bóng tối đen đặc, ám màu vàng/trắng của đèn nhân tạo, và nhiễu cảm biến vùng tối. Vì không được học các đặc trưng đêm thật này, C tạo ra nhiều dự đoán giả ở vùng tối (`fp_moi_khung_toi = 15.952`, `fp_nguoi_moi_khung_toi = 9.405`) và đạt `mAP50_toi` lẫn `mAP50_tat_ca` kém hơn hẳn mô hình B học từ ảnh đêm thật chọn qua chính sách K.
