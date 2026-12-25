# Phát hiện bất thường dưới thay đổi chiếu sáng – MVTec AD 2 (`wallplugs`)

Mã nguồn thực nghiệm cho Chuyên đề nghiên cứu tổng quan *"Nghiên cứu phương pháp tổng quát hóa miền cho phát hiện bất thường hình ảnh dưới sự thay đổi về điều kiện chiếu sáng"* (Nguyễn Mạnh Hải, TDTU).

## Nội dung

So sánh 3 pipeline dùng chung backbone WideResNet50-2 (ImageNet), chạy 10 seed (0–8 và 42):

| Mô hình | Mô tả |
|---|---|
| **M1** | Feature `layer2` + memory bank kNN (4.096 vector ngẫu nhiên), không huấn luyện |
| **M2** | RD4AD rút gọn (bottleneck 1×1), huấn luyện trên ảnh good |
| **M3** | M2 + ColorJitter khi huấn luyện |

Kỹ thuật **NFAD** (chiếu bỏ không gian nhiễu sáng, không cần huấn luyện lại) được thử trên M2/M3 với k ∈ {2, 8}, chế độ `full` và `dual`.

## Tệp

- `WResNet50_MVTecAD2_3Models_NFAD_10Seeds_clean.ipynb`: notebook chính (cấu hình ở mục 1).
- `mvtec_ad2_wallplugs_wrn50_10seed_v2.csv`: kết quả từng seed, mô hình, điều kiện sáng và phương pháp.

## Cách chạy

1. Tải danh mục `wallplugs` của [MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2) lên Google Drive.
2. Mở notebook trên Google Colab, bật GPU (T4 là đủ).
3. Sửa 2 đường dẫn ở cell cấu hình: `DATA_ROOT` (dữ liệu) và `CKPT_DIR` (checkpoint, kết quả trung gian).
4. Chạy toàn bộ từ trên xuống (*Run all*).

Yêu cầu: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `Pillow` (đã có sẵn trên Colab).

## Cấu hình chính

Ảnh 512×512, batch 4, 50 epoch, Adam (lr 1e-3, cosine), ngưỡng ảnh = phân vị 95% của `validation/good`, đánh giá toàn bộ pixel (`PIX_STRIDE = 1`).

## Chỉ số

Image AUROC, Pixel AUROC, **AU-PRO₀.₀₅** (chuẩn MVTec AD 2), SegF1, FPR/TPR tại ngưỡng 95%, Drift. Kèm t-test ghép cặp giữa các seed.

## Kết quả tóm tắt (trung bình 10 seed, toàn tập `test_public`)

| Mô hình | Image AUROC (%) | AU-PRO₀.₀₅ (%) |
|---|---|---|
| M1 | 64,21 | 14,49 |
| M2 | 69,34 | 17,77 |
| M3 | 66,34 | 17,46 |

AU-PRO của M2/M3 giảm khoảng 8–11 điểm ở các điều kiện shift_1–3 (đèn rọi góc thấp). NFAD chỉ cải thiện nhỏ, ColorJitter chưa cho thấy lợi ích có ý nghĩa thống kê. Chi tiết xem báo cáo.

## Lưu ý

- Chỉ dùng `test_public` để báo cáo. `test_private*` không có nhãn nên không dùng.
- SegF1 là F1 tối ưu quét theo ngưỡng trên tập test, **khác** SegF1 ngưỡng cố định của bài gốc MVTec AD 2, không so sánh trực tiếp được.
- Seed `prev` (checkpoint train trước đó) được ghi nhận là seed 42.
- Kết quả M2/M3 từng seed được lưu thành `res2_*.csv` trên Drive và **nạp lại** nếu đã có. Muốn đánh giá lại từ đầu, xóa các file này (giữ lại file `.pt`).
- Chạy từ đầu (huấn luyện 20 mô hình) mất khoảng nửa ngày GPU (ước tính). Nếu đã có checkpoint và CSV thì chạy lại nhanh hơn nhiều.
- `torch.backends.cudnn.benchmark = True` nên các lần huấn luyện lại có thể lệch nhẹ ở chữ số thập phân.
