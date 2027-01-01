# Decision Opportunity trong Overcooked old

M1 bước 1 · Thảo · Tập phát triển

Theo phụ lục M0 §1.1–1.2, xét cơ hội lựa chọn nhiệm vụ bổ trợ sau khi hoàn thành hoặc bỏ việc, khi đối tác thay đổi nhiệm vụ hoặc khi hai người tranh chấp ô hay vật. Loại trường hợp bị ép bởi layout. Detector dùng [Event Extractor](../event_extraction), trạng thái hiện tại và lịch sử đến thời điểm xét.

## Kiểm tra trên 12 episode

Mỗi episode gồm 400 bước, chia thành 8 cửa sổ không chồng lấn, mỗi cửa sổ 50 bước. Cửa sổ của cặp được tính khi ít nhất một người có cơ hội. Nếu không có cơ hội, số đếm là 0 và bằng chứng hành vi là NA.

| Layout | Đối tác | Tổng cửa sổ | Có cơ hội | Tỷ lệ |
|---|---|---:|---:|---:|
| Forced Coordination | Scripted | 8 | 5 | 62,50% |
| Coordination Ring | Scripted | 8 | 7 | 87,50% |
| Asymmetric Advantages | Scripted | 8 | 4 | 50,00% |
| Forced Coordination | SP | 24 | 24 | 100% |
| Coordination Ring | SP | 24 | 24 | 100% |
| Asymmetric Advantages | SP | 24 | 24 | 100% |
| **Tổng** | | **96** | **88** | **91,67%** |

Cả ba layout đều có cơ hội. Có 593 lượt theo từng người, tương ứng 446 bước theo cặp. Các bước liên tiếp chưa được gộp thành quyết định độc lập. Riêng P0 ở FC có 0/32 cửa sổ theo quy tắc hiện tại vì có tối đa một loại việc khả thi mỗi bước và không đủ bằng chứng chờ hoặc nhường. Chưa thể suy ra P0 thụ động.

- [Bảng tổng hợp](results/summary.csv) · [Theo layout](results/by_layout.csv) · [Theo đối tác](results/by_partner.csv) · [Theo người](results/by_agent.csv)
- [Theo episode](results/episodes.csv) · [Theo bước](results/timesteps) · [Theo cửa sổ](results/windows.csv) · [Cửa sổ thiếu bằng chứng](results/no_opportunity.csv)
- [Kiểm thử 7/7](results/tests.log) · [Sơ đồ 10 ca](results/review.html) · [Phiếu đã duyệt](results/review.csv) · [Trạng thái sau duyệt](results/status.json)

## Kiểm tra thủ công

Seed 2027. Lấy ngẫu nhiên một ca dương tính mỗi nhóm layout × đối tác rồi lấy thêm 4 ca không hoàn lại. Người nghiên cứu xác nhận từng ca sau khi xem giải thích có AI hỗ trợ. Cả 10 ca đều PASS. AI tổng hợp lý do. Đây là kiểm tra mẫu Dev, chưa đo tỷ lệ bỏ sót hay độ chính xác tổng thể. analysis.log ghi trạng thái PENDING lúc chạy trước khi duyệt.

## Chạy lại

Import [notebook](notebooks/Decision_Opportunity_Dev.ipynb) vào Kaggle, bật Internet và chọn Run All. Notebook tải mã và dữ liệu theo [cấu hình](config.json), dựng lại 3 kịch bản cố định và đọc 9 trajectory MAPPO self-play. Phiếu mới để trống cho bước duyệt thủ công.

[Mã detector](src/opportunity.py) kiểm tra các đích tiếp cận được và suy luận nhiệm vụ theo vật cầm, hướng nhìn và đường đi. Bốn cờ khởi xướng, phản ứng, nhường và duy trì có thể trùng nhau. Khi xét chờ, hai người cần có đích chung cho cùng công việc. Bản Dev bỏ qua tín hiệu nhường ở bước đặt vật lên quầy để hạn chế nhầm chuyển đồ với tranh chấp. Các quy tắc này có thể bỏ sót lựa chọn. Chưa khóa ngưỡng cho H1 trên tập Scripted Dev riêng.
