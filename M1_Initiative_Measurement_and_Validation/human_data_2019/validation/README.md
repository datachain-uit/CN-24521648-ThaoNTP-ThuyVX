# T4 · Kiểm định dữ liệu Human–Human Overcooked 2019

**M1 · Thùy · 01/01/2027** · [Notebook Kaggle đã chạy](notebooks/Validation_Human_Data.ipynb) · [Hướng dẫn chuyển đổi](samples/Gui_Thao.md) · [Mẫu 4 layout](samples/sample_Thao.json)

**Kết luận.** Có thể phát lại 68 ván trên ZSC-Eval old. Cách chia sẵn có 22/40 ID ở cả TRAIN và TEST khi gộp bốn layout. Nhóm cần tách theo cặp trên toàn bộ layout nếu muốn đánh giá khả năng tổng quát hóa sang người chưa gặp. [Phương án chia cho NCKH](results/manifest.csv) đã qua kiểm tra giao ID và ván. **Trạng thái đề xuất, chưa khóa cho huấn luyện.**

## 1. Nguồn và đơn vị phân tích

Dữ liệu chính là bản 2019 đã làm sạch trong [HumanCompatibleAI/overcooked_ai tại 739950a](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06/src/human_aware_rl/static/human_data/cleaned). Ba tệp `2019_hh_trials_{all,train,test}.pickle` chứa pandas DataFrame. Chỉ lấy bốn layout trong bảng dưới, loại `random3`. [Danh sách commit và SHA-256](results/sources.json) cho phép kiểm tra đúng phiên bản.

Mỗi dòng là một bước chung của hai người. Khóa là `(trial_id, cur_gameloop)`. Lấy hợp của `player_0_id` và `player_1_id` trước khi tính giao giữa các tập. [Mã chuyển đổi dữ liệu cũ](https://github.com/HumanCompatibleAI/overcooked_ai/blob/739950a079cdaed5a44fcc662efc40244c205d06/src/human_aware_rl/human/human_data_forward_compat.py) tạo ID từ cặp và vị trí. Số ID phản ánh định danh có trong tệp, chưa xác minh được danh tính ngoài đời giữa các phiên ghép cặp.

## 2. Cách chia có sẵn

| Layout | Tên old | Ván | ID | ID train | ID test | ID chung | Bước |
|---|---|---:|---:|---:|---:|---:|---:|
| Forced Coordination | random0 | 12 | 24 | 18 | 6 | 0 | 14.375 |
| Coordination Ring | random1 | 18 | 36 | 26 | 10 | 0 | 21.589 |
| Asymmetric Advantages | unident_s | 19 | 38 | 28 | 10 | 0 | 22.793 |
| Cramped Room | simple | 19 | 38 | 28 | 10 | 0 | 22.801 |
| **Gộp bốn layout** | | **68** | **40** | **36** | **26** | **22** | **81.558** |

Cùng một ID có thể thuộc TRAIN ở layout này và TEST ở layout khác. Ví dụ, TRAIN của Forced Coordination giao TEST của Coordination Ring ở 4 ID. Tính lại hợp và giao trên toàn bộ dữ liệu để tránh đếm lặp. Xem [thống kê](results/summary.csv) và [ma trận giao ID](results/overlap.csv).

[Carroll và cộng sự, NeurIPS 2019, mục 4.2](https://proceedings.neurips.cc/paper_files/paper/2019/file/f5b1b89d98b7286673128a5fb112cb9a-Paper.pdf) chia quỹ đạo chung trước khi tách góc nhìn từng người. [Mã tái lập cũ](https://github.com/HumanCompatibleAI/human_aware_rl/blob/55c37ae04e77f867cf452a0df4c98642d2034027/human_aware_rl/human/process_dataframes.py#L125-L155) chia gần nửa theo worker đại diện từng layout. [Mã cập nhật](https://github.com/HumanCompatibleAI/overcooked_ai/blob/739950a079cdaed5a44fcc662efc40244c205d06/src/human_aware_rl/human/process_dataframes.py#L265-L309) chia theo trial riêng từng layout với tỷ lệ train mặc định 70%. [Đối chiếu hai bản](results/legacy.csv) cho thấy 31/30 ván train/test ở bản cũ và 50/18 ở bản cập nhật. Không gộp hai nguồn.

## 3. Cấu trúc và phát lại

- [21 trường](results/schema.csv) không có giá trị thiếu. TRAIN nối TEST khớp ALL sau khi lọc và sắp thứ tự. Không phát hiện khóa bước trùng, bước bị thiếu hoặc bản sao nguyên ván theo chuỗi state, action và reward đã chuẩn hóa. Chưa kiểm tra gần trùng.
- Mỗi ván dài 1.136–1.204 bước. Dùng `cur_gameloop` vì `state["timestep"]` luôn bằng 0. Đọc state bằng JSON và joint action bằng `ast.literal_eval`. Giữ chỉ số người chơi thống nhất. Tổng reward từng ván bằng điểm cuối.
- Phát lại với [ZSC-Eval old tại f940869](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95/zsceval/envs/overcooked/overcooked_ai_py). Cả 81.558 trạng thái trước hành động khớp về vị trí, hướng, vật cầm, vật trên bản đồ và trạng thái súp đã chuẩn hóa. Tổng sparse reward của hai agent bằng 4 lần reward lưu ở mọi bước. Giữ riêng hai thang điểm.
- [Bộ trích xuất M1](../../event_extraction/src/event_extractor.py) ở commit `61c804f` chạy trên các cặp trạng thái mô phỏng liên tiếp. [Kết quả từng ván](results/replay.csv) ghi nhận 0 bước sai số sự kiện cơ sở theo người, loại và vật so với bộ đếm môi trường. Chưa kiểm chứng độc lập trạng thái sau bước cuối, handoff suy ra, nhãn subtask hay độ tin cậy của initiative.

## 4. Phương án NCKH

Chỉ áp dụng nếu nhóm chưa khóa tập dự trữ và chưa dùng phần dự trữ để chọn phương pháp. Chia 20 cặp theo độ phủ layout, sắp thứ tự bằng hàm băm cố định trong từng nhóm rồi gán cả cặp vào một tập. Mỗi ID chỉ xuất hiện trong một cặp ở phiên bản này. Không dùng điểm số hoặc nhãn để phân bổ.

| Vai trò | Cặp | ID | FC | Ring | AA | Cramped Room | Tổng ván |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 10 | 20 | 6 | 9 | 10 | 9 | 34 |
| validation | 3 | 6 | 2 | 3 | 3 | 3 | 11 |
| human_test | 3 | 6 | 2 | 3 | 3 | 3 | 11 |
| hproxy | 4 | 8 | 2 | 3 | 3 | 4 | 12 |

[Thống kê](results/nckh_counts.csv) · [Sáu phép kiểm tra](results/nckh_overlap.csv) đều có 0 ID chung và 0 ván chung. Nếu nhóm duyệt phương án này, nối theo `trial_id` và lọc `nckh_split` trước khi tách người hoặc tạo cửa sổ. `source_split` chỉ dùng đối chiếu. Không đưa ID, mã cặp hay tổng điểm cuối ván vào đặc trưng.

- **H1 trên người** — Đo độ tin cậy giữa hai nửa hành vi của cùng người sau khi khóa bộ đo. Ghi NA nếu thiếu cơ hội quyết định.
- **H2a** — So B1 và B2 trên cùng ví dụ của human_test sau khi khóa cấu hình. Chỉ dùng thông tin quan sát được đến thời điểm dự đoán. Tính chênh lệch NLL ghép cặp và lấy mẫu lại theo cặp người chơi. Với 2 cặp FC và 3 cặp mỗi layout chính còn lại, khoảng tin cậy có thể rất thiếu ổn định.
- **BC** — Huấn luyện trên train, chọn checkpoint bằng validation tách ID.
- **Hproxy** — Giữ riêng tới giai đoạn 2. Không dùng để chọn đặc trưng, ngưỡng M1 hoặc mô hình phát triển.

Cramped Room là đối chứng scripted trong E1a. Nếu chỉ dùng dữ liệu người trên ba layout chính, số ván lần lượt là 25, 8, 8 và 8.

## 5. Tái lập

1. Mở notebook trong kernel mới, bật Internet và chạy tuần tự 7 ô mã trên CPU. Kaggle đã chạy với Python 3.13.18, pandas 2.3.3 và NumPy 2.1.3. Notebook kiểm tra SHA-256 trước khi đọc pickle và mã từ các nguồn đã ghim.
2. Kiểm tra các phép khẳng định và bảng kết quả. Thư mục làm việc có `NCKH_T4/` và `NCKH_T4.zip`. Mã nguồn tải về nằm trong `T4_sources/`.
3. Đối chiếu 9 tệp CSV/JSON trong [results](results/) và tệp JSON trong [samples](samples/). Mẫu gồm 12 bước từ train đã thay ID ván và bỏ ID người, chỉ dùng kiểm thử định dạng. Không đưa cache, pickle hoặc ZIP vào Git.

Bản kiểm tra độc lập chạy lại 7 ô mã của notebook bằng Python 3.12, pandas 2.2.3 và NumPy 2.3.5. Cả 10 tệp kết quả trùng từng byte với bản xuất từ Kaggle.
