# Dữ liệu mẫu cho bộ chuyển đổi Overcooked 2019

Mở `sample_Thao.json` để xem 3 bước liên tiếp quanh một tương tác cho từng layout. Mẫu lấy từ train của phương án NCKH và bỏ ID gốc. Chỉ dùng để kiểm thử bộ đọc. Dữ liệu gốc là pandas DataFrame đã pickle, khác với bản JSON minh họa.

| layout_name trong file | Tên nhóm | ZSC-Eval old |
|---|---|---|
| random0 | forced_coordination | random0 |
| coordination_ring | coordination_ring | random1 |
| asymmetric_advantages | asymmetric_advantages | unident_s |
| cramped_room | cramped_room | simple |

## Cách đọc một dòng

- Khóa dòng là `(trial_id, cur_gameloop)`. Sắp xếp trong từng ván, bắt đầu từ 0. Bỏ `Unnamed: 0`. Không dùng `state["timestep"]` vì luôn bằng 0. Không lấy đầu ván kế làm trạng thái cuối ván trước.
- Trong pickle, `state` là chuỗi JSON trước hành động. Dùng `json.loads`. Trong mẫu, nó đã được giải mã. Hai phần tử `players[i]` chứa vị trí (x,y), hướng và vật đang cầm. `objects` ghi vật trên bản đồ. Đối với súp, dùng số và loại nguyên liệu trong `_ingredients`, đổi `cooking_tick` âm thành 0 khi chuyển sang bộ ba (loại, số lượng, tick) của old.
- `player_0_id`, `player_1_id` là ID theo vị trí trong cặp. `player_0_is_human` và `player_1_is_human` đều đúng. Giữ cùng chỉ số giữa ID, state và action. Không đưa ID vào đặc trưng.
- `joint_action_raw` trong mẫu là chuỗi `joint_action` gốc. Đọc bằng `ast.literal_eval` do có nháy đơn. Đổi vector thành tuple và INTERACT thành interact. Trong JSON, tuple hiển thị dưới dạng mảng. Chỉ số 0 ứng với người 0, chỉ số 1 ứng với người 1. Ví dụ [[0,-1],[1,0]] là người 0 đi lên và người 1 đi phải.
- Thứ tự action của ZSC-Eval old là lên (0,−1), xuống (0,1), phải (1,0), trái (−1,0), đứng yên (0,0), tương tác. Dùng Action.ACTION_TO_INDEX của đúng môi trường đích.
- `reward` là thưởng chung của bước vừa thực hiện, `score` là điểm tích lũy gồm bước đó. `score_total` là điểm cuối. Lưu riêng reward gốc và reward sparse của old. Tổng sparse reward hai agent trong old bằng 4 × reward gốc trên 81.558 bước. Không cộng reward gốc hai lần sau khi tách người.
- `layout` là chuỗi danh sách dòng địa hình. `time_elapsed` và `time_left` tính theo giây. `cur_gameloop_total` là số bước trong ván. Các cột thống kê còn lại gồm button_press, button_press_total, timesteps_since_interact, button_presses_per_timstep (đúng chính tả trong file). Không dùng các tổng cuối ván hay chỉ số có thông tin hành động hiện tại để dự đoán trước hành động.
- Không có nhãn subtask sẵn. Nếu cần trạng thái kế tiếp để tạo nhãn, chỉ dịch trong từng trial và đánh dấu bước không có trạng thái kế. Đầu vào dự đoán chỉ được chứa thông tin đã biết tại thời điểm dự đoán.

## Điều kiện nghiệm thu bộ chuyển đổi

Đối chiếu `replay.csv` sau khi phát lại từ trạng thái đầu mặc định, không chèn thêm thao tác bắt đầu nấu. So sánh vị trí, hướng, vật cầm, vật trên bản đồ và súp trước từng bước. Số sai khác kỳ vọng là 0 cho state đã chuẩn hóa và 0 cho reward sau đổi thang. Không so metadata công thức hoặc thời gian. Chỉ kiểm tra cấu trúc trên phần dành cho Hproxy. Không trích mẫu phần đó để thiết kế đặc trưng.


## Tích hợp vào M1

Hàm `extract_events` ở commit 61c804f đòi hai state liên tiếp, timestep đúng và dạng súp cũ. Cách đơn giản nhất là dùng `get_standard_start_state()` rồi chạy `get_state_transition` theo joint action đã đổi. Kiểm tra state trước mỗi hành động so với bản ghi ở t. Đưa state trước và sau bước vào `extract_events(s, s_next, mdp, t=t, pending=pending)`. Khởi tạo pending riêng mỗi ván và giữ nó trong suốt ván để nhận diện handoff.

Nếu lưu dữ liệu cho `extract_episode`, cần T+1 state cho T action. Đánh dấu state sau bước cuối là do mô phỏng dựng lại. Không dùng sự kiện rút ra từ t → t+1 làm đầu vào để dự đoán tại t. Không cắt ván xuống 400 bước chỉ vì E0 chạy 400 bước. Để giới hạn thời lượng khi so sánh, quy định cửa sổ và cách chuẩn hóa trước, đồng thời giữ nguyên ván gốc và vai trò tập.
