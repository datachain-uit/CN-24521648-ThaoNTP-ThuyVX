# Trích xuất sự kiện phối hợp trong Overcooked old

Thảo · 30/12/2026 – 05/01/2027 · Review 20/12, mục 5.2.

Đối chiếu Technical_Appendix_E1a_E1b, M0 §1.1 (13/12/2026). Phụ lục mô tả hành vi bằng tiếng Việt. Bảng dưới quy định tên Python cho 7 event cơ sở và handoff. Chỉ dùng cho hai người chơi, món hành, ZSC-Eval old [f940869](https://github.com/sjtu-marl/ZSC-Eval/blob/f940869/zsceval/envs/overcooked/overcooked_ai_py/mdp/overcooked_mdp.py).

## Kết quả kiểm tra

Trên Kaggle, cả 3 episode scripted và 9 episode MAPPO self-play đều đạt các kiểm tra đã định. Mỗi episode dài 400 bước. Hai bài kiểm thử đơn vị cũng đạt.

[Notebook Kaggle](notebooks/Overcooked_Event_Extraction.ipynb) · [Mã trích xuất](src/event_extractor.py) · [Kết quả theo seed](results/mappo/self_play/summary.csv) · [Nhật ký scripted](results/scripted/run.log) · [Kiểm thử đơn vị](results/unit_tests/run.log) · [Phiên bản](results/versions.json)

### MAPPO self-play

Mỗi layout dùng ba checkpoint huấn luyện với seed 1, 2, 3. Hai người chơi dùng cùng checkpoint trong một episode. Mỗi checkpoint được kiểm tra một lần với seed lấy mẫu 2026. Bảng cộng theo layout.

| Layout | Bước | Bản ghi | Handoff | Bỏ hành / bộ đếm | Giao món / (reward ÷ 20) |
|---|---:|---:|---:|---:|---:|
| Forced Coordination | 1.200 | 724 | 132 | 99 / 99 | 33 / 33 |
| Coordination Ring | 1.200 | 615 | 50 | 157 / 157 | 49 / 49 |
| Asymmetric Advantages | 1.200 | 721 | 0 | 236 / 236 | 75 / 75 |
| **Tổng** | **3.600** | **2.060** | **182** | **492 / 492** | **157 / 157** |

Trong 2.060 bản ghi có 1.878 sự kiện cơ sở và 182 handoff suy ra từ các cặp đặt–lấy. [Kiểm thử self-play](checks/check_self_play.py) đối chiếu sự kiện cơ sở với bộ đếm của từng người mỗi bước, sau đó so kết quả xử lý trực tuyến với kết quả đọc cả episode. Với 157 món giao, tổng sparse reward là 3.140. Số hành đã bỏ có thể vượt ba lần số món giao vì còn nguyên liệu trong nồi hoặc súp chưa giao khi hết 400 bước.

Ví dụ trong [Forced Coordination, seed 1](results/mappo/self_play/random0/seed1/events_0.csv), P1 đặt hành tại (2, 2) ở bước 3. P0 lấy hành ở bước 5, tạo một handoff. Đến bước 7, P0 bỏ hành vào nồi (3, 0). Chuỗi này cho biết ai chuyển vật và ai nhận. Chưa đủ bằng chứng xác định ai khởi xướng subtask.

Handoff không xuất hiện trong ba lượt Asymmetric Advantages dù có 10 lượt đặt và 10 lượt lấy trên quầy. Các lượt lấy đều do người đặt thực hiện. Không thể suy ra hai agent thiếu phối hợp từ riêng số handoff. Mẫu kiểm thử nhỏ chỉ dùng để xác minh logic.

### Kiểm tra lại dữ liệu lưu

Từ thư mục event_extraction, lệnh `python checks/verify_results.py` chỉ đọc dữ liệu lưu và dùng thư viện chuẩn. Lệnh kiểm tra SHA-256 của bốn file Python đã chạy, đủ các cặp layout và seed, 401 trạng thái mỗi lượt, số món giao theo reward từng bước, bộ đếm bỏ hành theo episode và dấu vết đặt–lấy cho từng handoff. Bộ đếm chi tiết theo bước được so ngay trên Kaggle. File quỹ đạo lưu trạng thái, hành động và sparse reward.

Kaggle đã dùng mã dự phòng trong notebook cùng checkpoint ở commit [63b69a5](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/tree/63b69a58afca4160c93dfb28a8226fb800b5d500/E0_PPO_SelfPlay). Khi thư mục này có trên main, notebook ưu tiên mã từ repo. Kiểm tra versions.json khi so sánh các lần chạy.

## Dùng chung cho scripted, SP, BC và dữ liệu 2019

```python
from event_extractor import extract_events, extract_episode

# Online, khởi tạo một lần đầu mỗi episode
pending = {}
for state_t, state_next in transitions:
    rows = extract_events(state_t, state_next, mdp, pending=pending)
# Hoặc đọc từng episode gồm T+1 trạng thái, kể cả trạng thái cuối
records = [e._asdict() for e in extract_episode(states, mdp)]
```

Mỗi bản ghi là `(t, agent, event, object, location)`. Ví dụ `(7, 0, "put_onion_in_pot", "onion", (3, 0))`. Thời điểm t là đầu bước. Agent là chỉ số trong players, giữ thứ tự môi trường. Location là ô tương tác (x, y) tính từ góc trên trái, bằng vị trí cộng hướng nhìn tại t. Nếu hai người cùng tương tác, xét P0 trước P1 theo resolve_interacts. Vì vậy vẫn nhận ra trao đồ khi quầy trống ở cả hai đầu bước.

- Ghi lại OvercookedState trước và sau mỗi bước hoặc bản sao to_dict(). Không nối qua reset. Với đoạn cắt, truyền start bằng timestep đầu. Nếu thiếu timestep thì truyền t cho extract_events.
- Dữ liệu lưu cần players với position, orientation, held_object (null nếu tay trống), objects là danh sách vật có position, order_list nếu có. Vật có name, riêng soup có state [loại, số nguyên liệu, số tick nấu]. Có thể truyền lưới layout[y][x] với mặc định 3 hành, 20 tick. Cần kiểm định dữ liệu người chơi 2019 và chuyển về cấu trúc này trước khi dùng. Dùng trạng thái lưu trực tiếp nếu replay lệch.
- Ánh xạ forced_coordination → random0, coordination_ring → random1, asymmetric_advantages → unident_s, cramped_room → simple. CSV tổng hợp E0 không đủ để phục dựng state.
- Sai thứ tự thời gian hoặc thay đổi vật không khớp sẽ gây ValueError. Không suy ra INTERACT thất bại từ hai trạng thái giống nhau. Tăng tick nấu tự động không tạo event.

| Event | Bằng chứng từ hai trạng thái | shaped_info_by_agent |
|---|---|---|
| pickup_onion | Tay trống → onion tại O | pickup_onion_from_O |
| pickup_dish | Tay trống → dish tại D | pickup_dish_from_D |
| put_onion_in_pot | Mất onion tại P, số hành tăng | PLACEMENT_IN_POT |
| pickup_soup | dish → soup tại P, lấy súp chín khỏi nồi | SOUP_PICKUP |
| deliver_soup | Mất súp chín tại S, đơn khớp nếu có order_list | delivery |
| put_on_counter | Vật từ tay sang X | put_{object}_on_X |
| pickup_from_counter | Vật từ X sang tay | pickup_{object}_from_X |
| handoff | Agent kia lấy đúng vật đã đặt trên cùng ô X | Suy từ cặp đặt và lấy |

**Quy ước handoff.** Mỗi ô X chứa tối đa một vật. Lưu lần đặt gần nhất chưa bị lấy theo từng ô. Mọi lần lấy đều xóa dấu vết đó, kể cả tự lấy lại. Khi người nhận khác người đặt, thêm handoff ngay sau pickup_from_counter với agent là người nhận, t là bước lấy. Người đặt là 1 − agent. Không giới hạn khoảng chờ. Không có lịch sử đặt thì không kết luận handoff. extract_episode tự quản lý lịch sử, còn gọi từng bước phải truyền cùng pending cho các cặp trạng thái liên tiếp và khởi tạo lại khi reset. Nếu gọi riêng một cặp chỉ phát hiện được handoff xảy ra trọn trong bước đó.

t đánh dấu chuyển trạng thái hoàn tất sự kiện (kết quả quan sát ở t+1). Không dùng t làm thời điểm bắt đầu subtask hay dùng sự kiện tương lai để gán người khởi xướng. Nhận diện subtask và decision opportunity thuộc bước kế tiếp. Một món có thể qua nhiều lượt chuyển đồ nên không dùng tổng handoff chia số món để tính D_episode.

state.objects[(x,y)] chứa cả nồi và vật trên quầy. Trong old, delivery đếm cả lần nộp sai đơn. Ba layout kiểm thử có order_list=None, mỗi món 20 điểm. Không dùng USEFUL_DISH_PICKUP để đếm mọi lần lấy đĩa.

## Kiểm thử scripted và quỹ đạo dựng tay

Từ thư mục này, trong môi trường Python của MAPPO Self-Play với ZSC-Eval tại commit trên, chạy không bật tối ưu hóa Python để giữ các assert.

```bash
export PYTHONPATH="$PWD/src:$HOME/ZSC-Eval:$PYTHONPATH"
python -m unittest discover -s tests -v
python checks/check_scripted.py
```

test_events.py kiểm tra 8 bước biết trước, tương tác hụt, chuyển vật trong cùng bước, hai người bỏ hành chung nồi, nấu tự động và dữ liệu lỗi. check_scripted.py dựng một episode scripted cho mỗi layout bằng get_state_transition, đối chiếu từng bước và từng người với info["shaped_info_by_agent"], cộng info["sparse_reward_by_agent"] một lần cho cả đội. Chạy lại extractor và so sánh thêm bản JSON với state gốc.

| Layout | Bước | Event | Handoff | Bỏ hành | Giao món | Sparse / 20 |
|---|---:|---:|---:|---:|---:|---:|
| random0 | 400 | 105 | 20 | 15 | 5 | 100 / 20 |
| random1 | 400 | 45 | 0 | 15 | 5 | 100 / 20 |
| unident_s | 400 | 45 | 0 | 15 | 5 | 100 / 20 |

Cả 3 episode khớp và cho kết quả lặp lại giống nhau. random0 có thêm 40 event đặt/lấy trên quầy và 20 handoff (15 hành, 5 đĩa). Handoff được kiểm theo kịch bản vì old không có bộ đếm riêng. check_scripted.py xuất lại random0_events.csv với 105 dòng dữ liệu. Đây là kiểm thử logic với kịch bản cố định. Chưa kiểm thử trên BC và quỹ đạo người chơi 2019.

## Chạy trên Kaggle

Nhập notebooks/Overcooked_Event_Extraction.ipynb, bật Internet, chọn CPU và Run All. Notebook tải checkpoint từ E0_PPO_SelfPlay của repo nhóm, kiểm tra SHA-256 rồi chạy kiểm thử scripted và self-play. Không cần Add Input. Mặc định một episode 400 bước cho mỗi cặp layout và seed huấn luyện (9 episode), lấy mẫu stochastic. Đây là kiểm tra extractor, không thay thế đánh giá hiệu suất chính thức.

- src/ chứa hàm trích xuất dùng chung.
- tests/ chứa quỹ đạo dựng tay và các ca biên.
- checks/ chứa kiểm thử trên môi trường old và checkpoint MAPPO.
- results/ chứa dữ liệu Kaggle, bao gồm [CSV scripted mẫu](results/scripted/random0_events.csv).
- notebooks/ chứa notebook chạy trên Kaggle.

File Overcooked_Event_Results.zip có nhật ký, trạng thái kiểm thử, phiên bản mã nguồn, CSV sự kiện và quỹ đạo nén. Kiểm tra status.json trước khi dùng. Kết quả chạy mới lưu ở Kaggle, tách khỏi mã nguồn. Không suy ra số món có handoff từ tổng handoff.
