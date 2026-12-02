# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

> **Bản nháp chờ người nộp review.** Các mục đánh dấu chờ xác nhận hoặc bổ sung cần được hoàn thiện trước khi nộp.

## Thông tin và cách tái hiện

- Họ và tên: **Tăng Nguyễn Hải Đăng**
- MSSV: **2A202603916**
- Repository: https://github.com/haidangwork1411/K5-L3B-Track3-Day18-TangNguyenHaiDang-2A202603916-MemorySystems4Agent
- Commit code đã chạy: **9813e9ee3727150db0ec1caaa9889b491ee41207**
- Môi trường: Ubuntu 24.04.5 LTS, Linux x86_64, Python 3.12.3.

Từ root repository, tạo `.venv`, cài dependency trong `lab/config/requirements.txt`, rồi chạy:

```bash
export LAB_FORCE_OFFLINE=1
python lab/tools/check_frozen.py
python lab/tools/test_lab.py --smoke -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

Log chạy thật nằm trong `lab/results/`. Kết quả kiểm tra cuối là 63 test pass; hai lần chạy benchmark cho output giống nhau từng byte.

## Thiết kế CP1–CP3

Baseline lưu message theo thread trong RAM và không dùng profile bền vững. Advanced kết hợp message gần nhất, summary theo thread và profile `User.md` riêng theo user. Profile lưu các fact được extraction nhận diện, như tên, nơi ở, nghề và preference.

Extraction dùng quy tắc để bỏ một số câu hỏi và nhiễu, đồng thời cập nhật field khi có correction. Đường dẫn profile được kiểm tra để nằm dưới thư mục profile; Advanced dùng cặp user/thread để tách context. Các quy tắc này vẫn có thể xử lý sai hoặc bỏ sót những cách diễn đạt khác.

`CompactMemoryManager` đo summary cùng message bằng estimator. Khi context vượt ngưỡng và có message cũ để nén, manager giữ message gần nhất, đưa phần cũ vào summary và tăng counter của thread. Summary trước được đưa vào lần tóm tắt tiếp theo.

Khi trả lời offline, agent dùng từ khóa trong câu hỏi để chọn field liên quan. Nếu không nhận diện được thông tin phù hợp, agent báo chưa biết. Cách chọn này giảm thông tin không liên quan nhưng chưa phải bộ hiểu ngôn ngữ tổng quát.

Các hàm triển khai chính:

- **Baseline:** [`BaselineAgent._reply_offline`, `requested_fields` và `offline_answer`](../../lab/src/agent_baseline.py) lưu lịch sử theo thread, chọn field và cập nhật counter.
- **Advanced:** [`AdvancedAgent._reply_offline`, `_key`, `_facts`, `_offline_response` và `_estimate_prompt_context_tokens`](../../lab/src/agent_advanced.py) cập nhật/đọc profile, tách user/thread, chọn memory và đo context.
- **Memory:** [`estimate_tokens`, `UserProfileStore`, `extract_profile_updates`, `extract_confident_updates`, `summarize_messages` và `CompactMemoryManager`](../../lab/src/memory_store.py) cung cấp estimator, lưu trữ, extraction, confidence và compact.

Estimator lấy `n = len(text.strip())`; trả `0` khi `n = 0`, ngược lại trả `(n + 3) // 4`, tương đương làm tròn lên `n / 4`. Đây là số token ước lượng, không phải tokenizer của model.

Profile được ghi UTF-8 tại `state/profiles/<user-đã-mã-hóa>/User.md` với state mặc định. File bắt đầu bằng `# User profile`, sau đó mỗi fact là một dòng Markdown `- key: value`; field được dùng gồm `name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food` và `pet`.

Cấu hình mặc định là ngưỡng compact **600 token ước lượng**, giữ **4 message** gần nhất. Ngưỡng kích hoạt khi tổng summary và message vượt ngưỡng và có phần cũ để nén; đây không phải trần cứng cho mọi context. Hai giá trị có thể thay bằng biến môi trường `COMPACT_THRESHOLD_TOKENS` và `COMPACT_KEEP_MESSAGES`. Test cá nhân dùng cấu hình riêng, chẳng hạn `make_config` đặt ngưỡng 80 và giữ 2 message; `test_compact_trigger` tạo manager với ngưỡng 60 và giữ 2 message.

## Hai bảng benchmark CP4

**Standard**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2.184 | 9.968 | 0,000 | 0,000 | 0 B | 0 |
| Advanced | 2.502 | 21.478 | 1,000 | 5,000 | 661 B | 0 |

**Long-Context Stress**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2.533 | 21.182 | 0,000 | 0,000 | 0 B | 0 |
| Advanced | 2.734 | 8.781 | 1,000 | 5,000 | 739 B | 7 |

Hai bảng lấy từ `lab/results/benchmark.txt`. Benchmark tạo state tạm riêng, chạy cùng input theo cùng thứ tự, hỏi recall ngay sau mỗi conversation bằng thread mới và cộng cả lượt recall.

Sáu chỉ số được tính như sau:

1. **Agent tokens only:** tổng token ước lượng của user và assistant, mỗi message một lần, gồm recall.
2. **Prompt tokens processed:** tổng context ước lượng được xử lý ở từng lượt, gồm profile, summary, history/recent và message hiện tại theo context thực tế.
3. **Cross-session recall:** trung bình điểm 0, 0,5 hoặc 1 theo số chuỗi kỳ vọng xuất hiện sau chuẩn hóa NFC và `casefold`; expected rỗng nhận 0.
4. **Response quality:** `5 × recall`. Đây là heuristic đổi thang, không phải metric ngữ nghĩa độc lập.
5. **Memory growth:** tổng byte profile sau suite trừ trước suite; Baseline bằng 0.
6. **Compactions:** tổng số lần compact trên các thread training và recall.

Token trong bảng là ước lượng theo ký tự, không phải usage hay chi phí của provider thật.

## Phân tích và test CP5

Persistent memory giúp Advanced trả lời ở thread mới và sau khi tạo lại instance, nhưng profile phải được đưa vào context nên làm tăng prompt load. Ở Standard, Advanced xử lý 21.478 so với 9.968 prompt tokens ước lượng của Baseline. Ở Stress, compaction giúp Advanced xử lý 8.781 so với 21.182, giảm khoảng **58,5%**, với 7 lần compact. Profile Stress tăng 739 byte.

Recall 1,000 chỉ cho biết các chuỗi kỳ vọng xuất hiện theo phép chấm; nó không bảo đảm câu trả lời đúng ngữ nghĩa tuyệt đối hoặc không chứa thông tin sai. Summary có thể mất fact, còn profile có thể giữ fact sai hoặc phát triển dài hơn theo thời gian.

Bốn test cá nhân trong [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py) là:

1. `test_user_markdown_read_write_edit`: kiểm tra đọc/ghi/edit profile, tách user và kích thước UTF-8.
2. `test_compact_trigger`: kiểm tra compact nhiều lần, giữ tên trong summary và counter tách thread.
3. `test_cross_session_recall`: kiểm tra Advanced nhớ sau khi tạo instance mới, Baseline quên ở thread mới và tách user.
4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh prompt load của hai agent trên thread dài.

Một ca tổng hợp ngoài dataset là `test_selective_recall_keeps_corrected_fact_and_thread_memory`: user chuyển từ Vinh sang Huế; assertion yêu cầu response có Huế, không có Vinh hoặc nghề không liên quan, và user khác không nhận được Huế. `test_selective_recall_single_multiple_unknown_and_isolation` kiểm tra thêm câu hỏi một/nhiều field, fact chưa biết và tách user. Test bổ sung còn kiểm tra confidence, decay và provider giả. Lần chạy toàn bộ student tests có **16 pass**, gồm các ca trên; xem [`pytest-student.txt`](../../lab/results/pytest-student.txt). Log autograder và bonus lần lượt ở [`pytest-core.txt`](../../lab/results/pytest-core.txt) và [`bonus-offline.txt`](../../lab/results/bonus-offline.txt).

Trong quá trình kiểm tra, Codex phát hiện một câu chung có động từ “làm” bị trích nhầm thành nghề nghiệp. Quy tắc extraction được điều chỉnh và kiểm tra lại bằng test; giới hạn xử lý ngôn ngữ tự nhiên vẫn còn.

## Bonus và tự đánh giá

**B1 — Confidence threshold:** threshold quyết định có ghi fact vào profile. Test đối chứng thay threshold và dùng câu rõ ràng/không chắc chắn. Điểm confidence là heuristic, không phải xác suất đã hiệu chỉnh.

**B2 — Memory decay:** decay dùng tuổi và tần suất để đổi thứ tự ưu tiên và có thể bảo vệ field quan trọng. Nó không xóa fact; metadata chỉ tồn tại trong RAM. Đối chứng decay ON/OFF trên Stress chưa cho thấy cải thiện recall hoặc memory growth.

**B3 — Live mode:** không tiếp tục và không yêu cầu chấm bonus này. Không có request API thật hoặc số liệu chi phí live.

**Đề xuất tự đánh giá sau khi hoàn thiện báo cáo — chưa phải điểm chính thức:**

| Tiêu chí | Đề xuất | Căn cứ và giới hạn |
|---|---:|---|
| C1 | 5/5 | Estimator dùng chung và test hợp đồng pass |
| C2 | 9/10 | CRUD và path test pass; chưa chứng minh mọi trường hợp đường dẫn |
| C3 | 12/15 | Compact và prompt-load test pass; summary heuristic có thể mất fact |
| C4 | 10/10 | Baseline cùng thread/thread mới và counter được test |
| C5 | 12/15 | Recall qua instance pass; extraction chưa tổng quát |
| C6 | 7/10 | Correction, nhiễu và isolation có test; vẫn có thể phân loại sai |
| C7 | 9/10 | Đủ sáu chỉ số; quality phụ thuộc hoàn toàn recall |
| C8 | 10/10 | Protocol được test và benchmark tái lập |
| C9 | 5/5 | Bốn test cá nhân có assertion và chạy pass |
| C10 | 7/10 | Đề xuất sau khi bổ sung commit, hoàn thiện và duyệt báo cáo |
| **Core dự kiến** | **86/100** | Ước lượng thận trọng, không phải điểm chấm |
| B1 | 2/3 | Có đối chứng; confidence chưa được hiệu chỉnh |
| B2 | 2/3 | Có đối chứng thứ tự; metadata ở RAM, chưa thấy cải thiện recall/growth |
| B3 | 0/4 | Không chạy live thật |
| **Bonus dự kiến** | **4/10** | Ghi riêng, không bù điểm core |

Rubric không quy định các mức trừ lẻ trong bảng trên; đây là mức tự đánh giá đề xuất để review, không phải quy tắc chấm chính thức. Điểm C10 chỉ là dự kiến sau khi báo cáo và thông tin commit được hoàn thiện.

## AI, tài liệu tham khảo và khó khăn
Codex debug và cải thiện extraction, correction, selective memory và rollback khi provider lỗi.

Tài liệu tham khảo chính: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/RULES.md` và `docs/SUBMISSION.md`.

# Nhận xét cá nhân và khó khăn: 

Qua bài lab, tôi nhận thấy persistent memory giúp agent ghi nhớ thông tin xuyên phiên, nhưng cũng làm tăng lượng context cần xử lý. Compaction phát huy hiệu quả rõ rệt trong hội thoại dài, khi Advanced Agent giảm khoảng 58,5% prompt tokens so với Baseline.

Khó khăn chính của implementation là phân biệt thông tin cần ghi nhớ với câu hỏi, thông tin gây nhiễu và những nội dung đã được người dùng cập nhật. Ngoài ra, recall đạt 100% theo phép so khớp chuỗi không đồng nghĩa với chất lượng câu trả lời luôn chính xác về mặt ngữ nghĩa. Đây là những hạn chế cần được xem xét khi phát triển hệ thống memory thực tế.
