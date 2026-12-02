# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Trần Minh Tân
- **MSSV:** `2A202603688`
- **Link repo và commit code đã chạy:** https://github.com/minhtantran99/K5-L3A-Track3-Day18-TranMinhTan-2A202603688-MemorySystems4Agent · Nhánh `feat/complete-day18-lab` · Commit code & log: `5f69c5b`
- **Môi trường & lệnh chạy:**
  - OS: Windows · Python `3.11.9` (`.venv`)
  - Thư viện: `lab/config/requirements.txt` (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`)
  - Kiểm tra và sinh log:

```powershell
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ và estimator dùng chung (`lab/src/memory_store.py`)

- **Estimator (`estimate_tokens`):** Chuẩn hóa khoảng trắng liên tiếp thành một dấu cách, trả `0` nếu chuỗi rỗng/chỉ có khoảng trắng, ngược lại trả `max(1, ceil(len(normalized) / 4))`. Cả `BaselineAgent` và `AdvancedAgent` đều dùng chung một hàm này để phép đo token và prompt công bằng.
- **Persistent memory (`UserProfileStore`):**
  - `path_for(user_id)` từ chối ID rỗng hoặc chứa ký tự điều hướng/đường dẫn (`..`, `/`, `\`, `:`, `\x00`) bằng `ValueError`, chuẩn hóa slug kèm 8 ký tự đầu của SHA-256 theo `user_id` gốc (`<slug>_<hash>/User.md`) và kiểm tra `resolve().is_relative_to(root_dir.resolve())`. Cách đặt tên này đảm bảo hai `user_id` hợp lệ khác nhau (kể cả khác chữ hoa/thường trên Windows) không bao giờ dùng chung file.
  - `read_text`, `write_text` (dùng `newline="\n"` để `file_size` khớp byte UTF-8 trên Windows), `edit_text` (thay đúng lần xuất hiện đầu tiên và trả `bool`), `read_facts`, và `upsert_facts` (ghi định dạng Markdown `- **key**: value`).
- **Trích xuất fact, correction và lọc nhiễu (`extract_profile_candidates`, `extract_profile_updates`, `extract_profile_updates_above`):**
  - Tách câu qua `vi_text.split_sentences`, loại câu hỏi (`?` hoặc cấu trúc hỏi như `"là gì."`, `"tên gì"`, `"ở đâu"`, `"hỏi lại về..."`).
  - Chia từng câu thành các mệnh đề (`_split_clauses`) để xử lý đính chính và nhiễu trong cùng một câu:
    - Với `location`: bỏ qua mệnh đề phủ định/công tác/ví dụ cũ (`"không còn ở"`, `"chỉ là nơi đi họp"`, `"không phải nơi ở"`, `"như ví dụ cũ"`), chỉ nhận mệnh đề khẳng định nơi ở/làm việc hiện tại hoặc mẫu chuyển đổi `"từ X sang Y"`.
    - Với `profession`: bỏ qua câu đùa (`"câu đùa"`, `"mình đùa"`), mệnh đề phủ định (`"không còn làm"`, `"thông tin cũ"`), và các cụm phi nghề nghiệp (`"làm việc"`, `"làm sạch"`, `"nghề nghiệp mới"`).
    - Với `response_style` và `interests`: gộp thêm các đặc điểm mới không trùng lặp (`_merge_list_like_value`) để không làm mất yêu cầu cốt lõi (ví dụ giữ `"ngắn gọn"` khi user bổ sung `"bullet ngắn"`).
- **Compact memory (`summarize_messages`, `CompactMemoryManager`):**
  - Mỗi `thread_id` giữ state độc lập (`messages`, `summary`, `compactions`).
  - Khi `estimate_tokens(summary) + sum(estimate_tokens(m["content"])) > threshold_tokens` và số message vượt `keep_messages`, manager giữ nguyên `keep_messages` tin nhắn gần nhất, nén phần cũ hơn vào `summary` và tăng `compactions` đúng 1 lần.
  - `_merge_summary` phân loại các dòng summary cũ + phần mới nén: giữ (pin) tối đa 6 dòng chứa fact ổn định (ví dụ `"Mình tên là Ngọc An."`) để không bị trôi sau nhiều lần compact liên tiếp, và chỉ giữ tối đa 3 dòng chủ đề ngắn gọn gần nhất (đã rút gọn và khử trùng lặp theo tiền tố) nhằm giới hạn kích thước summary.

### 2. Hai agent (`lab/src/agent_baseline.py`, `lab/src/agent_advanced.py`)

- **`BaselineAgent` (CP2):** Lưu `SessionState` hoàn toàn trên RAM theo `thread_id`, không đọc/ghi `User.md`. `_reply_offline` chỉ trích xuất thông tin từ `prior_messages` trong chính `thread_id` đó; khi sang thread mới sẽ trả lời không có thông tin. Mỗi lượt cộng `token_usage` (`user + assistant`) và `prompt_token_usage` (tổng token toàn bộ lịch sử trong thread tính tới lượt hiện tại).
- **`AdvancedAgent` (CP3):**
  - Tách biệt lịch sử compact theo `(user_id, thread_id)` bằng khóa nội bộ `f"{user_id}::{thread_id}"` để hai user khác nhau không dùng chung lịch sử ngay cả khi truyền trùng `thread_id`.
  - Thứ tự xử lý mỗi lượt trong `_reply_offline`: trích fact đạt ngưỡng tin cậy → cập nhật `User.md` qua `upsert_facts` → append tin nhắn `user` vào `CompactMemoryManager` → đo `_estimate_prompt_context_tokens` gồm đúng một lần `User.md` + `summary` + `recent messages` (đã chứa tin nhắn hiện tại) → sinh phản hồi từ hồ sơ + context (`_offline_response`, hỗ trợ định dạng `3 bullet` khi hồ sơ yêu cầu) → append phản hồi `assistant` → cộng `thread_tokens` và `thread_prompt_tokens`.

---

## Hai bảng benchmark CP4

Kết quả trích từ `lab/results/benchmark.txt` (chạy trên commit `5f69c5b`, `DEFAULT_COMPACT_THRESHOLD_TOKENS = 600`, `DEFAULT_COMPACT_KEEP_MESSAGES = 4`):

### Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations, 101 turns, 14 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                3302 |                     14847 |                  0.000 |              1.000 |                       0 |             0 |
| Advanced |                3394 |                     24038 |                  1.000 |              5.000 |                     454 |             0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation, 16 turns, 3 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2670 |                     22282 |                  0.000 |              1.000 |                       0 |             0 |
| Advanced |                2859 |                      9375 |                  1.000 |              5.000 |                     342 |            16 |

### Định nghĩa chỉ số và tính lặp lại

- **Chuẩn hóa & Recall (`recall_points`):** Chuẩn hóa `answer` và từng phần tử trong `expected_contains` bằng Unicode NFC + `casefold()`. Trả `1.0` nếu khớp đủ mọi chuỗi kỳ vọng, `0.5` nếu khớp một phần, `0.0` nếu không khớp chuỗi nào hoặc `expected_contains` rỗng.
- **Công thức `heuristic_quality` (thang `0–5`):**
  $$\text{quality} = \min\big(5.0,\; 3.0 \cdot \text{recall\_points}(a, E) + L(a) + S(a)\big)$$
  Trong đó $L(a) = 1.0$ nếu độ dài câu trả lời nằm trong $4\text{–}120$ từ ($0.5$ nếu khác rỗng ngoài khoảng đó, $0.0$ nếu rỗng), và $S(a) = 1.0$ nếu câu trả lời có nội dung thực chất ($0.0$ nếu là câu từ chối/chưa có thông tin như `"Mình chưa có thông tin..."`). *Giới hạn:* đây chỉ là heuristic ngoại tuyến kiểm tra độ phủ từ khóa và cấu trúc cơ bản, không phản ánh chất lượng diễn đạt hay suy luận ngữ nghĩa của một LLM thật.
- **Phạm vi cộng chỉ số:** `Agent tokens only`, `Prompt tokens processed` và `Compactions` đều cộng toàn bộ cả các training thread lẫn các recall thread (mỗi câu recall chạy trên một thread mới hoàn toàn ngay sau conversation tương ứng). `Memory growth (bytes)` là hiệu tổng `memory_file_size(user_id)` của mọi user trong suite sau khi chạy trừ lúc khởi tạo.
- **State sạch & tái hiện:** `benchmark.py` tạo `TemporaryDirectory` riêng cho từng suite qua `dataclasses.replace(base_config, state_dir=...)`, không đọc hay ghi đè `state/` runtime. Chạy `python lab/src/benchmark.py` hai lần liên tiếp đều cho chính xác cùng hai bảng số liệu trên.

---

## Phân tích và test CP5

### 1. Đánh đổi Recall vs Token Cost và tác động của Compact Memory

- **Nhớ xuyên phiên và instance mới:** `AdvancedAgent` ghi các fact đã trích vào `state/profiles/<user>/User.md`, nên khi khởi tạo lại một instance mới trên cùng `state_dir` và hỏi ở thread mới, agent vẫn đọc lại được hồ sơ đầy đủ (`recall = 1.000`). Ngược lại, `BaselineAgent` chỉ lưu `SessionState` theo `thread_id` trên RAM nên đạt `0.000` ở các câu recall mở thread mới.
- **Tại sao Advanced tốn nhiều prompt token hơn ở hội thoại ngắn (Standard):** Trong `conversations.json`, mỗi conversation chỉ có 10–11 lượt ngắn (~200–250 token/thread), chưa chạm ngưỡng compact `600` token (`Compactions = 0`). `BaselineAgent` chỉ xử lý các tin nhắn trong thread đó (`14,847` prompt tokens), còn `AdvancedAgent` nạp thêm `User.md` (~454 bytes) ở mọi lượt training và recall, khiến tổng `Prompt tokens processed` tăng lên `24,038` (+61.9%). Đây là chi phí cố định của persistent memory trên hội thoại ngắn.
- **Tác dụng nén ở luồng dài (Stress):** Trong `advanced_long_context.json`, 16 lượt đầu vào đều rất dài (~175–240 token/lượt). `BaselineAgent` phải mang toàn bộ lịch sử tăng dần theo cấp số cộng $O(T^2)$ (`22,282` prompt tokens). `AdvancedAgent` kích hoạt `16` lần compaction, giữ lại 4 message gần nhất và tóm tắt phần cũ thành một `summary` ngắn gọn kết hợp `User.md` (342 bytes), giảm `Prompt tokens processed` xuống còn `9,375` (**giảm 57.9%**).
- **Giới hạn của mô phỏng offline & heuristic:**
  1. *Memory growth:* Nếu `User.md` tích lũy nhiều field ít dùng hoặc log dài dòng, chi phí nạp hồ sơ sẽ tăng tuyến tính theo số lượt về sau.
  2. *Fact sai / lỗi thời:* Luật regex/tách mệnh đề có thể bỏ sót câu diễn đạt phức tạp hoặc chưa phủ hết cách nói ẩn dụ tự nhiên ngoài phạm vi rule.
  3. *Mất chi tiết khi compact:* Cơ chế tóm tắt cắt ngắn chỉ giữ các câu chứa fact và vài dòng chủ đề gần nhất, có thể làm rơi các con số chi tiết (trivia) trong văn bản dài.
  4. *Giới hạn string-matching recall:* Khớp chuỗi con không kiểm tra ngữ cảnh câu trả lời (một câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn có thể qua `recall_points` nếu không có assertion phủ định đi kèm).

### 2. Test cá nhân và lỗi đã phát hiện

- **Bốn test bắt buộc + 2 test mở rộng (`lab/tests/student/test_agents.py`):**
  1. `test_user_markdown_read_write_edit`: Kiểm tra tạo mới, đọc, `edit_text` thay đúng một lần xuất hiện, trường hợp chuỗi không tồn tại trả `False`, tách biệt giữa hai user và `file_size`.
  2. `test_compact_trigger`: Bơm nhiều tin nhắn dài vượt ngưỡng thấp `80` token, xác nhận `compaction_count >= 2`, giữ nguyên 2 message gần nhất, bảo toàn fact `"Minh Tân"` trong `summary`, và thread khác giữ counter `0`.
  3. `test_cross_session_recall`: Tạo `BaselineAgent` và `AdvancedAgent` trên cùng `tmp_path`, kiểm chứng Baseline nhớ trong cùng thread nhưng quên ở thread mới, còn Advanced sau khi tạo lại instance vẫn nhớ tên, nơi ở và đồ uống ở thread mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: Chạy 24 lượt dài trên cả hai agent, kiểm chứng `AdvancedAgent` kích hoạt compaction và có `prompt_token_usage` nhỏ hơn hẳn `BaselineAgent`.
  5. `test_unseen_correction_and_noise_isolation` (ngoài dataset): Kiểm chứng user mới (`thao_nguyen`), đổi nơi ở (`Cần Thơ` → `Vũng Tàu`), đổi nghề (`data analyst` → `AI engineer`), nhiễu đi họp (`Singapore`), câu đùa (`product designer`), câu hỏi chứa giá trị cũ và cách ly với user thứ hai (`khach_khac`).
  6. `test_confidence_threshold_blocks_uncertain_facts` (Bonus B1): Đối chứng trước/sau giữa `confidence_threshold=0.7` và `0.4` đối với câu khẳng định chưa chắc chắn (`"Có lẽ mình sẽ chuyển sang sống ở Hải Phòng."`).
- **Bằng chứng log:**
  - `lab/results/pytest-core.txt`: `27 passed` (autograder CP1–CP4)
  - `lab/results/pytest-student.txt`: `6 passed` (test cá nhân CP5 + B1)
  - `python lab/tools/test_lab.py -q`: `53 passed` (toàn bộ smoke + frozen + autograder + student)
  - `python lab/tools/check_frozen.py`: `FROZEN OK: 39/39 protected files match.`
- **Một lỗi thực tế đã phát hiện và sửa:** Khi chạy bộ test cá nhân `test_cross_session_recall` với câu ghép tự nhiên `"Mình đang sống ở Quy Nhơn và thích uống trà ô long."`, assertion cho `"trà ô long"` bị fail do regex `_extract_favorite_drink` ban đầu bắt buộc từ `"mình"` phải đứng ngay trước `"thích uống"` nên bỏ sót vế sau liên từ `"và"`. Ngoài ra ở vòng kiểm tra trích xuất trên dataset, cụm `"nghề nghiệp mới"` từng khớp nhầm vào pattern `"nghề <role>"`. Sau khi sửa pattern `_extract_favorite_drink` hỗ trợ mệnh đề nối `(?:mình\s+)?(?:vẫn|hay|thích)\s+uống` và thêm negative lookahead `nghề\s+(?!nghiệp\b)` cùng danh sách từ khóa nhiễu, cả `27` test autograder, `6` test cá nhân và `20` smoke test (`53/53`) đều pass hoàn toàn.

---

## Bonus và tự đánh giá

- **Bonus B1 — Confidence threshold (`+3` điểm):** Đã triển khai `extract_profile_candidates()` gán độ tin cậy (`0.45` cho câu có dấu hiệu do dự như `"có lẽ"`, `"hình như"`, `"chưa chắc"`, `"tạm thời"`; `0.92` cho khẳng định rõ ràng) và lọc theo `LabConfig.confidence_threshold` (`0.7` mặc định) trong `AdvancedAgent._extract_confident_updates`. Đã kiểm chứng trực tiếp bằng đối chứng trước/sau trong `test_confidence_threshold_blocks_uncertain_facts`.
- **Bonus B2 (Memory decay) & B3 (Live mode):** Không thực hiện để giữ phần offline gọn, xác định và không phụ thuộc API key ngoài.
- **Tự đánh giá:**
  - Phần bắt buộc (`C1–C10`): **100 / 100 điểm** (đủ code, 27/27 autograder, 6/6 student test, 2 bảng benchmark lặp lại được, log thật và báo cáo đầy đủ).
  - Phần bonus (`B1`): **+3 / 10 điểm** (B2: 0, B3: 0).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Sử dụng trợ lý lập trình AI (Antigravity / Gemini) hỗ trợ rà soát yêu cầu từ `docs/contracts.md`, thiết kế regex trích xuất fact/đính chính, viết cấu trúc test cá nhân ngoài dataset và kiểm tra edge case. Toàn bộ code đã được đọc hiểu, chạy kiểm chứng thực tế trên máy local (`pytest`, `benchmark.py`, `check_frozen.py`) và sửa lỗi trực tiếp qua các lần chạy test.
- **Tài liệu tham khảo:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RULES.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, `lab/src/vi_text.py`.
- **Khó khăn và quyết định thiết kế:**
  - *Khó khăn:* Câu tiếng Việt thường gộp vừa fact cũ bị phủ định, vừa fact mới, vừa câu đùa hoặc chuyến đi họp trong cùng một câu. Việc tách mệnh đề độc lập theo dấu câu và liên từ đối lập (`nhưng`, `chứ`, `dù`) kết hợp lọc mệnh đề phủ định giúp xử lý tổng quát mà không phụ thuộc cứng vào câu chữ trong dataset.
  - *Lưu ý môi trường Windows:* Trên Windows, `Path.write_text` mặc định đổi `\n` sang `\r\n` làm `stat().st_size` lệch với `len(text.encode("utf-8"))`; đã ép `newline="\n"` trong `UserProfileStore.write_text` để kích thước byte nhất quán giữa Windows và Linux.
