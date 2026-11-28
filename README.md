# agentd

Daemon multi-agent quản lý qua CLI (`agentd` / `agents`), hỗ trợ chạy trực tiếp qua **Antigravity CLI (`agy`)**, OpenAI-compatible API hoặc Mock LLM, thực thi cứng các giới hạn cây agent, lưu bền vững checkpoint SQLite (tự resume khi daemon restart), Docker sandbox không mạng và kiểm thử giao diện Cốc Cốc qua cổng phê duyệt (`waiting_approval`).

## Cài đặt cục bộ (trong virtualenv dự án)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

## Sử dụng với Antigravity CLI (`agy`)

```powershell
# 1. Khởi động daemon nền với Antigravity CLI (không cần API key)
$env:AGENTD_LLM_PROVIDER = "antigravity"
$env:AGENTD_LLM_MODEL = "gemini-3.8-flash-low"
.\.venv\Scripts\agentd start

# 2. Gửi task cho supervisor agent
.\.venv\Scripts\agents submit "Thiết kế trang login.html và mở Cốc Cốc kiểm thử đăng nhập"

# 3. Xem danh sách task & cây phân cấp sub-agent
.\.venv\Scripts\agents ls
.\.venv\Scripts\agents tree <task_id>

# 4. Mở dashboard thời gian thực (Textual TUI) hoặc theo dõi event logs
.\.venv\Scripts\agents watch <task_id>
.\.venv\Scripts\agents logs <task_id> -f

# 5. Duyệt hành động nhạy cảm (run_shell sandbox / mở trình duyệt Cốc Cốc) hoặc ngắt khẩn cấp
.\.venv\Scripts\agents approve <task_id>
.\.venv\Scripts\agents kill <task_id>

# 6. Dừng daemon nền
.\.venv\Scripts\agentd stop
```

## Giới hạn cứng do Daemon thực thi

- `max_depth = 2`, `max_children = 4` mỗi cha, `max_total_agents = 10` mỗi task.
- Ngân sách `token_budget` cộng dồn toàn cây (kể cả qua các lần restart); vượt ngân sách sẽ hủy ngay toàn bộ cây agent và ghi event `budget_exceeded`.
- Cô lập workspace riêng tại `.data/workspaces/<task_id>/<agent_id>/`.
- Tối đa `max_task_resumes = 3` lần tự động khôi phục khi daemon bị ngắt đột ngột để chống crash-loop.

## Chạy bộ kiểm thử tự động (G1 – G5)

```powershell
.\.venv\Scripts\pytest -v
```
