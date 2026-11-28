# agentd

Daemon multi-agent quản lý qua CLI (`agentd` / `agents`).

## Cài đặt cục bộ (trong virtualenv dự án)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

## Sử dụng nhanh (Giai đoạn 1)

```powershell
# Khởi động daemon nền
.\.venv\Scripts\agentd start

# Gửi task mới
.\.venv\Scripts\agents submit "Phân tích kiến trúc task queue bất đồng bộ"

# Liệt kê danh sách task
.\.venv\Scripts\agents ls

# Xem event logs của task (thêm -f để theo dõi trực tiếp)
.\.venv\Scripts\agents logs <task_id> -f

# Dừng daemon nền
.\.venv\Scripts\agentd stop
```

## Chạy kiểm thử

```powershell
.\.venv\Scripts\pytest -v
```
