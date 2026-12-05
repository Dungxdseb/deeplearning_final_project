# DL Final Project

## Mô tả dự án

## Cài đặt môi trường

Các lệnh dưới đây được chạy từ thư mục gốc `dl_final_pro`.

### 1. Cài uv

Trên Linux/macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Mở lại terminal sau khi cài, rồi kiểm tra:

```bash
uv --version
```

Tham khảo [hướng dẫn cài uv](https://docs.astral.sh/uv/getting-started/installation/) cho các hệ điều hành khác.

### 2. Cài Python và đồng bộ thư viện

Dự án sử dụng Python 3.11 theo file `.python-version`.

```bash
uv python install 3.11
uv sync
```

`uv sync` tạo môi trường `.venv` và cài thư viện theo `pyproject.toml` và `uv.lock`, bao gồm `ipykernel` trong nhóm `dev` mặc định. Khi chạy lệnh bằng `uv run`, không cần kích hoạt `.venv` thủ công.

### 3. Kích hoạt môi trường ảo

Trên Linux/macOS (Bash hoặc Zsh):

```bash
source .venv/bin/activate
```

Trên Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Sau khi kích hoạt, terminal thường hiển thị tiền tố `(.venv)`. Bạn có thể dùng trực tiếp lệnh `python` trong môi trường này.

Để thoát môi trường ảo:

```bash
deactivate
```

### 4. Đăng ký kernel cho notebook (.ipynb)

```bash
uv run python -m ipykernel install --user --name dl-final-pro --display-name "Python (dl-final-pro)"
```

Trong VS Code, cài extension **Python** và **Jupyter**, mở file `.ipynb`, rồi chọn **Select Kernel → Python (dl-final-pro)**.

Nếu dùng JupyterLab, khởi chạy bằng:

```bash
uv run --with jupyter jupyter lab
```

Mở notebook và chọn kernel **Python (dl-final-pro)**. Xem thêm [hướng dẫn dùng uv với Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/).

## Tải dataset LaTeX

Chạy script từ thư mục gốc dự án để tải bộ dữ liệu `yuntian-deng/im2latex-100k` trên Hugging Face:

```bash
uv run python -m task3_im2latex.get_latex_dataset
```

Script tải các split của dataset và lưu bằng `save_to_disk` vào:

```text
data/im2latex-100k/
```

Lần tải đầu cần kết nối Internet. Sau khi tải xong, có thể đọc dữ liệu đã lưu bằng đoạn code dưới đây. Phân tích dữ liệu (EDA) của Task 3 nằm trong `task3_im2latex/eda.ipynb`.

```python
from pathlib import Path
from datasets import load_from_disk

# Hỗ trợ notebook chạy từ thư mục gốc hoặc thư mục notebooks/.
project_root = Path.cwd()
if project_root.name == "notebooks":
    project_root = project_root.parent

ds = load_from_disk(str(project_root / "data" / "im2latex-100k"))
print(ds)
```
