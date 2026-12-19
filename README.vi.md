# Swage

Swage là framework huấn luyện và fine-tune mô hình PyTorch trên một thiết bị. Có thể dùng CLI với tệp JSON hoặc viết Python để tự chọn mô hình, dữ liệu, hàm loss và optimizer.

[English](README.md) · [Mã ví dụ Python](README.md#python-api) · [Benchmark](SWAGE-BENCH.md) · [Bản phát hành](https://github.com/codepawl/swage/releases)

## Chạy thử ngay

Chỉ cần cài [uv](https://docs.astral.sh/uv/). Lệnh sau tạo dữ liệu CSV mẫu, huấn luyện trên CPU trong 4 epoch, kiểm định sau mỗi epoch và xuất mô hình tốt nhất.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo thu-nghiem --device cpu
```

Lần chạy đầu sẽ tải PyTorch và NumPy nếu chưa có trong bộ nhớ đệm. Mở `thu-nghiem/run/metrics.json` để xem loss, accuracy và epoch tốt nhất. Tệp `model.pt` chứa mô hình để dự đoán. Mỗi lần chạy demo cần một thư mục mới.

## Cài trong dự án

Chọn một trong ba cách. Nếu dùng GPU NVIDIA, chọn [bản PyTorch phù hợp với máy](https://pytorch.org/get-started/locally/) trước. Swage cần Python từ 3.10 và PyTorch từ 2.11.

**uv** · Chạy trong dự án có `pyproject.toml`. Nếu đang ở thư mục trống, chạy `uv init` trước.

```sh
uv add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
uv run swage doctor --json
uv run swage demo vi-du
```

**pip** · Chạy trong môi trường ảo đã kích hoạt. Cũng có thể dùng `uv pip install`.

```sh
pip install https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
swage demo vi-du
```

**Poetry** · Chạy trong dự án Poetry.

```sh
poetry add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
poetry run swage demo vi-du
```

## Fine-tune và tiếp tục từ checkpoint

Sau khi chạy demo, `vi-du/tune.json` nạp mô hình đã train, đóng băng phần trích xuất đặc trưng và chỉ huấn luyện lớp phân loại mới. Ví dụ dưới đây dùng uv. Với pip, bỏ `uv run`. Với Poetry, thay bằng `poetry run`.

```sh
uv run swage train vi-du/tune.json --until-epoch 1
uv run swage train vi-du/tune.json --resume
uv run swage predict vi-du/tuned/model.pt 1 0 1 0 --json
```

| Tệp | Mục đích |
| --- | --- |
| `train.json`, `tune.json` | Cấu hình đầu vào để sửa và chạy lại |
| `config.json` | Cấu hình và định danh của lượt chạy |
| `metrics.json` | Lịch sử huấn luyện và kiểm định, cập nhật sau mỗi epoch |
| `last.pt` | Trạng thái cuối epoch để tiếp tục train |
| `best.pt` | Trọng số được cập nhật và buffer tại epoch có validation loss thấp nhất |
| `run.json` | Kết quả CLI và vị trí tệp xuất |
| `model.pt`, `model/`, `adapter/` | Mô hình phân loại CSV, mô hình Transformers hoặc adapter PEFT |

Khi dùng dữ liệu riêng, tạo hai tệp CSV với cùng thứ tự các cột số. Cột nhãn chứa số nguyên bắt đầu từ 0. Sao chép `vi-du/train.json`, sửa `train`, `valid`, `model.classes` và `output`, rồi chạy `uv run swage train ten-file.json`. Đường dẫn tương đối được tính từ tệp cấu hình. Để tiếp tục từ checkpoint, giữ nguyên cấu hình và dữ liệu.

## Mô hình ngôn ngữ

[Cấu hình LoRA](README.md#lora-and-language-models) sử dụng Transformers và PEFT. Mỗi dòng JSONL có thể chứa `text` để học toàn văn bản hoặc `prompt` và `completion` để chỉ tính loss trên câu trả lời. Chọn đúng các lớp đích của model. Khi dùng lại adapter, cần nạp đúng model nền. Lệnh `predict` hiện dành cho bộ phân loại CSV.

## Thiết bị và agent

- `auto` ưu tiên CUDA, sau đó đến MPS rồi CPU. Dùng `--device mps` trong lệnh demo trên Mac Apple Silicon hoặc đặt `"device": "mps"` trong `training`. Dùng FP32 trên MPS.
- `swage doctor` chạy một bước CPU và báo thiết bị khả dụng. Để kiểm thử trực tiếp GPU, dùng `swage demo kiem-tra --device cuda` hoặc `--device mps`.
- Thêm `--json` để agent đọc kết quả từ stdout. Tiến độ ghi ra stderr. Kiểm tra mã thoát và trường `phase`.
- `Trainer` dùng vòng lặp thông thường. Tối ưu `Replay` là API cấp thấp riêng cho CUDA với kích thước đầu vào và lịch cập nhật cố định. Swage hiện chưa hỗ trợ huấn luyện phân tán.
