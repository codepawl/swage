# swage

**Huấn luyện và fine-tune mô hình AI trên phần cứng phổ thông.**

swage là framework huấn luyện mã nguồn mở. Mục tiêu là giảm thời gian và bộ nhớ cần thiết mà vẫn giữ chất lượng mô hình.

[Benchmark](SWAGE-BENCH.md) | [Thiết bị đã kiểm thử](#thiết-bị-đã-kiểm-thử) | [English](README.md)

| Gói | Mô hình và thiết bị | Bắt đầu |
| --- | --- | --- |
| `swage-cuda` | Llama, Qwen2 và Qwen3-1.7B trên GPU NVIDIA, không cần PyTorch | [Cài bằng uv hoặc pip](native/LLM.md#install-swage-cuda) |
| `swage-train` | [Mô hình PyTorch tùy chỉnh](README.md#python-api) trên CPU, CUDA hoặc Apple Silicon | [Chạy thử trên CPU](#chạy-thử) hoặc [cài gói wheel](#cài-trong-dự-án) |

swage đang ở giai đoạn alpha. [Gói wheel v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0) chỉ có bản dùng PyTorch. [Báo lỗi](https://github.com/codepawl/swage/issues/new/choose).

## Chạy thử

Nếu GPU có ít VRAM, xem cách fine-tune bằng [QLoRA 4-bit](native/LLM.md#native-4-bit-qlora).

Ví dụ này tự tạo dữ liệu và huấn luyện mô hình phân loại trên CPU. [uv](https://docs.astral.sh/uv/) cài swage, PyTorch và NumPy vào môi trường riêng.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

swage tạo 256 mẫu để huấn luyện và 64 mẫu để kiểm định sau mỗi epoch. Đây là kết quả một lần chạy trên Windows. Giá trị loss trên máy bạn có thể khác.

```text
Epoch 1  step 8  loss 0.594483  validation 0.399242
Epoch 2  step 16  loss 0.317090  validation 0.244567
Epoch 3  step 24  loss 0.196916  validation 0.175711
Epoch 4  step 32  loss 0.160624  validation 0.160117
complete on cpu | best epoch 4 | validation loss 0.160117
```

Sau 32 bước cập nhật, mô hình nằm ở `swage-demo/run/model.pt`. Bạn có thể xem loss và độ chính xác từng epoch trong `swage-demo/run/metrics.json`. Hai tệp `train.json` và `tune.json` là cấu hình mẫu để thử với dữ liệu riêng.

## Cài trong dự án

swage cần Python từ 3.10, PyTorch từ 2.11 và NumPy. Tên gói là `swage-train`. Bạn dùng `import swage` trong Python hoặc lệnh `swage` trong terminal. Với GPU NVIDIA, hãy chọn [bản PyTorch có CUDA phù hợp với máy](https://pytorch.org/get-started/locally/).

### uv

Chạy trong dự án có `pyproject.toml`. Nếu thư mục còn trống, chạy `uv init` trước.

```sh
uv add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
uv run swage doctor
```

<details>
<summary><strong>Cài bằng pip hoặc Poetry</strong></summary>

**pip** dùng trong môi trường ảo đã kích hoạt. Bạn cũng có thể dùng `uv pip install` với cùng đường dẫn.

```sh
pip install https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
swage doctor
```

**Poetry** có thể cài trực tiếp từ tệp wheel trên GitHub.

```sh
poetry add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
poetry run swage doctor
```

</details>

`swage doctor` chạy một bước trên CPU và kiểm tra xem máy có thể dùng CUDA hoặc MPS hay không. Các ví dụ bên dưới dùng môi trường ảo đã kích hoạt. Với uv hoặc Poetry, thêm `uv run` hoặc `poetry run` trước mỗi lệnh `swage`.

## Fine-tune, tạm dừng và dự đoán

Thí nghiệm thứ hai dùng lại mô hình vừa huấn luyện. swage đóng băng phần trích xuất đặc trưng và chỉ huấn luyện lớp phân loại mới. Mô hình gốc vẫn nằm trong `run/`. Mô hình mới nằm trong `tuned/`.

1. Nếu đã bỏ qua phần chạy thử, chạy `swage demo swage-demo --device cpu` một lần trong thư mục mới.
2. Tạm dừng sau epoch đầu tiên.

   ```sh
   swage train swage-demo/tune.json --until-epoch 1
   ```

   Khi thấy `paused`, bạn có thể đóng terminal. swage đã lưu trạng thái huấn luyện vào `swage-demo/tuned/`.

3. Tiếp tục với cùng tệp cấu hình.

   ```sh
   swage train swage-demo/tune.json --resume
   ```

   swage khôi phục trọng số, optimizer, lịch điều chỉnh tốc độ học và trạng thái bộ sinh số ngẫu nhiên. Quá trình huấn luyện tiếp tục từ epoch 2.

4. Dự đoán nhãn cho một dòng dữ liệu mới.

   ```sh
   swage predict swage-demo/tuned/model.pt 1 0 1 0 --json
   ```

   Kết quả gồm nhãn dự đoán, xác suất của từng lớp và thứ tự các cột đầu vào.

### Trong thư mục kết quả

| Tệp | Nội dung |
| --- | --- |
| `config.json` | Cấu hình thực tế, thiết bị và mã định danh của lần chạy |
| `metrics.json` | Lịch sử huấn luyện và kiểm định, epoch tốt nhất và số bước cập nhật |
| `last.pt` | Trạng thái huấn luyện ở cuối epoch gần nhất |
| `best.pt` | Trọng số có thể huấn luyện và các buffer tại epoch có loss kiểm định thấp nhất |
| `run.json` | Trạng thái của lần chạy và đường dẫn đến mô hình đã xuất |
| `model.pt`, `model/` hoặc `adapter/` | Mô hình phân loại CSV, mô hình Transformers hoặc adapter PEFT |

Để tiếp tục huấn luyện, bạn cần cả `last.pt` và `best.pt`, cùng cấu hình và dữ liệu ban đầu. Chỉ nạp checkpoint từ nguồn đáng tin cậy.

**Với agent và script**, tùy chọn `--json` trả về một đối tượng JSON qua stdout. Tiến độ ghi vào stderr. Hãy kiểm tra mã thoát và trường `phase` của lần huấn luyện trước khi dùng mô hình.

## Dùng dữ liệu của bạn

| Bài toán | Cách bắt đầu |
| --- | --- |
| [Phân loại dữ liệu CSV](README.md#train-on-csv-data) | Sao chép `swage-demo/train.json` và sửa `train`, `valid`, `model.classes` và `output`. |
| [Fine-tune mô hình ngôn ngữ](README.md#lora-and-language-models) | Dùng JSONL với trường `text` để học toàn văn bản. Dùng `prompt` và `completion` để chỉ tính loss trên câu trả lời. |
| [Mô hình PyTorch riêng](README.md#python-api) | Truyền mô hình vào `Trainer` rồi gọi `fit` với tập huấn luyện và tập kiểm định. |

Với CSV, hai tập dữ liệu cần có cùng các cột đặc trưng dạng số theo cùng thứ tự. Nhãn là số nguyên bắt đầu từ 0. Lệnh `swage train train.json` đọc các đường dẫn tương đối từ thư mục chứa tệp cấu hình.

Với LoRA, hãy chọn đúng lớp đích và nạp lại adapter cùng mô hình nền gốc. Lệnh `swage predict` hiện chỉ hỗ trợ bộ phân loại CSV.

## Thiết bị đã kiểm thử

| Nền tảng | Phạm vi |
| --- | --- |
| Windows x64 | CPU, NVIDIA CUDA, phân loại CSV, LoRA với Qwen3.5 2B và `Replay` trên CUDA |
| macOS trên Apple Silicon M5 | Phân loại CSV trên CPU và MPS, fine-tune lớp cuối, tiếp tục trên MPS và dự đoán |
| Ubuntu x64 và ARM64 | Huấn luyện trên CPU, tiếp tục từ checkpoint, xuất mô hình và dự đoán |

Chế độ `auto` ưu tiên CUDA, sau đó đến MPS rồi CPU. Trên Mac, dùng FP32 với MPS. Để chạy thử trên GPU, dùng `swage demo kiem-tra --device cuda` hoặc thay `cuda` bằng `mps`.

`Trainer` dùng vòng lặp PyTorch thông thường. [Replay](README.md#fixed-cuda-batches) là API riêng cho CUDA khi kích thước đầu vào và lịch cập nhật cố định. [Benchmark](SWAGE-BENCH.md) đo tốc độ train LLM, thời gian mỗi epoch cho mạng phân loại và thời gian cập nhật trọng số. Tổng thời gian huấn luyện còn phụ thuộc vào việc đọc dữ liệu và kiểm định.

Bản alpha hiện dùng một thiết bị cho mỗi lượt huấn luyện. Bản này chưa hỗ trợ checkpoint phân tán hoặc máy chủ suy luận.
