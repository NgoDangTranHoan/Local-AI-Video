# Local Video Studio

Ứng dụng local trên Windows để tạo video nhân vật nói tiếng Việt từ ảnh:

```text
Ảnh + prompt chuyển động ── LTX-Video 2B 0.9.8 Distilled FP8 ── video
Lời thoại ── VieNeu-TTS v3 Turbo ── voice.wav 48 kHz
video + voice.wav ── khớp miệng robot hoặc MuseTalk 1.5 ── khớp môi
khớp môi + voice.wav ── FFmpeg ── FINAL.mp4
```

Trong sơ đồ/link gửi ban đầu, URL ghi cho model video lại trỏ tới MuseTalk. Ứng dụng này dùng [repo LTX-Video chính thức của Lightricks](https://github.com/Lightricks/LTX-Video) cho bước sinh video, nhận diện và biến dạng vùng miệng hiện có cho robot, và dùng [MuseTalk chính thức](https://github.com/TMElyralab/MuseTalk) cho khuôn mặt người. VieNeu-TTS lấy từ [repo pnnbao97/VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS).

## Yêu cầu máy

- Windows 10/11 64-bit, NVIDIA driver mới, RTX 4060.
- Python 3.10 64-bit và Python Launcher (`py -3.10`), Git for Windows.
- CUDA Toolkit 12.8 và Microsoft Visual Studio 2022 Build Tools, workload **Desktop development with C++**. Bộ cài tự nạp môi trường compiler; LTX FP8 cần biên dịch Q8 kernels.
- FFmpeg có trong `PATH`, hoặc đặt `ffmpeg.exe` tại `tools\ffmpeg\bin\ffmpeg.exe`.
- Dung lượng trống lớn cho các môi trường Python và checkpoint. Riêng T5 text encoder của LTX có hai shard tổng khoảng 19 GB; bộ cài nạp bản FP16 trên CPU để dành VRAM, vì vậy nên có 32 GB RAM hệ thống. Với 24 GB, render có thể sát giới hạn bộ nhớ.

LTX và VieNeu dùng PyTorch CUDA 12.8; MuseTalk dùng PyTorch CUDA 11.8 theo cấu hình upstream. Setup giữ chúng trong ba virtualenv riêng (`.venvs\ltx`, `.venvs\vieneu`, `.venvs\musetalk`) để không ghi đè thư viện của nhau; `.venvs\weights` chỉ chứa Hugging Face CLI dùng tải model.

## Cài đặt

Mở PowerShell tại thư mục dự án:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

Lệnh trên clone ba repo và cài các dependency; chưa tải weights lớn. Để tải weights trước khi mở app:

```powershell
.\setup.ps1 -WithWeights
```

Lệnh `-WithWeights` tải LTX FP8 + upscaler + PixArt text encoder, VieNeu v3 Turbo + MOSS tokenizer, và chạy `download_weights.bat` chính thức của MuseTalk. Không dùng cờ này thì LTX/VieNeu tải vào Hugging Face cache ở lần render đầu; MuseTalk weights vẫn cần được tải bằng `-WithWeights`.

Nếu FFmpeg đang được cài ở nơi khác, mở `settings.json` và sửa `ffmpeg_bin`. Đặt giá trị rỗng để dùng bản tìm thấy trong `PATH`:

```json
"ffmpeg_bin": ""
```

## Chạy

```powershell
.\run.bat
```

Trình duyệt mở `http://127.0.0.1:8765`. Có thể nhập prompt tổng theo dạng `Robot nói: “Xin chào các bạn...”` rồi nhấn **Tách lời thoại từ prompt**; phần lời thoại đi vào VieNeu-TTS, phần mô tả còn lại vào LTX-Video. Hai ô kết quả vẫn chỉnh sửa được trước khi bấm **Tạo video**. Cũng có thể điền trực tiếp hai ô riêng. Độ dài clip được tính từ WAV TTS, thêm đệm ngắn và làm tròn số frame theo yêu cầu LTX (8n + 1). Mặc định pipeline giới hạn lời thoại ở 30 giây; có thể đổi `max_video_seconds` trong `settings.json` tới tối đa 60.

Ảnh nên thấy rõ khuôn mặt và miệng hướng về máy quay. Prompt chuyển động mặc định yêu cầu nhân vật đổi tư thế, bước sang hai bên khi thấy toàn thân, cử động camera và làm các chi tiết nền chuyển động nhẹ. Có thể mô tả hành động rõ hơn bằng tiếng Anh để LTX dễ theo; kết quả vẫn có thể thay đổi giữa các lần sinh. Video xem trước và file `FINAL.mp4`/`voice.wav` xuất hiện khi hoàn tất. Mỗi lần chỉ chạy một job để tránh tranh VRAM.

## Cấu hình và thư mục

- `settings.json`: đường dẫn repo, Python executable, phiên bản MuseTalk, FFmpeg và giới hạn thời lượng.
- `models\`: source của ba repo; được loại khỏi Git.
- `data\jobs\<job-id>\`: ảnh đầu vào, WAV, video trung gian và `FINAL.mp4`.
- `data\huggingface\`: cache weights Hugging Face được chia sẻ giữa các model.
- `app\configs\ltxv-2b-0.9.8-distilled-fp8.yaml`: cấu hình LTX 2B FP8. Prompt enhancer bị tắt để giảm bộ nhớ và tránh tải thêm hai model lớn.

## Ghi chú chất lượng và tương thích

- Robot có cặp mắt xanh và vùng miệng rõ được xử lý bằng cách bám vùng miệng trên từng khung hình, rồi co giãn chính vùng đó theo biên độ âm thanh để giữ nét vẽ gốc. Đây là đồng bộ theo âm lượng, chưa phải dự đoán hình vị cho từng âm tiết. Khuôn mặt người dùng MuseTalk; robot không được nhận diện chắc chắn sẽ chuyển sang MuseTalk.
- LTX có thể sinh chuyển động nhân vật, camera và cảnh nền từ ảnh tĩnh, nhưng đây là model sinh video chứ không phải bộ khung xương 3D. Các bước đi hay chuyển động nền cụ thể phụ thuộc prompt và có thể không xuất hiện đầy đủ ở mọi lần sinh.
- Tài liệu MuseTalk nêu ví dụ tiếng Trung, Anh và Nhật. Tiếng Việt có thể chạy qua pipeline audio nhưng mức khớp khẩu hình tiếng Việt chưa được upstream cam kết; hãy xem lại kết quả thực tế.
- VieNeu-TTS tự tải model cần thiết khi khởi chạy lần đầu nếu chưa có cache. Cần kết nối mạng cho lần tải đầu; sau khi cache đầy đủ, inference chạy cục bộ.
- Checkpoint FP8 cần Q8 kernels và công cụ biên dịch tương ứng; chỉ cài `torch` là chưa đủ.
- App giữ model inference trong các repo upstream, chỉ điều phối quy trình và FFmpeg final mux; không thay thế hay đóng gói lại các checkpoint.

## Tài liệu model

- [LTX-Video README](https://github.com/Lightricks/LTX-Video) · [LTX FP8 Q8 Kernels](https://github.com/Lightricks/LTX-Video-Q8-Kernels)
- [VieNeu-TTS README](https://github.com/pnnbao97/VieNeu-TTS)
- [MuseTalk README](https://github.com/TMElyralab/MuseTalk)
