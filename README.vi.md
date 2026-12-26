# Trạm Lập Kế Hoạch Phẫu Thuật U Não 3D trên 3D Slicer

[English](README.md) | **Tiếng Việt**

[![CI](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/actions/workflows/ci.yml/badge.svg)](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25658378-blue.svg)](https://doi.org/10.5281/zenodo.25658378)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.txt)
[![3D Slicer 5.x](https://img.shields.io/badge/3D%20Slicer-5.x-blue.svg)](https://download.slicer.org)
[![Ngôn ngữ: VI | EN](https://img.shields.io/badge/UI-Ti%E1%BA%BFng%20Vi%E1%BB%87t%20%7C%20English-orange.svg)](#đổi-ngôn-ngữ-giao-diện-việt--anh)

Bộ công cụ song ngữ (Việt / Anh) xây dựng trên **3D Slicer** (đã kiểm thử trên 3D Slicer 5.12.4) cho quy trình lập kế hoạch phẫu thuật u não: tách u bằng AI cục bộ, đo thể tích và đường kính kiểu RANO, dựng mạch máu/vỏ não/xương sọ, dựng bó sợi chất trắng DTI (UKF 2-Tensor + HCP842), mô phỏng mở sọ & điện cực SEEG, cắt gọt giải phẫu 3D theo từng lớp và xuất ảnh/video xoay 360°.

Tên extension trong Slicer: **`NeuroSurgeryWorkstation`** (mô-đun `TramUNao`, hiện tên *Trạm U Não*).

> **Lưu ý về phạm vi sử dụng**
> Phần mềm phục vụ nghiên cứu, đào tạo và trực quan hóa phẫu thuật thần kinh. Đây không phải thiết bị y tế được chứng nhận lâm sàng (FDA/CE) và không thay thế quyết định chuyên môn của bác sĩ. Mọi phân đoạn AI, phép đo và khoảng cách bó sợi phải được kiểm tra lại trên từng lát cắt trước khi tham khảo.

## Minh họa trực quan

Dựng từ bộ dữ liệu mẫu công khai `MRHead` của Slicer (gắn thêm khối đích và mạch máu mô phỏng để minh họa); không có dữ liệu người bệnh thật.

<p align="center">
  <img src="assets/screenshots/demo.gif" alt="Ảnh động minh họa: não thật, đầu kính, bàn mổ nâng 15 độ, mở 4 lớp giải phẫu và hành lang mổ tùy chỉnh" width="760" />
</p>

| Não thật (vỏ não dựng từ chất trắng) | Tư thế mổ (`nâng bàn 15°`, kẹp Mayfield 3 đinh) |
|:---:|:---:|
| <img src="assets/screenshots/real_brain.png" alt="Bề mặt vỏ não 3D dựng từ MRI T1" width="420" /> | <img src="assets/screenshots/operating_table.png" alt="Tư thế nằm ngửa trên bàn mổ nâng 15 độ, mở cửa sổ phẫu thuật và kẹp đầu Mayfield 3 đinh" width="420" /> |

| Mở bậc thang 4 lớp & hành lang mổ tùy chỉnh | Bảng Trạm 3D (chuyển nhanh Anh / Việt) |
|:---:|:---:|
| <img src="assets/screenshots/corridor.png" alt="Mở 4 lớp da đầu, xương sọ, vỏ não, chất trắng kèm ống hành lang mổ và khoảng hở mạch máu" width="460" /> | <img src="assets/screenshots/panel_en.png" alt="Bảng Trạm 3D ở chế độ tiếng Anh" width="245" /> |

---

## Tính năng chính

### 1. Mô-đun Trạm U Não (`TramUNao` — 9 bước có hướng dẫn)
Chạy dưới dạng menu nổi thu gọn (`340 px`, phím `N` ẩn/hiện) hoặc dock tiêu chuẩn của Slicer, có nút chuyển nhanh **`EN` / `VI`** trực tiếp trên tiêu đề:

1. **Nạp ca và nhận diện chuỗi xung**: Nạp DICOM/tệp và tự gán vai trò chuỗi xung (`T1 có thuốc`, `T1 trước tiêm`, `T2`, `FLAIR`, `DWI`, `ADC`, `DTI`, `SWI/SWAN`, `TOF-MRA`, `Tưới máu`, `CT`, `CT mạch`).
2. **Tiền xử lý**: Căn chỉnh cứng mọi chuỗi về ảnh chuẩn `T1 có thuốc` (BRAINSFit), cố định phép biến đổi, hiệu chỉnh trường lệch N4.
3. **Phân đoạn u**: Tách sọ cục bộ bằng `HD-BET` (chạy nền hoặc khi bấm nút) rồi tách u bằng AI cục bộ `MONAIAuto3DSeg` (u thần kinh đệm, u màng não, u di căn) trên lưới 1 mm; chỉnh sửa lại trực tiếp bằng Segment Editor.
4. **Định lượng và so sánh hai lần chụp**: Đo thể tích (ml), đường kính lớn nhất lát ngang (`D1`), đường kính vuông góc (`D2` kiểu RANO), `D1 × D2` và đường kính 3D; vẽ đường `D1`/`D2` trên lát đo; hỗ trợ so sánh hai lần chụp (trước và sau mổ).
5. **Mạch máu và giải phẫu**: Dựng u, phù, xuất huyết/hoại tử, não thất, động mạch (TOF-MRA), tĩnh mạch (T1+C / SWAN), cuộn vỏ não và xương sọ (CT hoặc MRI).
6. **Khuếch tán DTI và bó sợi**: Chạy `SlicerDMRI` + `UKFTractography` 2-Tensor + FreeWater, đăng ký MNI152 tách 12 bó sợi chất trắng HCP842, tính khoảng cách tối thiểu & P5 tới u/phù, chiếu sợi lên lát cắt 2D (lớp dày chỉnh được) và tẩy sợi tương tác 3 mm có hoàn tác.
7. **Kế hoạch mổ**: Mở cửa sổ đồng bộ da đầu (`R + 6,5 mm`) và xương sọ (`R = 0..50 mm`), tách nắp sọ, tối ưu 3 đường điện cực sâu SEEG Dixi D08 (pitch 3,5 mm, phân vùng 7 Zones), hành lang an toàn 5 mm, lát cắt theo kim (Probe's Eye), vùng cắt rộng `+8 mm` và xuất gói 3D STL.
8. **Hiển thị 3D**: Mở trực tiếp Viewer 3D nền tối tối giản (`Neuro3DFloatingPanel`).
9. **Xuất kết quả**: Lưu toàn bộ ca vào 1 tệp `.mrb`, xuất STL, xuất DICOM hoặc chụp ảnh/video.

### 2. Viewer 3D Phẫu thuật chuyên biệt (`02_slicer_pro_views_and_tract_dock.py`)
- **Dựng từng phần**: Mở ngay với dữ liệu sẵn có trong cảnh, bấm dựng riêng từng phần (`U não`, `Mạch máu, vỏ não, sọ`, `Bó sợi DTI`, `Kế hoạch mổ, SEEG`).
- **Chế độ xem nhanh**: `Cửa sổ mổ`, `U + Bó sợi`, `Cuộn não`, `Lõi bệnh lý`, `Cắt lát 3D`, `Kiểm tra SEEG`.
- **Ảnh & Video 3D**:
  - `Đầu kính`: shader rim Fresnel làm da đầu và vỏ não trong suốt sáng viền.
  - `Não thật`: dựng bề mặt vỏ não từ chất trắng ra ngoài kiểu FreeSurfer, tô tối rãnh não theo độ sâu, hỗ trợ `Cắt dọc` qua đường giữa.
  - `Bó sợi + u`: hiển thị các bó sợi kèm chú thích khoảng cách gần u nhất tính trực tiếp trên cảnh hiện tại.
  - `Mở vòm sọ`: cắt ngang vòm sọ tạo thành xương đặc phẳng (`vtkClipClosedSurface`, kéo thanh trượt `Z` để nâng/hạ trực tiếp, `Đảo` đổi nửa cắt), lộ rõ nền sọ, động mạch đỏ, khối u tím và các bó sợi vận động / quanh u màu `DEC` vươn nguyên vẹn lên khỏi mặt cắt.
  - Lưu ảnh PNG và video xoay 360° MP4 H.264 (cần `ffmpeg`).
- **Mổ 3D (`surgery_3d.py`)**:
  - 4 lớp cắt được (`Da đầu`, `Xương sọ`, `Vỏ não`, `Chất trắng`), thanh `Mở lớp` 0 → 4 và `Bút gọt` (`3 / 5 / 8 / 12 mm`) bằng chuột trái có hoàn tác/xóa gọt.
  - Định vị tư thế mổ (`Nằm ngửa`, `Nằm sấp`, `Nằm nghiêng trái/phải`, `Ngồi`, xoay/cúi/nghiêng và `Nâng bàn` 0–30°), 8 mẫu `Đường mổ` kinh điển (Pterional phải/trái, Supraorbital, Liên bán cầu/Cạnh xoang, Park-bench sau xoang sigma phải/trái, Concorde sấp, Hố sau ngồi) và nút 1 bấm **`Gợi ý tư thế`**: xoay trục từ u ra da về gần thẳng đứng trong giới hạn an toàn cột sống cổ. Hợp với u vòm sọ; đường trán-thái dương (pterional) hay liên bán cầu cho bán cầu rủ theo trọng lực vẫn phải chỉnh tay.
  - Hệ bàn mổ hoàn chỉnh (`Bàn mổ`, `Toàn thân`): thân người phủ khăn mổ, cổ nối uốn động khớp màu da đầu, kẹp sọ Mayfield 3 đinh (1 đinh đơn + 2 đinh rocker xoay), mặt bàn nghiêng quanh trục nâng trong khi chân đế và sàn phòng mổ luôn nằm phẳng.
  - **Hành lang mổ tùy chỉnh** (`Hành lang`: `Vẽ`, `Ø 5 / 10 / 15 / 20 mm`, `Nhìn dọc`, `Xoá`): đặt điểm vào và điểm đích bằng công cụ markups của Slicer trên khung 3D hay trên bất kỳ lát cắt nào, kéo một trong hai điểm thì bảng tính lại khoảng hở từ ống hành lang tới động mạch, tĩnh mạch, não thất và từng bó sợi DTI (gần nhất lên trước, kèm độ sâu tính từ điểm vào). Đỏ là cấu trúc lấn vào ống, vàng là cách ống trong vòng 3 mm; đây là khoảng cách hình học trên bề mặt đã phân đoạn, không phải mức an toàn. Cửa sổ mở lớp đi theo đường vừa vẽ, nút `Nhìn dọc` nhìn thẳng xuống đường mổ.

---

## Yêu cầu hệ thống

- **3D Slicer** (đã kiểm thử trên **5.12.4**, tương thích các bản Slicer 5.x gần đây).
- **RAM**: khuyến nghị 16 GB (32 GB nếu chạy đồng thời UKF DTI và AI).
- **GPU (tùy chọn)**: có GPU NVIDIA CUDA sẽ tăng tốc HD-BET và MONAI; máy không có GPU chạy hoàn toàn bằng CPU (HD-BET khoảng 6–9 phút, MONAI khoảng 1–2 phút trên lưới 1 mm).
- **`ffmpeg` (tùy chọn)**: chỉ cần khi ghi video MP4 xoay 360° (cấu hình trong mô-đun Screen Capture của Slicer, đặt trong `PATH`, hoặc biến `SLICER_FFMPEG`).

---

## Cài đặt

### Trên Windows

1. Cài **3D Slicer** từ <https://download.slicer.org>.
2. Tải hoặc clone kho mã này về bất kỳ thư mục nào trên máy.
3. Nhấp đúp **`cai_dat_slicerrc.bat`**:
   - Tự sao lưu `%USERPROFILE%\.slicerrc.py` cũ thành `.bak` (nếu có).
   - Chép `slicerrc.py` và lưu đường dẫn thư mục trạm vào `%USERPROFILE%\.slicer_tram3d_dir`.
   - Tự dò mọi bản 3D Slicer đã cài trong `%LOCALAPPDATA%\slicer.org\` hoặc `%ProgramFiles%\` (hoặc đặt `SLICER_EXE`).
4. Cài tiện ích mở rộng (extension) và PyTorch:
   - **Gói Core (khuyến nghị, 12 extension cốt lõi)**: nhấp đúp **`cai_extension.bat`**.
   - **Gói Full (~45 extension, thêm các mô hình AI/atlas/radiomics mở rộng)**: chạy `cai_extension.bat --full`.
   - *(Tùy chọn)* Muốn ép cài PyTorch chỉ dùng CPU, đặt `SLICER_TORCH_BACKEND=cpu` trước khi chạy.
5. *(Tùy chọn — Việt hóa menu gốc của 3D Slicer)*: nhấp đúp **`cai_tieng_viet.bat`** (cần `LanguagePacks`, đã có sẵn trong gói Core).
6. Mở **3D Slicer**: thanh công cụ nhanh sẽ xuất hiện và **Trạm U Não** tự động mở.

### Trên macOS / Linux

1. Cài **3D Slicer** từ <https://download.slicer.org>.
2. Cài tệp khởi động:
   ```bash
   chmod +x install_workstation.sh
   ./install_workstation.sh
   ```
3. Cài extension (chạy 2 lượt để lượt 2 cài PyTorch sau khi `PyTorchUtils` được nạp):
   ```bash
   SLICER_INSTALL_PROFILE=core /path/to/Slicer --no-splash --no-main-window --python-script "$(pwd)/cai_dat/install_extensions.py"
   SLICER_INSTALL_PROFILE=core /path/to/Slicer --no-splash --no-main-window --python-script "$(pwd)/cai_dat/install_extensions.py"
   ```
   Đổi thành `SLICER_INSTALL_PROFILE=full` nếu muốn cài toàn bộ ~45 extension.

### Đổi ngôn ngữ giao diện (Việt / Anh)

- Mặc định các bảng theo ngôn ngữ của 3D Slicer (`vi_VN` → Tiếng Việt, các ngôn ngữ khác → Tiếng Anh).
- Bấm nút **`EN`** / **`VI`** trên thanh tiêu đề của bảng để chuyển đổi tức thì không cần khởi động lại.
- Hoặc ép ngôn ngữ qua biến môi trường `TRAM3D_LANG=vi` / `TRAM3D_LANG=en`.

### Atlas cho bước dựng bó sợi DTI (Bước 6)

- **MNI152NLin2009aAsym**: tự động tải từ TemplateFlow về `SLICER_MNI_DIR` trong lần chạy đầu.
- **HCP842 (80 bó `.trk`)**: đặt trong `<SLICER_OUTPUT_DIR>/hcp842_atlas/Atlas_80_Bundles/bundles` (hoặc `~/.dipy/bundle_atlas_hcp842/Atlas_80_Bundles/bundles`, hoặc đặt `SLICER_HCP_DIR`). Nếu Python của Slicer đã cài `dipy`, Bước 6 tự tải qua `dipy.data.fetch_bundle_atlas_hcp842()`.

---

## Hành vi khi khởi động & Biến môi trường

Khi cài `slicerrc.py`, mỗi lần mở 3D Slicer trạm sẽ tự động:
1. Đăng ký mô-đun `TramUNao` và gắn thanh công cụ nhanh (`Trạm U Não` / `Viewer 3D`).
2. Tắt `DICOMDiffusionVolumePlugin` đúng dạng mảng QSettings để các chuỗi MRI cấu trúc GE/Siemens không bị nhận nhầm thành DWI.
3. Tự mở **Trạm U Não** ngay khi khởi động (đặt `SLICER_AUTO_OPEN_TRAM_U_NAO=0` nếu chỉ muốn giữ thanh nút bấm).

Xem thêm bảng đầy đủ các biến môi trường và ghi chú kỹ thuật chi tiết tại [QUY_TAC_VA_CAI_DAT.md](QUY_TAC_VA_CAI_DAT.md).

---

## Chạy kiểm thử

Kiểm thử Python thuần:
```bash
python -m unittest discover -s tests -t tests -v
python -m unittest discover -s viet_hoa -p "test_*.py" -v
```

Kiểm thử đầy đủ gồm phần VTK ngoài màn hình (dùng PythonSlicer):
```bash
"<SlicerDir>\bin\PythonSlicer.exe" -m unittest discover -s tests -t tests -v
```

Kiểm thử tích hợp mô-đun trong 3D Slicer chạy ẩn (`TramUNaoTest`):
```bash
"<SlicerDir>\Slicer.exe" --no-splash --no-main-window --ignore-slicerrc --python-script cai_dat/kiem_tram_u_nao.py .\out_test
```

---

## Góp ý, báo lỗi và bảo mật dữ liệu

- Báo lỗi, đề xuất tính năng: [GitHub Issues](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/issues). Ghi kèm phiên bản Slicer, hệ điều hành và nội dung cửa sổ Python.
- **Không đính kèm dữ liệu người bệnh** (DICOM, ảnh chụp có tên hay khuôn mặt, ảnh dựng 3D đầu của người bệnh thật). Hãy tái hiện lỗi trên dữ liệu mẫu công khai của Slicer (mô-đun `Sample Data`, ví dụ `MRBrainTumor1`).
- Hoan nghênh pull request; xem thêm [CONTRIBUTING.md](CONTRIBUTING.md) và [CHANGELOG.md](CHANGELOG.md), chạy bộ kiểm thử ở trên trước khi gửi.

---

## Trích dẫn

Nếu dùng bộ công cụ trong nghiên cứu hay giảng dạy, xin trích dẫn theo [CITATION.cff](CITATION.cff) (GitHub hiện nút **Cite this repository** ở cột bên phải) hoặc mã Zenodo DOI cố định (**[10.5281/zenodo.25658378](https://doi.org/10.5281/zenodo.25658378)** — luôn trỏ về phiên bản mới nhất; bản lưu `v1.0.2`: [10.5281/zenodo.25658379](https://doi.org/10.5281/zenodo.25658379)):

> Bui, S. V. (2026). *3D Slicer Brain Tumor Surgery Workstation* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25658378

---

## Ủng hộ dự án

Nếu bộ công cụ này hữu ích cho công việc nghiên cứu hoặc đào tạo phẫu thuật thần kinh, bạn có thể ủng hộ phát triển dự án qua:

| PayPal | Chuyển khoản ngân hàng (VietQR, Vietcombank) |
|:---:|:---:|
| <img src="assets/donate/paypal.png" alt="Mã QR ủng hộ qua PayPal" width="200" /> | <img src="assets/donate/vietqr.png" alt="Mã VietQR ủng hộ dự án" width="200" /> |
| [Ủng hộ qua PayPal](https://www.paypal.com/donate/?business=drson.hmu%40gmail.com&no_recurring=0&currency_code=USD) (drson.hmu@gmail.com) | Quét bằng ứng dụng ngân hàng bất kỳ |

---

## Tác giả, liên hệ và giấy phép

Phát triển bởi **ThS.BSNT. Bùi Văn Sơn**, Khoa Ngoại Thần kinh và Cột sống, Bệnh viện Đại học Y Hà Nội.

- Liên hệ: **superkent.bui@gmail.com**
- Phát hành theo giấy phép **MIT**: xem [LICENSE](LICENSE.txt) và [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
