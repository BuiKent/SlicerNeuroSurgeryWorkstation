# Trạm Phẫu Thuật 3D U Não, Mạch Máu, Mở Sọ, SEEG & Bó Sợi DTI (3D Slicer)

Tài liệu kỹ thuật lưu trữ kiến trúc, quy tắc thiết kế, bẫy Slicer đã gặp và hướng dẫn cấu hình trạm lập kế hoạch phẫu thuật thần kinh sọ não trên **3D Slicer** (đã kiểm thử trên 3D Slicer 5.12.4), thiết kế theo phong cách viewer 3D chuyên biệt ít rối mắt (lấy cảm hứng từ **3-YMF DICOM WIZARD** của BS. Dmitry Okishev). Xem hướng dẫn nhanh song ngữ tại [README.md](README.md) và [README.vi.md](README.vi.md).

---

## 1. Cấu trúc tệp trong thư mục `slicer_workstation\`

| Tệp | Vai trò |
|---|---|
| `00_segment_tumor_vessels_skull.py` | Phân đoạn đa xung tự thích ứng: Khối u (ngấm thuốc / không ngấm thuốc T1-/FLAIR+), Phù não, Xuất huyết/Hoại tử, Não thất, Động mạch (TOF-MRA), Tĩnh mạch/Xoang (T1+C + SWAN), Cuộn vỏ não khắc rãnh sâu (3D T1 BRAVO) & Xương sọ (ưu tiên CT ≥ 300 HU nếu có, không thì MRI). |
| `01_tractography_pipeline.py` | Tự tách chuỗi DTI theo `StudyInstanceUID`, chuyển đổi `dcm2niix` + `DWIConvert`, đăng ký cứng `b0 -> T1+C`, chạy **UKFTractography 2-Tensor + FreeWater** (2 pha: toàn não `FA ≥ 0.18` + vùng phù/u `0.10 ≤ FA < 0.18`), tách **12 bó sợi HCP842** qua biến dạng phi tuyến MNI ICBM 2009a và tính khoảng cách tối thiểu / P5 tới khối u & vùng phù. |
| `02_slicer_pro_views_and_tract_dock.py` | Khởi chạy **Viewer 3D chuyên biệt (`Neuro3DFloatingPanel`)**: mặc định toàn màn hình chỉ 3D nền tối `#0c1318 → #111a21`, GPU VTK **SSAO**, `Phối cảnh`, điều chỉnh ánh sáng `Xoay sáng / Cao độ`, bảng điều khiển nổi `340 px` bên phải gồm 6 ngăn gấp/mở (có ngăn `Ảnh & Video 3D`), phím tắt **`N`** để ẩn/hiện bảng, nút 1 bấm chuyển `3D` / `3D+2D` / `Slicer`. |
| `03_surgical_planning_suite.py` | Lập kế hoạch phẫu thuật: cắt **cửa sổ mở đồng bộ Da đầu (`R + 6,5 mm`) + Xương sọ (`R = 28 mm`, chỉnh `0–50 mm`)** lộ vành xương sọ, tách `Nắp sọ mở (Craniotomy)`, tự tối ưu 3 đường sinh thiết / điện cực sâu **SEEG Dixi D08** (pitch `3.5 mm`, phân vùng 7 Zones `dTP -> iTP -> sTP`), ống an toàn `5 mm`, **Lát theo kim (Probe's Eye)**, vùng cắt rộng động kinh **EZ +8 mm**, xuất gói **3D STL**. |
| `slicerrc.py` | Tệp cấu hình khởi động mẫu trỏ thẳng vào thư mục `slicer_workstation\` này, tự tắt `DICOMDiffusionVolumePlugin` (tránh lỗi nhận nhầm MRI cấu trúc thành DWI) và gắn thanh khởi chạy nhanh. |
| `cai_dat_slicerrc.bat` | Tập lệnh cài đặt 1 cú nhấp chuột trên Windows: sao lưu `.slicerrc.py` cũ thành `.bak` và chép `slicerrc.py` vào `%USERPROFILE%\.slicerrc.py`. |
| `TramUNao\` | Mô-đun dock **Trạm U Não** (9 bước: nạp ca và nhận diện chuỗi xung, tiền xử lý, phân đoạn u, định lượng, mạch máu, DTI, kế hoạch mổ, hiển thị 3D, xuất). Tự nạp khi Slicer khởi động (`Slicer-34645.ini`), mở nhanh bằng nút **`9 bước`** trên bảng nổi 3D, nút `Trạm U Não` trên thanh công cụ, hoặc menu mô-đun nhóm `Thần kinh`. |
| `cai_extension.bat` + `cai_dat\install_extensions.py` | Cài tự động tiện ích mở rộng tương thích Slicer cho u não: mặc định gói **Core** (12 tiện ích cốt lõi), truyền `--full` để cài gói **Full** (~45 tiện ích mở rộng), rồi cài PyTorch (tự nhận GPU CUDA hoặc CPU; đặt `SLICER_TORCH_BACKEND=cpu` để ép CPU). Nhật ký: `%USERPROFILE%\SlicerBrainTumor3D_out\logs\`. |
| `cai_tieng_viet.bat` + `cai_dat\install_vietnamese.py` | Dựng `viet_hoa\dau_ra\Slicer_vi.ts` (`5.312/5.849` chuỗi, 90,8% — 100% phần văn bản dịch được) rồi cài `Slicer_vi_VN.qm` vào Slicer và chuyển giao diện sang tiếng Việt. Quay lại tiếng Anh: bảng lệnh Python, `slicer.app.settings().setValue('language', 'en_US')`, khởi động lại. |
| `viet_hoa\` | Bộ dịch: `THUAT_NGU.md` (bảng thuật ngữ), `can_dich\` (chuỗi cần dịch theo mức ưu tiên), `ban_dich\` (bản dịch), `viet_hoa.py split/status/build` (build loại mọi bản dịch sai `%1`, `{ten}`, `&`, thẻ HTML). Tệp gốc `goc\Slicer_vi_upstream.ts` tuân theo giấy phép của 3D Slicer (xem `THIRD_PARTY_LICENSES.md`). |
| `cai_dat\kiem_tram_u_nao.py` | Kiểm mô-đun không hiện cửa sổ: bấm nút thật trên ca tổng hợp, chụp dock ra PNG. |
| `tests\` | Test Python thuần (`python -m unittest discover -s tests -t tests -v`). Phần ảnh, video, lớp kính (`test_scene_media`, cần VTK) chạy bằng Python của Slicer (`PythonSlicer -m unittest discover -s tests -t tests -v`, dựng hình ngoài màn hình, không mở cửa sổ; Python thường tự bỏ qua các test cần VTK). |

---

## 2. Hướng dẫn cài đặt từ đầu (Windows / macOS / Linux)

### Bước 1: Cài đặt 3D Slicer
1. Tải và cài đặt **3D Slicer** (đã kiểm thử trên 5.12.4) từ <https://download.slicer.org>.
2. Trên Windows, bộ cài `.bat` tự dò bản Slicer mới nhất trong `%LOCALAPPDATA%\slicer.org\3D Slicer*` hoặc `%ProgramFiles%\Slicer*` (hoặc đặt biến môi trường `SLICER_EXE`).

### Bước 2: Cài đặt Extension
- **Cách nhanh (Windows)**: nhấp đúp `cai_extension.bat` (gói `core`: 12 extension cốt lõi) hoặc chạy `cai_extension.bat --full` (~45 extension).
- **Cách thủ công** trong Extension Manager (`Ctrl + 4`): tối thiểu `PyTorch`, `MONAIAuto3DSeg`, `HDBrainExtraction`, `SegmentEditorExtraEffects`, `SurfaceWrapSolidify`, `SlicerDMRI`, `UKFTractography`, `SlicerVMTK`, `SlicerIGT`, `MarkupsToModel`, `ModelToModelDistance`, `LanguagePacks`.
- Khởi động lại 3D Slicer sau khi cài xong extension.

### Bước 3: Cài đặt tệp khởi động `.slicerrc.py`
- Windows: nhấp đúp `cai_dat_slicerrc.bat`. macOS / Linux: chạy `./install_workstation.sh`.
- Tệp này tự động:
  1. Tắt plugin `DICOMDiffusionVolumePlugin` (đúng dạng mảng QSettings, xem mục 4.C.10) để khi nạp MRI cấu trúc GE/Siemens (`T1 3D`, `FLAIR`, `TOF`) không bị Slicer hiểu nhầm thành DWI. Mô-đun Trạm U Não cũng tự làm việc này khi nạp.
  2. Ghi đường dẫn thư mục trạm hiện tại vào `~/.slicer_tram3d_dir` để `slicerrc.py` tự nhận diện không phụ thuộc đường dẫn cứng.
  3. Gắn thanh công cụ khởi chạy nhanh và tự mở Trạm U Não khi khởi động (đặt `SLICER_AUTO_OPEN_TRAM_U_NAO=0` để tắt tự mở).

### Bước 4: Atlas MNI & HCP842 (cho bước phân tách 12 bó sợi)
- **MNI ICBM 2009a**: tự tải từ TemplateFlow vào `SLICER_MNI_DIR` (chứa `MNI152NLin2009aAsym_1mm_T1w.nii.gz` và mask).
- **Atlas HCP842 (80 bó `.trk`)**: tìm tại `<SLICER_OUTPUT_DIR>/hcp842_atlas/Atlas_80_Bundles/bundles` hoặc `~/.dipy/bundle_atlas_hcp842/Atlas_80_Bundles/bundles` (có thể đổi bằng `SLICER_HCP_DIR`, hoặc tự tải qua `dipy.data.fetch_bundle_atlas_hcp842()` nếu có `dipy`).

---

## 3. Cách sử dụng nhanh

1. **Mở ca đã dựng sẵn (`.mrb`)**: Mở 3D Slicer → tự động vào thẳng chế độ **`Cửa sổ mổ`** toàn màn hình 3D với bảng nổi `Trạm 3D U não` bên phải.
2. **Chạy trọn bộ từ ca DICOM mới**:
   - Bấm nút **`Mở ca mới`** ở đáy bảng nổi (hoặc bấm `Slicer` → mở module `DICOM`), nạp các chuỗi MRI/CT của đúng ca bệnh (`T1+C`, `T1`, `FLAIR`, `T2`, `TOF-MRA`, `SWAN`, `DTI`, `CT` nếu có).
   - **Dựng từng phần, không dựng hết một lúc** (người dùng chốt 13/12/2026): mở Viewer 3D (nút **`Viewer 3D`** trên thanh công cụ, hoặc Bước 8) chỉ hiện ngay những gì ca đã có, không tự chạy script 00, 01, 03 nữa. Ngăn đầu tiên của bảng 3D, **`Dựng từng phần`**, liệt kê bốn phần kèm trạng thái `Đã có` / `Chưa có` và nút riêng: `U não` (nút `Tách u (AI)`; `Đã có` khi có khối u bất kỳ, của AI hay của script 00) → mở Bước 3 của Trạm U Não; `Mạch máu, vỏ não, sọ` → script 00; `Bó sợi DTI` → script 01; `Kế hoạch mổ, SEEG` → script 03. Dựng xong phần nào, Viewer tự dựng lại cảnh để hiện phần đó; `Cập nhật 3D` dựng lại cảnh bằng tay (ví dụ sau khi chạy lại AI). Chưa chạy script 00 thì Viewer lấy khối u AI của Bước 3 (`U não`) làm `U não 3D`; chạy script 00 sau đó thì script 00 dùng khối u AI đó thay cho khối u theo ngưỡng của nó (trước đây chỉ dùng khi khối u theo ngưỡng rỗng, nên khối u bác sĩ đã duyệt bị đè). Muốn quay lại kiểu cũ (mở là dựng hết): biến môi trường `SLICER_VIEWER_AUTOBUILD=1`.
   - Nút **`Viewer 3D`** trên thanh công cụ nhanh (hoặc chạy `exec(open(os.path.join(os.environ["SLICER_TRACTO_DIR"], "02_slicer_pro_views_and_tract_dock.py"), encoding="utf-8").read())` trong Python Console `Ctrl + 3`).
3. **Phím tắt & thao tác trên Viewer 3D**:
   - **`N`**: Ẩn / Hiện toàn bộ bảng nổi bên phải (khi ẩn còn nút nhỏ `Trạm 3D (N)` ở góc trên phải).
   - **Chuột trái**: Xoay 3D | **Chuột giữa**: Kéo (Pan) | **Con lăn**: Phóng to / Thu nhỏ.
   - **Đầu bảng nổi**: `3D` (toàn màn hình 3D) | `3D+2D` (3 lát MRI + 3D, bảng tự dời sang trái) | `Slicer` (hiện lại menu/toolbar gốc) | `Ẩn`.
   - **Kéo thanh `Mở 0..50mm`**: Co giãn đồng thời cửa sổ mở xương sọ (`R`) và da đầu (`R + 6,5 mm`).
   - **Ngăn `Ánh sáng & Góc nhìn`**: Bật/tắt `Nổi khối SSAO`, `Phối cảnh`, xoay đèn `Xoay sáng (-180°..180°)` và `Cao độ (-45°..85°)`.
   - **Ngăn `Ảnh & Video 3D`** (13/12/2026, theo hai video bài giảng người dùng gửi; bổ sung `Mở vòm sọ` 26/12/2026). Bốn kiểu hình, chọn kiểu nào thì khung tự chuyển về chỉ 3D, không lát cắt:
     - `Đầu kính`: da đầu và vỏ não thành "kính" chỉ sáng ở viền (shader rim trên VTK, không phải độ mờ đều), não thất xanh, u và động mạch đỏ, tĩnh mạch đỏ tím, nền xanh đậm, tắt SSAO. Màu chỉ là màu hiển thị (`SetSegmentOverrideColor`), không đổi màu gốc của phân đoạn; rời kiểu là trả lại.
     - `Não thật`: vỏ não màu hồng, đáy rãnh tô tối theo độ sâu, SSAO, nền xám; bấm `Cắt dọc` để cắt theo mặt phẳng dọc giữa, `Đảo` đổi nửa bị cắt. Vỏ não ở đây **dựng thẳng từ ảnh T1** (ưu tiên T1 không thuốc), lấy đường ranh giới chất xám / dịch não tủy trong mặt nạ não HD-BET mà Trạm U Não đã tách sẵn; chưa có mặt nạ đó thì dùng vỏ não của script 00 nới 2 mm làm vùng bao. Lý do (13/12/2026): mặt nạ "Cuộn vỏ não" khắc rãnh bằng ngưỡng rồi làm mịn 1,2 voxel mất hết rãnh hẹp; trên ca lát 1 mm nó chỉ còn lỗ thủng. Rãnh được tô tối theo khoảng cách tới "vỏ bọc" trơn của não (mặt nạ não làm mịn 3 mm), không theo độ cong của lưới (đo trên lưới tam giác thì độ cong nhiễu quá, đáy rãnh còn ra dương). Không dựng được vỏ não từ T1 thì quay về mặt nạ cũ và ghi lý do ở dòng trạng thái.
       - **Từ 24/12/2026 vỏ não dựng từ chất trắng ra ngoài** (cách FreeSurfer dựng mặt pial; `scene_media.cortex_from_white`): chỉnh trường sáng N4 trong mặt nạ não → ngưỡng Otsu ba lớp (dịch não tủy / chất xám / chất trắng, tự viết, không cần scikit-image) → khối chất trắng lớn nhất, lấp lỗ (não thất, nhân xám trung ương) → mặt vỏ não cách chất trắng `3,5 mm`, bị cắt lại ở chỗ T1 là dịch não tủy (nhưng không bao giờ trong 1 mm sát chất trắng) và ở mép mặt nạ não. Lý do: trên ca T1 BRAVO 1 mm, đường đồng mức T1 cũ dính hai bờ của phần lớn rãnh (thể tích từng phần); cách mới cho hồi tròn, rãnh hẹp và sâu. Đã so các độ dày 1,5 / 2 / 2,5 / 3 / 3,5 mm trên ca đó: 1,5 - 2 mm hồi mảnh như sợi giun, 3,5 mm giống não thật nhất. T1 không có tương phản xám/trắng thì tự quay về đường đồng mức cũ.
       - Mặt chất trắng được vẽ ngay dưới vỏ não: bình thường bị che, bấm `Cắt dọc` thì thấy dải chất xám bọc chất trắng thay cho vỏ rỗng.
     - `Bó sợi + u`: hiện mọi bó sợi, kể cả CC (CC mờ 30 % vì nó dày, che các bó khác), u đặc đỏ, phù mờ, không hiện gì khác. Góc trên trái khung 3D có chú thích "Bó sợi gần u nhất" (min và P5, mm), **tính lại ngay trên cảnh đang mở** theo đúng định nghĩa của script 01 (khoảng cách từ điểm sợi tới voxel u ngấm thuốc, không ngấm, xuất huyết, hoại tử; không tính phù). Không lấy từ `tractography_report.json` vì tệp đó được nhận cho bất kỳ ca nào trùng tên bó, nên có thể là số của ca khác.
     - `Mở vòm sọ` (`Open skull`, `scene_media.capped_skull_cut` / `make_open_skull_actor`): ghép nguyên hộp sọ (nối lại nắp sọ mở nếu đã chạy script 03, với CT giữ sâu tới `MNI Z ≥ -105 mm` để thấy hốc mắt và gò má) rồi cắt ngang bằng `vtkClipClosedSurface` (`GenerateFacesOn`) tạo vành xương cắt đặc phẳng nhìn thẳng xuống nền sọ; ẩn da đầu, vỏ não và lát 2D, tô khối u màu tím tách bạch với cây động mạch đỏ, mặc định bật 2 bó vận động `CST_L`/`CST_R` cùng 2 bó gần u nhất theo màu hướng sợi `DEC` (bấm `Hiện hết bó` hoặc từng nút bó sợi để bật thêm) vươn nguyên vẹn lên trên mặt cắt xương sọ; kéo thanh trượt `Z` ở ngăn `Ánh sáng & Góc nhìn` để nâng/hạ mặt cắt trực tiếp, `Đảo` để lật nửa cắt.
     - `Kính` bật/tắt lớp kính trên bất kỳ kiểu nào; `Xoay` quay chậm để xem hay trình chiếu.
     - `Ảnh` lưu PNG đúng khung 3D; `Video` ghi MP4 H.264 xoay 360° quanh trục dọc của màn hình trong `6 / 10 / 15 / 20 giây` (30 khung/giây), bấm lại (`Dừng`) để huỷ, tệp dở bị xoá. Tệp lưu ở `%USERPROFILE%\SlicerBrainTumor3D_out\3D_media\` (hoặc `SLICER_MEDIA_DIR`, nút `Thư mục`), tên chỉ có ngày giờ (`3D_view ...`, `3D_turntable ...`), không có tên người bệnh. `ffmpeg` lấy theo thứ tự: cài đặt của mô-đun Screen Capture, `SLICER_FFMPEG`/`FFMPEG_PATH`, thư mục `bin/` của trạm, rồi `PATH`. Bảng nổi và dòng gợi ý phím là lớp Qt nên không có trong ảnh, video; chú thích bó sợi thì có.
   - **Ngăn `Mổ 3D`** (24/12/2026; `TramUNaoLib/surgery_3d.py`, test `tests/test_surgery_3d.py`):
     - `Cảnh mổ`: thay da đầu, xương sọ, vỏ não của nút 2 bằng bốn lớp cắt được: `Da đầu`, `Xương sọ`, `Vỏ não` (bản dựng từ chất trắng ở trên), `Chất trắng`. Lớp nào ca chưa có thì bỏ qua. U, mạch máu, não thất, bó sợi vẽ bên trong. Lần đầu bấm phải chờ dựng vỏ não (khoảng 15 - 60 s).
     - `Mở lớp` (0 → 4): mở dần từ ngoài vào trong theo đường từ điểm vào tới u. Điểm vào là điểm vào của đường kim đầu tiên nếu đã có kế hoạch mổ, chưa có thì là điểm da đầu gần u nhất. Mỗi lớp sâu hơn mở hẹp hơn 14 % (kiểu cửa sổ mổ bậc thang), nên lớp trên vẫn thấy quanh lớp dưới. Nhát mở chỉ đi tới mặt phẳng qua u, không xuyên sang nửa đầu bên kia. `Cửa sổ` 15 - 60 mm là bán kính lớp da.
     - `Bút gọt` (3 / 5 / 8 / 12 mm): bật bút rồi bấm hoặc kéo chuột trái trên đầu để gọt. Mỗi cú bấm chỉ gọt lớp đang bấm trúng và các lớp ngoài nó, nên bấm lại cùng chỗ là xuống thêm đúng một lớp (một quả cầu 7 mm đặt ở da đầu từng ăn luôn xương sọ nằm sâu 6 mm). Kéo chuột không bao giờ sâu hơn lớp bắt đầu nhát kéo. Bấm ra ngoài đầu thì chuột trái vẫn xoay khung. `Hoàn tác` bỏ nhát cuối, `Xoá gọt` bỏ hết nhát bút (không đụng `Mở lớp`). Tắt bút để xoay bằng chuột trái như thường.
     - `Tư thế` (nằm ngửa / nằm sấp / nằm nghiêng trái / nằm nghiêng phải / ngồi), `Đường mổ` (8 mẫu kinh điển: Pterional phải/trái, Supraorbital, Liên bán cầu/Cạnh xoang, Park-bench sau xoang sigma phải/trái, Concorde sấp, Hố sau ngồi), `Nâng bàn` (`0–30°`, tự tắt ở tư thế ngồi), `Xoay đầu` (±90°), `Cúi/ngửa` (±40°), `Nghiêng` (±40°) và nút 1 bấm **`Gợi ý tư thế`** (`suggest_pose_for_target`, xoay trục từ u tới điểm vào về gần thẳng đứng trong giới hạn cổ an toàn `|xoay| ≤ 60°`, `cúi/ngửa ∈ [-25°, 30°]`, `|nghiêng| ≤ 20°`; chỉ là điểm xuất phát hình học, hợp với u vòm sọ, còn đường pterional hay liên bán cầu theo trọng lực phải chỉnh tay): đặt camera vào mắt phẫu thuật viên đứng ở đầu bàn mổ (ngồi: đứng sau đầu), nhìn xuống 50°, hướng vào u. Đầu không bị dịch trong cảnh (phân đoạn, bó sợi, đường kim giữ nguyên toạ độ), chỉ camera và hệ `Bàn mổ` (thân người phủ khăn mổ, cổ nối uốn động khớp màu da đầu, mặt bàn nghiêng theo góc `Nâng bàn` trên trục nâng trong khi chân đế và sàn phòng mổ nằm phẳng trên phương ngang thật, kèm kẹp sọ Mayfield 3 đinh gồm 1 đinh đơn + 2 đinh rocker xoay, tất cả `PickableOff` để không cản bút gọt) xoay theo nghịch đảo góc đầu. Nút `Toàn thân` lùi sang góc 3/4 thấy trọn người bệnh trên bàn mổ; nút `Bàn mổ` bật/tắt thân và bàn mổ. Góc trên trái khung 3D ghi tư thế (kèm góc nâng bàn) và lớp đã mở, nên có trong ảnh và video.
     - Rời `Cảnh mổ` (chọn kiểu khác) thì các lớp và bút được gỡ khỏi khung 3D; quay lại thì các nhát gọt vẫn còn.
     - **Hành lang mổ tùy chỉnh** (25/12/2026; `corridor_clearance`, `corridor_actor`, `path_view_camera` trong `surgery_3d.py`, test `CustomPathTest`): `Vẽ` tạo node markups `Đường mổ tùy chỉnh` (tên tiếng Việt là khoá dữ liệu, lưu cùng cảnh `.mrb`) và bật chế độ đặt điểm của Slicer, tắt bút gọt. Hai cú bấm trên 3D hay lát cắt là điểm vào và điểm đích; điểm xa tâm u hơn luôn là điểm vào, bấm theo thứ tự nào cũng được. Mỗi lần thêm, kéo, xoá điểm thì một lượt cập nhật (gộp sự kiện trong 60 ms): ống hành lang `Ø 5/10/15/20 mm` vẽ thẳng lên renderer (không pickable), khoảng hở = khoảng cách tới trục đường mổ trừ bán kính ống, tính trên đỉnh bề mặt động mạch, tĩnh mạch, não thất (segment của `U não 3D`) và mọi điểm của từng bó sợi; đỏ là lấn vào ống, vàng là cách ống ≤ 3 mm (`NEAR_MM`, chỉ là dải hiển thị). Cửa sổ `Mở lớp` đi theo đường vừa vẽ; `ensure_surgical_cut` ưu tiên đường tự vẽ hơn đường kim của script 03. `Nhìn dọc` đặt camera ngoài điểm vào nhìn xuống đích và tạm ẩn bàn mổ (tay kẹp Mayfield che đường vào phía bên). Nhãn markups bị tắt vì phông nhãn của Slicer không có chữ Việt ("Đng m tùy chnh"). Đo trên ca T1 BRAVO 1 mm (Slicer chạy ngầm): đặt đường lần đầu 1,4 s (kèm đọc 370 nghìn điểm bề mặt mạch máu, não thất), kéo điểm vào 10 bước thì tĩnh mạch từ 0,7 mm thành 1,7 mm; ca này chưa có bó sợi DTI nên phần bó sợi mới chỉ có test tổng hợp.
     - Đo trên ca T1 BRAVO 1 mm (24 - 25/12/2026, Slicer chạy ngầm, cửa sổ ngoài màn hình, chuột giả lập bằng sự kiện VTK):
       - Vỏ não kiểu mới: 25 s (lần đầu mở Não thật).
       - Dựng 4 lớp khi bấm `Cảnh mổ`: 5 - 6,5 s (da 0,17 triệu điểm, sọ 0,52, vỏ não 0,68, chất trắng 0,76).
       - Mỗi bậc `Mở lớp`: 1,1 - 1,2 s. Mỗi cú gọt: 0,21 - 0,33 s. Nhát kéo 25 bước chuột: 3 - 3,6 s.
       - Bản đầu cắt lại cả lớp mỗi lần và dùng `vtkCellPicker`: một cú gọt mất 4 - 8 s, nhát kéo 13 bước mất 102 s. Nay chỉ bỏ tam giác nằm trọn trong vùng gọt, chỉ cắt dải mép, và chỉ dựng lại lớp vừa đổi. Picker là `vtkPropPicker` (phần cứng): 90 ms so với 1,8 s mỗi lần chọn.
     - Da đầu của lớp cắt được dựng lại từ T1 trên lưới khoảng 1 mm (`scene_media.head_surface`, Gaussian 1,5 mm, lấp kín từng lát cắt ngang). Da đầu của script 03 (lưới 2 mm) có vân bậc thang như đường đồng mức ở đỉnh đầu.
     - Camera của tư thế mổ lùi đủ xa để thấy cả đầu (`fit_distance`) mà vẫn nhắm vào u.
4. **Menu nổi 9 bước của Trạm U Não (`TramUNaoFloatingWizard`)**:
   - Mở mô-đun Trạm U Não (nút `9 bước` trên bảng 3D, thanh công cụ, hoặc menu mô-đun) → 9 bước hiện thành **menu nổi rộng `340 px` (bằng bảng 3D) ở góc trên phải khung ảnh**, cột mô-đun bên trái tự ẩn để khung ảnh rộng hết cỡ. Chữ hệ thống lớn (125 %) làm trang rộng hơn thì menu tự nới tới `520 px`; menu không bao giờ cuộn ngang (trước đây nó cuộn sang phải, mất cột tên của bảng đo và chữ đầu dòng).
   - Đầu menu: `▾ Trạm U Não` (gập/mở thân menu) | `Dock` (trả 9 bước về cột trái như cũ và nhớ lựa chọn) | `Ẩn` (thu thành nút nhỏ `Trạm U Não (N)`).
   - Dòng `•  i / 9  ·  tên bước`, hàng chip `1 … 9` để nhảy bước, đáy có `← Trước`, `Sau →`, `Đóng`; dòng trạng thái nằm dưới cùng; góc dưới trái có dòng gợi ý phím.
   - **`N`** ẩn/hiện menu nổi. Bảng 3D (`Neuro3DFloatingPanel`) cũng dùng phím `N`, nên menu nổi mở thì bảng 3D tự gập và nhả phím `N`; bấm `Viewer 3D chuyên biệt` (bước 8) thì ngược lại.
   - Muốn dùng kiểu dock cũ: bấm `Dock` một lần (lưu `TramUNao/FloatingMenu=false`); bấm `Menu nổi` trong cột mô-đun để bật lại.
5. **Mỗi bước một nút chạy tự động (người dùng chốt 01/12/2026)**: nút xanh ở đầu mỗi bước làm trọn việc của bước đó; nút phụ gấp trong `Công cụ khác`. Người dùng vẫn sửa được sau khi máy làm (`Chỉnh tay`, `Công cụ khác`).

   | Bước | Nút chính | Máy tự làm |
   |---|---|---|
   | 1 | `Nạp DICOM` | Nạp xong tự đoán vai trò từng chuỗi (kể cả tên kiểu BraTS `t1c/t1n/t2f/t2w`) |
   | 2 | `Tự căn chỉnh các chuỗi` | BRAINSFit cứng mọi chuỗi có vai trò về T1 có thuốc, cố định phép biến đổi, đánh dấu `TramUNao.RegisteredTo` để không căn lại |
   | 3 | `AI tách u` (chọn `Loại u`: thần kinh đệm / màng não / di căn) | Căn chỉnh nếu chưa → đưa FLAIR, T1C, T1, T2 về lưới T1C → tách sọ HD-BET (tùy chọn, tiến trình riêng) → MONAIAuto3DSeg BraTS → ghi vào `U ngấm thuốc`, `Hoại tử`, `Phù quanh u` (giữ nguyên `Xuất huyết`) → tự `Đo` → viền mịn. Bấm lại khi đang chạy = `Dừng AI` |
   | 4 | `Đo` | Thể tích, D1, D2, đường kính 3D; vẽ đường D1 (vàng), D2 (xanh) lên lát đo và đưa các lát cắt tới đó; bấm một dòng của bảng để xem đường đo của phân đoạn đó. Nút phụ `So sánh hai lần chụp`: AI tách u lần chụp sớm nhất và muộn nhất (theo ngày giờ DICOM), mỗi lần một bộ phân đoạn `U não <ngày giờ>`, báo thể tích u ngấm thuốc `Lần 1` / `Lần 2` và tỷ lệ giảm (chỉ là EOR nếu lần 2 là ảnh sau mổ), bảng `So sánh hai lần chụp` |
   | 5 | `Tự dựng mạch máu và giải phẫu` | Script 00 |
   | 6 | `Tự dựng bó sợi DTI` | Script 01 |
   | 7 | `Tự lập kế hoạch mổ` | Script 03 |

   - **Bước 5, 6, 7 chỉ dựng vật liệu, chưa dựng cảnh** (05/12/2026): sau mỗi script, lát cắt trả về T1C (bỏ lớp `DTI_MD`, `DTI_BrainMask` CLI tự đè lên), 3D ẩn `Vỏ não & Xương sọ 3D` và bó sợi toàn não; menu nhảy sang bước 8. Cảnh 3D hoàn chỉnh chỉ có khi bấm `Viewer 3D chuyên biệt`. Một ca đã chạy bước 5 và 6 mà không bấm bước 8 thì lát cắt hiện bản đồ DTI và 3D bị vỏ não che.
   | 8 | `Viewer 3D chuyên biệt` | Script 02 (lần đầu), sau đó chỉ chuyển màn |
   | 9 | `Lưu cảnh (.mrb)` | Lưu một tệp đủ ảnh, phân đoạn, số đo |

   - Thời gian đo trên máy này (CPU, 01/12/2026): cài thư viện MONAI lần đầu 107 s, tải mô hình BraTS 37 s, suy luận một ca BraTS 141 s.
   - **Chạy hoàn toàn trên máy, không gọi API.** Chỉ lần đầu cần mạng để tải thư viện MONAI, mô hình BraTS (GitHub) và trọng số HD-BET; sau đó chạy không cần mạng.
   - **Tách sọ chạy sẵn và nhớ mặt nạ não** (03/12/2026): nạp đủ ca (T1C, T1, T2, FLAIR cùng lần chụp) là HD-BET tự chạy nền sau 3 s yên cảnh (ô `Tách sọ sẵn ngay khi nạp đủ ca`); mặt nạ được giữ trong cảnh (`Mặt nạ não - <T1C>`, thuộc tính `TramUNao.BrainMaskFor`), nên bấm `AI tách u` sau đó, hay bấm lại để đổi loại u, chỉ còn chờ AI 1 - 2 phút. `Dừng AI` dừng cả HD-BET đang chạy. Không bao giờ tải gì về khi chạy nền (`hd_bet_ready`).
   - **Đường kính bỏ qua đốm nhỏ**: D1, D2, đường kính 3D tính trên các mảnh từ 0,1 ml trở lên (mảnh lớn nhất luôn được giữ); thể tích vẫn tính mọi voxel. Đốm hoại tử 0,04 ml từng làm đường kính 3D lên 108,5 mm.
   - Tên chuỗi Siemens `t2_swi3d_tra_p2` nhận là SWI (trước bị xếp T2).
   - **Sợi DTI trên lát cắt, tẩy sợi** (05/12/2026, Bước 6): ô `Sợi trên lát cắt` vẽ mọi đoạn sợi nằm trong lớp dày `6 mm` (chỉnh 1 - 40 mm) quanh lát, chiếu lên lát, cùng màu bó trong 3D, như app Dcom (`FIBER_SLAB_DEFAULT_MM`); trước đây Slicer chỉ chấm chỗ sợi cắt qua mặt phẳng nên 2D gần như trống. Tự bật sau Bước 6 và Bước 8. `Tẩy sợi` rồi bấm lên lát cắt: bỏ mọi sợi đi qua trong 3 mm quanh điểm bấm; `Hoàn tác tẩy` lấy lại từng lần. Ống sợi 3D mảnh lại 0,2 mm (trước 0,42 mm), thanh độ dày ở bảng 3D từ 0,1 mm. Sửa u không tự tính lại bó sợi.
   - **Da đầu, xương sọ, vỏ não mịn hơn** (05/12/2026): làm mịn ở mặt nạ trước khi dựng lưới (đầu đặc Gaussian 2,5 mm, xương sọ 2 mm thay 0,9 mm trên lưới 2 mm, vỏ não σ khoảng 1,1 mm thay 0,6 mm). Đo trên khối cầu gồ 2 - 4 mm: làm mịn lưới chỉ giảm sai số 2,40 xuống 2,37 mm, Gaussian mặt nạ 2 mm xuống 1,60 mm, 3 mm xuống 1,22 mm, thể tích đổi dưới 1 %.
   - **Lát cắt luôn ở T1C** (05/12/2026): nạp ca xong lát cắt hiện T1C (trước là chuỗi nạp cuối, ví dụ DWI b1000); bản sao tạm của AI (`AI T1C`, `AI T2`, mặt nạ não) không còn chiếm lát cắt khi AI chạy (`update_display=False`), AI xong hay dừng đều trả lát cắt về T1C. Lần đầu bấm `Viewer 3D chuyên biệt`, menu 9 bước và dòng gợi ý của nó tự ẩn (trước nằm đè lên bảng 3D).
   - **Viền u không còn bậc thang 1 mm** (05/12/2026): AI chạy trên lưới 1 mm; chép thẳng sang T1C 0,49 mm thì mỗi voxel AI thành 2 × 2 ô nên viền trên lát cắt và bề mặt 3D có bậc 1 mm, làm mịn hiển thị (cỡ voxel T1C) không xóa được. Nay mặt nạ AI được làm tròn (Gaussian nửa voxel AI, cắt 0,5) trước khi ghi vào phân đoạn (`smooth_upsampled`); trên khối cầu thử, số voxel lệch so với hình thật giảm từ 1.784 xuống 1.056, thể tích đổi khoảng 1 %. T1C vốn 1 mm thì giữ nguyên.

---

## 4. Quy tắc thiết kế & kỹ thuật BẮT BUỘC (đã chốt với người dùng)

### A. Quy tắc giao diện Viewer 3D chuyên biệt
1. **Tách biệt hoàn toàn khỏi giao diện xem DICOM thông thường**: Khi xử lý u não / lập kế hoạch mổ, mặc định mở chế độ toàn màn hình 3D (`OneUp3DView`) trên nền tối, ẩn mọi menu/toolbar/module panel rườm rà của Slicer; luôn có nút 1 bấm `Slicer` và `3D+2D` để quay lại khi cần.
2. **Menu nổi thu gọn dạng ngăn gấp/mở (`Neuro3DFloatingPanel`)**: Rộng `340 px` (cùng bề rộng menu 9 bước, chữ hệ thống lớn thì cả hai cùng nới tới `520 px`), tự co chiều cao vừa khít các ngăn đang mở và đo lại mỗi 250 ms (trước đây chỉ đo một lần lúc dựng, trước khi Qt áp stylesheet, nên bảng co nhỏ, nội dung phải cuộn, tới khi bấm mở một ngăn hay ẩn/hiện bảng mới to ra; người dùng báo 13/12/2026), hỗ trợ phím `N` ẩn/hiện; ưu tiên các tác vụ dựng u, mạch máu, mở cửa sổ da+sọ, DTI, SEEG thay vì công cụ đọc lát DICOM cơ bản.
3. **Chuẩn nút điều khiển**: Dùng duy nhất nhãn chữ gọn rõ hoặc icon chuẩn — **không ghép icon + chữ thừa** trên cùng một nút, không gắn tooltip dài dòng.

### B. Quy tắc hình học 3D, độ mịn & giải phẫu
1. **Làm mịn & tăng chi tiết lưới chuẩn cao (`v2_high_detail_subdiv`)**:
   - Dùng `vtkAdaptiveSubdivisionFilter` (`MaximumEdgeLength = 0.42 mm` cho Khối u, Phù, Mạch máu, Não thất, Vỏ cắt EZ +8mm; `0.58 mm` cho Cuộn vỏ não, Xương sọ, Nắp sọ, Da đầu) + `vtkWindowedSincPolyDataFilter` (`30` passes, `PassBand = 0.06`).
   - **CẤM** dùng `vtkLoopSubdivisionFilter` hoặc `vtkLinearSubdivisionFilter` (gây lỗi VTK trên lưới không đa tạp / non-manifold).
   - Đường viền lát cắt 2D dùng `PreferredDisplayRepresentationName2D = "Closed surface"` và `SliceIntersectionThickness = 1` để nét cắt cong mịn, không răng cưa bậc thang voxel.
   - Áp dụng cho **mọi** bộ phân đoạn tạo mới, kể cả mô-đun `TramUNao` (`TramUNaoLogic.smooth_display`, độ mịn `0.5`, đánh dấu thuộc tính `TramUNao.SmoothDisplay`). Bẫy đã gặp 29/11/2026: mỗi lần sửa labelmap Slicer xóa bề mặt, và Segment Editor tự chuyển 2D về labelmap khi bắt đầu chỉnh, nên viền mịn chỉ giữ được nếu đặt lại khi rời Segment Editor (`refresh_smooth_display`, gọi khi đổi mô-đun, khi vào Trạm U Não, khi Đo, Phân đoạn 3D, Xuất STL). Trong lúc đang tô thì để viền voxel để thấy đúng vùng đã tô.
   - Dựng hình khối (volume rendering) bật `VolumeRenderingSurfaceSmoothing` + chất lượng `Normal` + `OversamplingFactor 2` để hết vân gỗ trên MRI lát dày.
   - Cuộn vỏ não khắc rãnh sâu (`deep sulcal CSF carving`) dựa trên 3D T1 BRAVO kết hợp ngưỡng giải phẫu chuẩn (không nới ngưỡng làm phình não thất).
2. **Cửa sổ mở đồng bộ Da đầu + Xương sọ (`apply_virtual_craniotomy`)**:
   - Xương sọ cắt bán kính `R` (mặc định `28 mm`), tách riêng nắp sọ `Nắp sọ mở (Craniotomy)`.
   - Da đầu 3D cắt rộng hơn `R + 6,5 mm` để lộ rõ vành xương sọ quanh cửa sổ mổ.
   - Lưu nguyên bản chưa cắt vào `_cache_full_skull.npy` và `_cache_full_scalp.npy` để thanh trượt `Mở 0..50mm` thay đổi kích thước không bị mất dữ liệu.
3. **Kiến trúc 2 node MRML tách biệt**:
   - `Node 1` (U, Phù, Máu/Hoại tử, Não thất, Động mạch TOF, Tĩnh mạch T1+C, Vùng cắt rộng +8mm).
   - `Node 2` (Cuộn vỏ não, Xương sọ, Nắp sọ mở, Da đầu 3D) — gắn `ClipModels` chỉ cắt `Node 2` để không cắt mất khối u hay bó sợi.

### C. Quy tắc lập trình Slicer 5.12.4 & phòng bẫy đã gặp
1. **PythonQt Properties**: Trong Slicer PythonQt, `slider.value`, `widget.width`, `widget.height`, `combo.currentIndex` là **thuộc tính số nguyên**, KHÔNG gọi `()` (gọi `.value()` gây `TypeError`). `findChildren("QWidget")` chỉ truyền 1 tham số rồi tự lọc theo `child.objectName`.
2. **Tên phân đoạn khi import labelmap**: Trước khi gọi `ImportLabelmapToSegmentationNode`, bắt buộc đặt `tmp_vol.SetName(name)` để tránh segment bị mang tên rác `_tmp_sp_*`.
3. **Đường dẫn lưu trữ ASCII & `.mrb`**: Luôn gán đường dẫn lưu ASCII (`seg_tumor_vessels.seg.nrrd`, `seg_gyri_skull.seg.nrrd`, `roi_peritumoral.mrk.json`, `seeg_contacts.mrk.json`) để Slicer không sinh XML lỗi ký tự `&` khi lưu `.mrb`/`.mrml`. Chỉ nén lại `.mrb` khi đặt `SLICER_SAVE_MRB=1` để mở giao diện nhanh.
4. **Khoảng cách SignedMaurerDistanceMap**: Cắt khung bao quanh khối u `±16 mm` trước khi tính `SignedMaurerDistanceMap` (tránh chạy trên toàn thể tích 70 triệu voxel mất ~50 giây).
5. **Cách ly cache & bảo mật dữ liệu bệnh nhân**: Tách cache theo `study_<sha1[:10]>` từ `StudyInstanceUID`; tuyệt đối không ghi họ tên, mã bệnh nhân (PII) vào mã nguồn, báo cáo hay nhật ký.
6. **Thuộc tính vai trò chuỗi là `TramUNao.Role` (R hoa)**: tên thuộc tính MRML phân biệt hoa thường. Script 00 - 03 từng đọc `TramUNao.role` nên bỏ qua vai trò người dùng chọn ở Bước 1 (sửa 01/12/2026).
7. **MONAIAuto3DSeg với MONAI 1.6 thiếu `pynrrd`**: script suy luận `import nrrd` lỗi, AI thoát mã 1. Trạm U Não tự `pip_install("pynrrd")` trước khi chạy (`ensure_ai_packages`).
8. **MONAIAuto3DSeg ghép nhiều chuỗi theo kích thước mảng, không theo tọa độ**: chuỗi khác lưới bị co giãn sai chỗ. Phải căn chỉnh rồi `BRAINSResample` mọi chuỗi về lưới T1C trước (`resample_onto`). Nhãn đầu ra BraTS: 1 Necrosis → `Hoại tử`, 2 Edema → `Phù quanh u`, 3 Neoplasm → `U ngấm thuốc`.
9. **HD-BET chạy trong tiến trình riêng** (`TramUNaoLib/hd_bet_mask.py` qua `PythonSlicer`): gọi thẳng `HDBrainExtractionToolLogic.process` sẽ khóa giao diện 5 - 10 phút trên CPU. Đo trên lưới 1 mm: HD-BET 360 - 513 s, AI 66 - 117 s (dòng trạng thái ghi đúng hai khoảng này). Tách sọ lỗi hoặc mặt nạ não dưới 400 ml thì **dừng hẳn**, không chạy AI trên ảnh chưa tách sọ. Bản sao T1C và mặt nạ não ghi cho HD-BET bị xóa khỏi `%TEMP%` khi xong, dù thành công hay lỗi (review 03/12/2026 thấy 35 tệp, 534 MB ảnh ca thật còn sót).
    - Bước 2 chỉ căn chỉnh các chuỗi cùng lần chụp với ảnh chuẩn; ô ảnh chuẩn do máy tự điền được chọn lại khi nạp thêm lần chụp đầy đủ hơn, ô người dùng đã chọn tay thì giữ.
10. **Tắt `DICOMDiffusionVolumePlugin` phải ghi dạng mảng QSettings** (`DICOM/disabledPlugins/size` + `1/<tên plugin>=disabled`, như `DICOM.py` của Slicer). Khóa đơn `DICOM/disabledPlugins/DICOMDiffusionVolumePlugin=true` mà `slicerrc.py` cũ ghi bị Slicer bỏ qua: trên máy này mọi chuỗi GE vẫn nạp thành `... - as DWI Volume`, Bước 1 gán DWI cho T1C, T2, FLAIR (ca lưu trữ, 01/12/2026). Nay `TramUNao.disable_dicom_plugin` ghi đúng dạng, chạy cả khi không có `.slicerrc.py`.
11. **Tên chuỗi trên 46 ca lưu trữ** (01/12/2026): `3D AX T1 BRAVO C-` là T1 **trước** tiêm (phải đọc dấu `-` trước khi chuẩn hóa tên); `Sag T1 FLAIR` là T1, không phải FLAIR; thẻ DICOM `ContrastBolusAgent` (0018,0010) **không dùng được** vì chuỗi trước tiêm của GE cũng mang `10 Gd`. Một thư mục ca chứa nhiều lần chụp khác ngày: AI chỉ lấy chuỗi cùng study với T1C chuẩn (`volume_for_role(..., same_study_as=)`), và khi có nhiều T1C thì chọn T1C thuộc lần chụp có đủ nhiều chuỗi AI cần nhất (`ai_reference`). Ca 38: hai T1C cùng cỡ, máy từng chọn lần chụp **sau mổ** chỉ có T1C + FLAIR, AI tô vào ổ mổ; sau khi sửa chọn đúng lần chụp trước mổ đủ 4 chuỗi.
    - Kiểm định trên ca lâm sàng (02/12/2026, CPU): ca 34 u thần kinh đệm (GLI) 850 s, u ngấm thuốc 24,79 ml, hoại tử 21,61 ml, phù 139,22 ml, vị trí đúng trên ảnh; ca 38 u màng não (MEN) 553 s, u ngấm thuốc 111,98 ml, phù 77,53 ml. Không tách sọ thì ca 34 phù 348,52 ml, tô sai vào tiểu não và thùy thái dương bên kia: **luôn tách sọ với MRI lâm sàng**. Lần đầu dùng mỗi loại u phải tải mô hình (u màng não: 876 s trên mạng máy này).
12. **AI làm việc trên lưới 1 mm** (`work_grid`): ca BRAVO 0,49 mm (512×512×180) mất 2117 s trên lưới gốc (HD-BET riêng 1709 s), còn 850 s trên lưới 1 mm; Dice giữa hai cách 0,936 (u ngấm thuốc) / 0,927 (hoại tử) / 0,973 (phù). Kết quả được đưa về lưới T1C gốc để đo.

---

## 5. Biến môi trường điều khiển

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `SLICER_TRACTO_DIR` | Thư mục chứa 4 file `00_`..`03_` và `TramUNao` | Đọc từ `~/.slicer_tram3d_dir` |
| `TRAM3D_LANG` | Ép ngôn ngữ giao diện bảng (`vi` hoặc `en`) | Theo ngôn ngữ Slicer (`vi_VN` → `vi`, khác → `en`) |
| `SLICER_AUTO_OPEN_TRAM_U_NAO` | Đặt `0` để chỉ gắn thanh công cụ, không tự mở Trạm U Não lúc khởi động | `1` |
| `SLICER_OUTPUT_DIR` | Thư mục xuất kết quả `.vtp`, `.seg.nrrd`, `.json`, `.mrb` | `~/SlicerBrainTumor3D_out` |
| `SLICER_MEDIA_DIR` | Thư mục lưu ảnh PNG và video xoay MP4 | `<SLICER_OUTPUT_DIR>/3D_media` |
| `SLICER_TRACT_CACHE` | Thư mục chứa cache `study_<hash>/` | `<SLICER_OUTPUT_DIR>/tracto_cache` |
| `SLICER_MNI_DIR` | Thư mục chứa template MNI ICBM 2009a | `<SLICER_OUTPUT_DIR>/mni_icbm2009a` |
| `SLICER_HCP_DIR` | Thư mục chứa atlas 80 bó HCP842 (`.trk`) | `<SLICER_OUTPUT_DIR>/hcp842_atlas/Atlas_80_Bundles/bundles` |
| `SLICER_FFMPEG` | Đường dẫn tệp `ffmpeg` để xuất video MP4 | Screen Capture setting → `bin/` → `PATH` |
| `SLICER_REBUILD_SEG1` / `SEG2` / `PLAN` | Đặt `1` để buộc dựng lại phân đoạn 1 / 2 / kế hoạch mổ | `0` |
| `SLICER_VIEWER_AUTOBUILD` | Đặt `1` để tự dựng hết khi mở Viewer 3D | `0` |
| `SLICER_SAVE_MRB` | Đặt `1` để nén lưu lại tệp `.mrb` sau khi chạy `02_` | `0` |
| `SLICER_INSTALL_PROFILE` | Gói cài đặt extension (`core` hoặc `full`) | `core` |
| `SLICER_TORCH_BACKEND` | Ép backend PyTorch (vd `cpu`); bỏ trống = tự chọn CUDA/CPU | Tự chọn |
