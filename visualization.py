import pydicom
import matplotlib.pyplot as plt
import numpy as np

# 替换成你自己的 DICOM 文件路径
dcm_path = "your/path/to/example.dcm"

# 应用窗位/窗宽
def apply_window(image, WL, WW):
    image = image.astype(np.float32)
    lower = WL - WW / 2
    upper = WL + WW / 2
    image = np.clip(image, lower, upper)
    image = (image - lower) / WW * 255.0
    return image.astype(np.uint8)

# 读取 DICOM 图像并转为 HU
ds = pydicom.dcmread(dcm_path)
hu_image = ds.pixel_array * ds.RescaleSlope + ds.RescaleIntercept

# 应用两个窗位：肺窗 & 纵隔窗
lung_window = apply_window(hu_image, WL=-600, WW=1500)
mediastinal_window = apply_window(hu_image, WL=40, WW=400)

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(lung_window, cmap="gray")
axes[0].set_title("Lung Window (WL=-600, WW=1500)")
axes[0].axis("off")

axes[1].imshow(mediastinal_window, cmap="gray")
axes[1].set_title("Mediastinal Window (WL=40, WW=400)")
axes[1].axis("off")

plt.tight_layout()
plt.show()
