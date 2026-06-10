from PIL import Image
from pathlib import Path
import zipfile
import io

input_zip = Path("outputs/final_1000/images/submission.zip")
output_zip = Path("output_224.zip")

target_size = (224, 224)
image_exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

with zipfile.ZipFile(input_zip, "r") as zin, zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        suffix = Path(item.filename).suffix.lower()

        # 이미지 파일만 변환
        if suffix in image_exts:
            data = zin.read(item.filename)

            with Image.open(io.BytesIO(data)) as img:
                img = img.convert("RGB")
                img = img.resize(target_size, Image.Resampling.LANCZOS)

                buffer = io.BytesIO()

                # 원래 확장자 유지
                if suffix in {".jpg", ".jpeg"}:
                    img.save(buffer, format="JPEG", quality=95, optimize=True)
                elif suffix == ".webp":
                    img.save(buffer, format="WEBP", quality=90, method=6)
                else:
                    img.save(buffer, format="PNG", optimize=True)

                zout.writestr(item.filename, buffer.getvalue())

            print(f"converted: {item.filename}")

        else:
            # 이미지 아닌 파일은 그대로 복사
            zout.writestr(item, zin.read(item.filename))

print(f"done: {output_zip}")
