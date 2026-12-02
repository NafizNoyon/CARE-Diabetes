# CARE-Diabetes | helper (notebook cell 38)

from PIL import Image
src = "/kaggle/working/CARE_Diabetes_v2/figures/fig30_extended_external_validation.png"
dst = "/kaggle/working/Fig_Extended_external.png"
im = Image.open(src).convert("RGB")
im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
im.save(dst, optimize=True, dpi=(300, 300))
print(im.size)
