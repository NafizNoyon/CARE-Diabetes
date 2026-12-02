# CARE-Diabetes | helper (notebook cell 36)

from PIL import Image
src = "/kaggle/working/CARE_Diabetes_v2/figures/fig29_two_stage_screening.png"
dst = "/kaggle/working/Fig_TwoStage_screening.png"
im = Image.open(src).convert("RGB")
im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
im.save(dst, optimize=True, dpi=(300, 300))
print("Saved:", dst, im.size)
