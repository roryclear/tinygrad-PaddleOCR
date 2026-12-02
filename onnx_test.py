
from paddleocr import PaddleOCR
from typing import Union
import numpy as np

ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv6_tiny_det",
    text_recognition_model_name="PP-OCRv6_small_rec",
    engine="onnxruntime",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

def ocr_inf(img: Union[str, np.ndarray]):
  result = ocr.predict(input=img)
  data = result[0].json
  if "res" in data: data = data["res"]
  return data["rec_texts"]


result = ocr_inf("zonda.jpg")
assert result == ["沪A·911M5", "粤Z·82H8港", "3", "AUTO", "AG", "GESPOT"]
result = ocr_inf("f1.jpg")
assert result == ["BMWJapan", "Sun", "KENWOOD", "KENWOOD", "FILRK"]
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")
