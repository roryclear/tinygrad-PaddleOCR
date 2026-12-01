from paddleocr import PaddleOCR
import inspect
import numpy as np
from typing import Union, List
import cv2

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

def predict(self, input: Union[str, List[str], np.ndarray, List[np.ndarray]]):
  image = cv2.imread(input).astype(np.uint8)
  det_result = list(self.text_det_model.apply([image]))[0]
  #print(inspect.getsource(self.text_det_model.__call__))
  dt_polys = self._sort_boxes(det_result["dt_polys"])
  sub_images = list(self._crop_by_polys(image, dt_polys))
  rec_results = list(self.text_rec_model(sub_images))
  return [r["rec_text"] for r in rec_results]

def ocr_inf(img): return predict(ocr.paddlex_pipeline._pipeline, img)

result = ocr_inf('zonda.jpg')
assert result == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf('f1.jpg')
assert result == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = ocr_inf('tiguan.png')
assert result == ['AK64 DMV']

print("done")
