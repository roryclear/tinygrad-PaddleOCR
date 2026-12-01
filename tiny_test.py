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

def apply(self, input):    
    batches = self.batch_sampler(input)

    for batch_data in batches:
        if hasattr(batch_data, "instances"):
            input_paths = getattr(batch_data, "input_paths", None)
        else:
            input_paths = None
        pred = self.process(batch_data)
        results = pred.get("result", pred)
        if isinstance(results, list):
            for idx, single in enumerate(results):
                item = {"result": single}
                for k, v in pred.items():
                    if k == "result":
                        continue
                    if isinstance(v, list) and idx < len(v):
                        item[k] = v[idx]
                    else:
                        item[k] = v
                if input_paths and idx < len(input_paths):
                    item["input_path"] = input_paths[idx]
                yield self.result_class(item)
        else:
            first_val = next(iter(pred.values()), None)
            n = len(first_val) if isinstance(first_val, list) else 1
            for idx in range(n):
                item = {}
                for k, v in pred.items():
                    if isinstance(v, list) and idx < len(v):
                        item[k] = v[idx]
                    else:
                        item[k] = v
                if input_paths and idx < len(input_paths):
                    item["input_path"] = input_paths[idx]
                yield self.result_class(item)

def predict(self, input: Union[str, List[str], np.ndarray, List[np.ndarray]]):
  image = cv2.imread(input).astype(np.uint8)
  det_result = list(apply(self.text_det_model, [image]))[0]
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
