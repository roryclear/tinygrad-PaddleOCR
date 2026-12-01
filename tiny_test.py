from paddleocr import PaddleOCR
import inspect
import numpy as np
from typing import Union, List, Optional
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
    det_result = next(iter(self.text_det_model([image])))
    dt_polys = self._sort_boxes(det_result["dt_polys"])
    sub_images = list(self._crop_by_polys(image, dt_polys))
    sorted_indices = sorted(range(len(sub_images)), key=lambda i: sub_images[i].shape[1] / float(sub_images[i].shape[0]))

    sorted_sub_images = [sub_images[i] for i in sorted_indices]
    sorted_rec_results = list(self.text_rec_model(sorted_sub_images))
    rec_results = [None] * len(sub_images)
    for idx, rec_result in zip(sorted_indices, sorted_rec_results): rec_results[idx] = rec_result
    return [{
        "rec_texts": [r["rec_text"] for r in rec_results],
        "rec_scores": [r["rec_score"] for r in rec_results]
    }]

def ocr_inf(img): return list(predict(ocr.paddlex_pipeline._pipeline, img))[0]

result = ocr_inf('zonda.jpg')
assert result["rec_texts"] == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf('f1.jpg')
assert result["rec_texts"] == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = ocr_inf('tiguan.png')
assert result["rec_texts"] == ['AK64 DMV']

print("done")
