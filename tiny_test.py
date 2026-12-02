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

def norm(img):
    alpha = [0.017124753831663668, 0.01750700280112045, 0.017429193899782133]
    beta = [-2.1179039301310043, -2.0357142857142856, -1.8044444444444445]
    split_im = list(cv2.split(img))
    for c in range(img.shape[2]):
      split_im[c] = split_im[c].astype(np.float32)
      split_im[c] *= alpha[c]
      split_im[c] += beta[c]
    res = cv2.merge(split_im)
    return res

def resize_image(img): # just makes mul of 32?
    h, w, _ = img.shape
    resize_h = max(int(round(h / 32) * 32), 32)
    resize_w = max(int(round(w / 32) * 32), 32)

    if resize_h == h and resize_w == w: return img, [1.0, 1.0]

    img = cv2.resize(img, (int(resize_w), int(resize_h)))
    ratio_h = resize_h / float(h)
    ratio_w = resize_w / float(w)
    return img, [ratio_h, ratio_w]

def resize_img(img,):
  src_h, src_w, _ = img.shape
  img, [ratio_h, ratio_w] = resize_image(img)
  return img, np.array([src_h, src_w, ratio_h, ratio_w])

def infer(self, x):
    for input_, input_handle in zip(x, self.input_handles):
      input_handle.reshape(input_.shape)
      input_handle.copy_from_cpu(input_)
    self.predictor.run()
    outputs = [o.copy_to_cpu() for o in self.output_handles]
    return outputs

def process(self, data):
  img, shape = resize_img(data)
  img = norm(img=img)
  img = [img.transpose((2, 0, 1))]
  x = [np.stack(img, axis=0).astype(dtype=np.float32, copy=False)]
  x = list(map(np.ascontiguousarray, x))
  batch_preds = infer(self.runner.infer, x)

  polys, _ = self.post_op(
      batch_preds,
      [shape],
      thresh=self.thresh,
      box_thresh=self.box_thresh,
      unclip_ratio=self.unclip_ratio,
  )
  return polys

def apply(self, input):
  pred = process(self, input)
  return pred[0]

def predict(self, input: Union[str, List[str], np.ndarray, List[np.ndarray]]):
  image = cv2.imread(input).astype(np.uint8)
  dt_polys = self._sort_boxes(apply(self.text_det_model, image))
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
