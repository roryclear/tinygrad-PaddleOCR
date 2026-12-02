from paddleocr import PaddleOCR
import inspect
import numpy as np
from typing import Union, List
import cv2
from paddlex.inference.common.batch_sampler.image_batch_sampler import ImgBatch

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

def norm(imgs): # todo
  def _norm(img):
      alpha = [0.017124753831663668, 0.01750700280112045, 0.017429193899782133]
      beta = [-2.1179039301310043, -2.0357142857142856, -1.8044444444444445]
      split_im = list(cv2.split(img))
      for c in range(img.shape[2]):
        split_im[c] = split_im[c].astype(np.float32)
        split_im[c] *= alpha[c]
        split_im[c] += beta[c]
      res = cv2.merge(split_im)
      return res

  return [_norm(img) for img in imgs]

def resize_img(
    self,
    img,
    limit_side_len: Union[int, None],
    limit_type: Union[str, None],
    max_side_limit: Union[int, None] = None,
):
    src_h, src_w, _ = img.shape
    img, [ratio_h, ratio_w] = self.resize_image_type0(img, limit_side_len, limit_type, max_side_limit)
    return img, np.array([src_h, src_w, ratio_h, ratio_w])



def resize(
    self,
    imgs,
    limit_side_len: Union[int, None] = None,
    limit_type: Union[str, None] = None,
    max_side_limit: Union[int, None] = None,
):
    max_side_limit = 4000
    resize_imgs, img_shapes = [], []
    for ori_img in imgs:
        img, shape = resize_img(self, ori_img, limit_side_len, limit_type, max_side_limit)
        resize_imgs.append(img)
        img_shapes.append(shape)
    return resize_imgs, img_shapes

def process(self, data):
    batch_raw_imgs = [data]
    batch_imgs, batch_shapes = resize(self.pre_tfs["Resize"],
        imgs=batch_raw_imgs,
        limit_side_len=self.limit_side_len,
        limit_type=self.limit_type,
        max_side_limit=self.max_side_limit,
    )
    batch_imgs = norm(imgs=batch_imgs)
    batch_imgs = [img.transpose((2, 0, 1)) for img in batch_imgs]
    x = [np.stack(batch_imgs, axis=0).astype(dtype=np.float32, copy=False)]
    batch_preds = self.runner(x=x)
    polys, _ = self.post_op(
        batch_preds,
        batch_shapes,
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
