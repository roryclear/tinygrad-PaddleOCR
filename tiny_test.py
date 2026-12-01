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

def norm(self, imgs):
    def _norm(img):
        # Check if the image is in 4-channel RGBA format. If so, convert it to RGB format.
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        if self.order == "chw":
            img = np.transpose(img, (2, 0, 1))

        split_im = list(cv2.split(img))
        for c in range(img.shape[2]):
            split_im[c] = split_im[c].astype(np.float32)
            split_im[c] *= self.alpha[c]
            split_im[c] += self.beta[c]

        res = cv2.merge(split_im)

        if self.order == "chw":
            res = np.transpose(res, (1, 2, 0))
        return res

    return [_norm(img) for img in imgs]

def process(self, data):
    batch_raw_imgs = [data]
    batch_imgs, batch_shapes = self.pre_tfs["Resize"](
        imgs=batch_raw_imgs,
        limit_side_len=self.limit_side_len,
        limit_type=self.limit_type,
        max_side_limit=self.max_side_limit,
    )
    batch_imgs = norm(self.pre_tfs["Normalize"], imgs=batch_imgs)
    batch_imgs = self.pre_tfs["ToCHW"](imgs=batch_imgs)
    x = self.pre_tfs["ToBatch"](imgs=batch_imgs)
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
