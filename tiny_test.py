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

def sample(self, inputs):
    if not isinstance(inputs, list):
        inputs = [inputs]

    batch = ImgBatch()
    for input in inputs:
        if isinstance(input, np.ndarray):
            batch.append(input, None, None, None)
            if len(batch) == self.batch_size:
                yield batch
                batch = ImgBatch()
        elif isinstance(input, str):
            suffix = input.split(".")[-1].lower()
            if suffix in self.PDF_SUFFIX:
                file_path = (
                    self._download_from_url(input)
                    if input.startswith("http")
                    else input
                )
                doc = self.pdf_reader.load(file_path)
                page_count = len(doc)
                for page_idx, page_img in enumerate(self.pdf_reader.read(doc)):
                    batch.append(page_img, file_path, page_idx, page_count)
                    if len(batch) == self.batch_size:
                        yield batch
                        batch = ImgBatch()
            elif suffix in self.IMG_SUFFIX:
                file_path = (
                    self._download_from_url(input)
                    if input.startswith("http")
                    else input
                )
                if suffix in self.TIFF_SUFFIX:
                    img = self.tiff_reader.load(file_path)
                    page_count = getattr(img, "n_frames", 1)
                    for page_idx, page_img in enumerate(self.tiff_reader.read(img)):
                        batch.append(page_img, file_path, page_idx, page_count)
                        if len(batch) == self.batch_size:
                            yield batch
                            batch = ImgBatch()
                else:
                    batch.append(file_path, file_path, None, None)
                    if len(batch) == self.batch_size:
                        yield batch
                        batch = ImgBatch()
    if len(batch) > 0:
        yield batch

def process(self, batch_data: List[Union[str, np.ndarray]],):
  batch_raw_imgs = [self.pre_tfs["Read"].read(img) for img in batch_data.instances]
  batch_imgs, batch_shapes = self.pre_tfs["Resize"](
      imgs=batch_raw_imgs,
      limit_side_len=self.limit_side_len,
      limit_type=self.limit_type,
      max_side_limit=(self.max_side_limit),
  )
  batch_imgs = self.pre_tfs["Normalize"](imgs=batch_imgs)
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
  batches = sample(self.batch_sampler, input)
  for batch_data in batches:
    pred = process(self, batch_data)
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
