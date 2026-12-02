from paddleocr import PaddleOCR
from paddlex.inference.pipelines.ocr.result import OCRResult
from typing import Union, Optional
from transformers.image_utils import SizeDict
import numpy as np
import inspect
import cv2
from PIL import Image
from functools import partial


ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv6_tiny_det",
    text_recognition_model_name="PP-OCRv6_small_rec",
    engine="transformers",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

def read(img):
  with open(img, "rb") as f:
    img_array = np.frombuffer(f.read(), np.uint8)
  return cv2.imdecode(img_array, flags=1)

def _prepare_image_like_inputs(self, images, *args, **kwargs,):
    images = self._prepare_images_structure(images, expected_ndims=3)
    process_image_partial = partial(self.process_image, *args, **kwargs)
    processed_images = [process_image_partial(img) for img in images]
    return processed_images

def preprocess(self, images, *args, **kwargs,):
    kwargs = {'limit_side_len': 64, 'limit_type': 'min', 'max_side_limit': 4000, 'return_tensors': 'pt', 'do_convert_rgb': True, 'do_resize': True, 'resample': 2, 'do_rescale': True, 'rescale_factor': 0.00392156862745098, 'do_normalize': True, 'do_pad': None, 'do_center_crop': None, 'data_format': None, 'input_data_format': None, 'device': None, 'disable_grouping': None, 'image_seq_length': None, 'size': SizeDict(height=960, width=960, longest_edge=None, shortest_edge=None, max_height=None, max_width=None, min_pixels=None, max_pixels=None), 'crop_size': None, 'pad_size': None, 'image_mean': (0.406, 0.456, 0.485), 'image_std': (0.225, 0.224, 0.229)}
    images = _prepare_image_like_inputs(self, images, **kwargs)
    return self._preprocess(images, *args, **kwargs)

def process(self, batch_data,):  
    raw_img = cv2.cvtColor(batch_data[0], cv2.COLOR_BGR2RGB)
    image = Image.fromarray(raw_img)
    model_inputs = preprocess(self.image_processor, images=[image], limit_side_len=64, limit_type="min", max_side_limit=4000, return_tensors="pt")
    outputs = self.forward(model_inputs)
    polys, _ = self.postprocess(outputs, threshold=0.3, target_sizes=model_inputs["target_sizes"], box_threshold=0.6, unclip_ratio=(1.5))

    return polys[0]

def predict(self, input):
    model_settings = {'use_doc_preprocessor': False, 'use_textline_orientation': False}
    text_det_params = {'limit_side_len': 64, 'limit_type': 'min', 'thresh': 0.3, 'max_side_limit': 4000, 'box_thresh': 0.6, 'unclip_ratio': 1.5}
    text_rec_score_thresh = 0
    image = read(input)

    det_results = process(self.text_det_model, [image])
    dt_polys_list = [self._sort_boxes(det_results)]

    results = [
        {
            "input_path": None,
            "page_index": 0,
            "doc_preprocessor_res": doc_preprocessor_res,
            "dt_polys": dt_polys,
            "model_settings": model_settings,
            "text_det_params": text_det_params,
            "text_type": self.text_type,
            "text_rec_score_thresh": text_rec_score_thresh,
            "return_word_box": False,
            "rec_texts": [],
            "rec_scores": [],
            "rec_polys": [],
            "vis_fonts": [],
        }
        for doc_preprocessor_res, dt_polys in zip(
            [image],
            dt_polys_list,
        )
    ]


    all_subs_of_imgs = []
    chunk_indices = [0]
    all_subs_of_img = list(
        self._crop_by_polys(
            image, dt_polys_list[0]
        )
    )
    filtered_subs = []
    filtered_polys = []
    for sub_img, poly in zip(all_subs_of_img, dt_polys_list[0]):
        filtered_subs.append(sub_img)
        filtered_polys.append(poly)
    dt_polys_list[0] = filtered_polys
    results[0]["dt_polys"] = filtered_polys
    all_subs_of_imgs.extend(filtered_subs)
    chunk_indices.append(chunk_indices[-1] + len(filtered_subs))
    angles = [-1] * len(all_subs_of_imgs)
    res = results[0]
    res["textline_orientation_angles"] = angles[chunk_indices[0] : chunk_indices[1]]

    # TODO: Process all sub-images in the batch together
    all_subs_of_img = all_subs_of_imgs[chunk_indices[0] : chunk_indices[1]]
    res = results[0]
    dt_polys = dt_polys_list[0]
    sub_img_info_list = [
        {
            "sub_img_id": img_id,
            "sub_img_ratio": sub_img.shape[1] / float(sub_img.shape[0]),
        }
        for img_id, sub_img in enumerate(all_subs_of_img)
    ]
    sorted_subs_info = sorted(
        sub_img_info_list, key=lambda x: x["sub_img_ratio"]
    )
    sorted_subs_of_img = [
        all_subs_of_img[x["sub_img_id"]] for x in sorted_subs_info
    ]
    for i, rec_res in enumerate(
        self.text_rec_model(
            sorted_subs_of_img, return_word_box=False
        )
    ):
        sub_img_id = sorted_subs_info[i]["sub_img_id"]
        sub_img_info_list[sub_img_id]["rec_res"] = rec_res
    for sno in range(len(sub_img_info_list)):
        rec_res = sub_img_info_list[sno]["rec_res"]
        res["rec_texts"].append(rec_res["rec_text"])
        res["rec_scores"].append(rec_res["rec_score"])
        res["vis_fonts"].append(rec_res["vis_font"])
        res["rec_polys"].append(dt_polys[sno])
    for res in results:
        if self.text_type == "general":
            rec_boxes = res["rec_polys"]
            res["rec_boxes"] = rec_boxes
        else:
            res["rec_boxes"] = np.array([])

        yield OCRResult(res)

def ocr_inf(img: Union[str, np.ndarray]):
  result = list(predict(ocr.paddlex_pipeline._pipeline, input=img))
  data = result[0].json
  if "res" in data: data = data["res"]
  return data["rec_texts"]


result = ocr_inf("zonda.jpg")
print(result)
assert result == ['沪A·911M5', '粤Z·82H8港', 'D', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf("f1.jpg")
assert result == ['BMWJapan', 'aSuum', 'KENVOOD', 'KENWOOD', 'FILRK']
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")