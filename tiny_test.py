from paddleocr import PaddleOCR
from paddlex.inference.pipelines.ocr.result import OCRResult
from paddlex.inference.common.batch_sampler.image_batch_sampler import ImgBatch
from typing import Union, Optional
from transformers.image_utils import SizeDict, pil_torch_interpolation_mapping
from torchvision.transforms.v2 import functional as tvF
from collections import UserDict
from transformers.image_transforms import reorder_images
import numpy as np
import inspect
import cv2
from PIL import Image
import torch
from transformers.modeling_outputs import BaseModelOutputWithNoAttention
from functools import partial
from transformers.image_utils import make_flat_list_of_images
from transformers.image_transforms import group_images_by_shape
import math

ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv6_tiny_det",
    text_recognition_model_name="PP-OCRv6_small_rec",
    engine="transformers",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

class BatchFeature(UserDict):
    def __init__(
        self,
        data=None
    ):
        super().__init__(data)
        for key, value in self.items():
            tensor = torch.stack(value)
            self[key] = tensor

def read(img):
  with open(img, "rb") as f:
    img_array = np.frombuffer(f.read(), np.uint8)
  return cv2.imdecode(img_array, flags=1)

def process_image(image):
    image = np.array(image)
    image = torch.from_numpy(image)
    image = image.permute(2, 0, 1)
    return image

def get_image_size(image: "torch.Tensor", limit_side_len: int,):
    _, height, width = image.shape
    height, width = int(height), int(width)
    ratio = 1.0
    resize_height = int(height * ratio)
    resize_width = int(width * ratio)
    resize_height = max(int(round(resize_height / 32) * 32), 32)
    resize_width = max(int(round(resize_width / 32) * 32), 32)

    return SizeDict(height=resize_height, width=resize_width), torch.tensor(
        [height, width], dtype=torch.float32, device=image.device
    )

def _preprocess(images):
    target_sizes = []
    grouped_images = images[0].unsqueeze(0)
    resized_images_grouped = {}
    target_shape_per_shape = {}
    resize_size, target_shape = get_image_size(grouped_images[0], None)
    target_shape_per_shape[0] = target_shape

    interpolation = pil_torch_interpolation_mapping[2]
    new_size = (resize_size.height, resize_size.width) # todo remove sizedict
    stacked_images = tvF.resize(grouped_images.float(), new_size, interpolation=interpolation, antialias=True)

    resized_images_grouped[0] = stacked_images

    resized_images = reorder_images(resized_images_grouped, {0: (0, 0)})
    target_sizes = [target_shape_per_shape[0]]
    grouped_images = resized_images[0].unsqueeze(0)
    processed_images_grouped = {}
    image_mean = torch.Tensor([103.5300, 116.2800, 123.6750])
    image_std = torch.Tensor([57.3750, 57.1200, 58.3950])
    stacked_images = tvF.normalize(grouped_images.to(torch.float32), image_mean, image_std, inplace=False)
    stacked_images = stacked_images[:, [2, 1, 0], :, :]
    processed_images_grouped[0] = stacked_images

    pixel_values = reorder_images(processed_images_grouped, {0: (0, 0)})

    return BatchFeature(data={"pixel_values": pixel_values, "target_sizes": target_sizes})

def preprocess(image):
    images = process_image(image)
    return _preprocess([images])

def process(self, batch_data,):  
    raw_img = cv2.cvtColor(batch_data[0], cv2.COLOR_BGR2RGB)
    image = Image.fromarray(raw_img)
    model_inputs = preprocess(image=image)
    outputs = self.infer.model.forward(model_inputs["pixel_values"])
    backbone_outputs = self.infer.model.backbone(model_inputs["pixel_values"])
    hidden_state = backbone_outputs.feature_maps
    hidden_state = self.infer.model.neck(hidden_state)

    outputs = BaseModelOutputWithNoAttention(last_hidden_state=hidden_state, hidden_states=backbone_outputs.hidden_states,)
    logits = self.infer.head(outputs.last_hidden_state)
    outputs = BaseModelOutputWithNoAttention(last_hidden_state=logits, hidden_states=outputs.hidden_states)
    polys, _ = self.postprocess(outputs, threshold=0.3, target_sizes=model_inputs["target_sizes"], box_threshold=0.6, unclip_ratio=(1.5))

    return polys[0]

def sample(inputs):
    batch = ImgBatch()
    for input in inputs: batch.append(input, None, None, None)
    return batch

def get_target_size(self, shape_list: list[torch.Size]):
    max_width = -1
    max_height = -1
    for height, width in shape_list:
        if width > max_width:
            max_width = width
            max_height = height

    default_height, default_width = self.size["height"], self.size["width"]
    ratio = max(max_width / max_height, default_width / default_height)

    target_width = int(default_height * ratio)
    target_height = default_height

    ratio = max_width / float(max_height)
    if target_width >= math.ceil(default_height * ratio):
        target_width = int(math.ceil(default_height * ratio))

    return SizeDict(height=target_height, width=target_width)


def _preprocess2(
    self,
    images: list["torch.Tensor"],
    resample: "PILImageResampling | tvF.InterpolationMode | int | None",
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: float | list[float] | None,
    image_std: float | list[float] | None,
    do_pad: bool | None,
    pad_size: SizeDict | None,
    disable_grouping: bool | None,
    **kwargs,
) -> BatchFeature:
    grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
    resized_images_grouped = {}

    shape_list = [image.shape[-2:] for image in images]
    target_size = get_target_size(self, shape_list)

    for key, stacked_images in grouped_images.items():
        stacked_images = tvF.resize(stacked_images,  (target_size.height, target_size.width), interpolation=2, antialias=False)
        stacked_images = stacked_images[:, [2, 1, 0], :, :]
        resized_images_grouped[key] = stacked_images
    resized_images = reorder_images(resized_images_grouped, grouped_images_index)

    grouped_images, grouped_images_index = group_images_by_shape(resized_images, disable_grouping=disable_grouping)
    processed_images_grouped = {}
    for key, stacked_images in grouped_images.items():
        stacked_images = tvF.normalize(stacked_images.to(torch.float32), torch.tensor([127.5000, 127.5000, 127.5000]), torch.tensor([127.5000, 127.5000, 127.5000]), inplace=False)
        processed_images_grouped[key] = stacked_images
    processed_images = reorder_images(processed_images_grouped, grouped_images_index)

    if do_pad and target_size.width < pad_size.width: # todo no if
        processed_images = pad(processed_images, pad_size=pad_size, disable_grouping=disable_grouping)

    return BatchFeature(data={"pixel_values": processed_images})

def pad(
    images: list["torch.Tensor"],
    pad_size: SizeDict = None,
    fill_value: int | None = 0,
    padding_mode: str | None = "constant",
    return_mask: bool = False,
    disable_grouping: bool | None = False,
    is_nested: bool | None = False,
    **kwargs,
) -> Union[tuple["torch.Tensor", "torch.Tensor"], "torch.Tensor"]:

    pad_size = (pad_size.height, pad_size.width)

    grouped_images, grouped_images_index = group_images_by_shape(
        images, disable_grouping=disable_grouping, is_nested=is_nested
    )
    processed_images_grouped = {}
    for shape, stacked_images in grouped_images.items():
        image_size = stacked_images.shape[-2:]
        padding_height = pad_size[0] - image_size[0]
        padding_width = pad_size[1] - image_size[1]
        padding = (0, 0, padding_width, padding_height)
        stacked_images = tvF.pad(stacked_images, padding, fill=fill_value, padding_mode=padding_mode)
        processed_images_grouped[shape] = stacked_images


    processed_images = reorder_images(processed_images_grouped, grouped_images_index, is_nested=is_nested)
    return processed_images

def image_processor_preprocess(self, images, *args, **kwargs):
    kwargs = {'return_tensors': 'pt', 'do_resize': True, 'resample': 2, 'do_rescale': True, 'rescale_factor': 0.00392156862745098, 'do_normalize': True, 'do_pad': True, 'do_center_crop': None, 'device': None, 'disable_grouping': None, 'size': SizeDict(height=48, width=320, longest_edge=None, shortest_edge=None, max_height=None, max_width=None, min_pixels=None, max_pixels=None), 'crop_size': None, 'pad_size': SizeDict(height=48, width=320, longest_edge=None, shortest_edge=None, max_height=None, max_width=None, min_pixels=None, max_pixels=None), 'image_mean': (0.5, 0.5, 0.5), 'image_std': (0.5, 0.5, 0.5)}
    images = [process_image(img) for img in images]
    return _preprocess2(self, images, *args, **kwargs) # todo un-batch and just use a loop?

def rec_process(self, batch_data):
    batch_raw_imgs = self.read_op(imgs=batch_data.instances)
    images = [Image.fromarray(img) for img in batch_raw_imgs]
    model_inputs = image_processor_preprocess(self.image_processor, images=images, return_tensors="pt")
    outputs = self.forward(model_inputs)
    texts, _ = self.postprocess(outputs)
    return texts

def rec_model_apply(self, input):
    batches = sample(input)
    results = []
    pred = rec_process(self, batches)
    for p in pred: results.append({"rec_text": p})
    return results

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
    rec_results = rec_model_apply(self.text_rec_model, sorted_subs_of_img)
    for i, rec_res in enumerate(rec_results):
        sub_img_id = sorted_subs_info[i]["sub_img_id"]
        sub_img_info_list[sub_img_id]["rec_res"] = rec_res
    for sno in range(len(sub_img_info_list)):
        rec_res = sub_img_info_list[sno]["rec_res"]
        res["rec_texts"].append(rec_res["rec_text"])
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