from paddleocr import PaddleOCR
from typing import Union, Optional
from torchvision.transforms.v2 import functional as tvF
from collections import UserDict
import numpy as np
import inspect
import cv2
from PIL import Image
import torch
from transformers.modeling_outputs import BaseModelOutputWithNoAttention
from functools import partial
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

    return resize_height, resize_width, torch.tensor(
        [height, width], dtype=torch.float32, device=image.device
    )

def _preprocess(images):
    target_sizes = []
    grouped_images = images[0].unsqueeze(0)
    resized_images_grouped = {}
    target_shape_per_shape = {}
    resize_height, resize_width, target_shape = get_image_size(grouped_images[0], None)
    target_shape_per_shape[0] = target_shape
    stacked_images = tvF.resize(grouped_images.float(), (resize_height, resize_width), interpolation=2, antialias=True)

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

def _get_mini_boxes(contour):
    bounding_box = cv2.minAreaRect(contour)
    points = sorted(cv2.boxPoints(bounding_box), key=lambda x: x[0])

    index_1, index_2, index_3, index_4 = 0, 1, 2, 3
    if points[1][1] > points[0][1]:
        index_1 = 0
        index_4 = 1
    else:
        index_1 = 1
        index_4 = 0
    if points[3][1] > points[2][1]:
        index_2 = 2
        index_3 = 3
    else:
        index_2 = 3
        index_3 = 2

    box = [points[index_1], points[index_2], points[index_3], points[index_4]]
    return box, min(bounding_box[1])

def _get_box_score(bitmap: np.ndarray, polygon_bounding_box: np.ndarray):
    height, width = bitmap.shape[:2]
    box = polygon_bounding_box.copy()
    xmin = max(0, min(math.floor(box[:, 0].min()), width - 1))
    xmax = max(0, min(math.ceil(box[:, 0].max()), width - 1))
    ymin = max(0, min(math.floor(box[:, 1].min()), height - 1))
    ymax = max(0, min(math.ceil(box[:, 1].max()), height - 1))

    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] = box[:, 0] - xmin
    box[:, 1] = box[:, 1] - ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

def _unclip(contour_box, unclip_ratio):
    polygon = contour_box.reshape(-1, 2).astype(np.float32)
    perimeter = cv2.arcLength(polygon, True)
    area = cv2.contourArea(polygon)
    offset_distance = area * unclip_ratio / perimeter

    edges = np.roll(polygon, -1, axis=0) - polygon
    edge_lengths = np.linalg.norm(edges, axis=1, keepdims=True)
    edge_directions = edges / np.maximum(edge_lengths, 1e-6)


    normals = np.stack([edge_directions[:, 1], -edge_directions[:, 0]], axis=1)
    shifted_points = polygon + offset_distance * normals

    prev_shifted_points = np.roll(shifted_points, 1, axis=0)
    prev_edge_directions = np.roll(edge_directions, 1, axis=0)

    cross_product = (prev_edge_directions[:, 0] * edge_directions[:, 1] - prev_edge_directions[:, 1] * edge_directions[:, 0])

    is_parallel_mask = np.abs(cross_product) < 1e-6
    cross_product_safe = np.where(is_parallel_mask, 1.0, cross_product)

    vec_to_current = shifted_points - prev_shifted_points
    intersection_param = (vec_to_current[:, 0] * edge_directions[:, 1] - vec_to_current[:, 1] * edge_directions[:, 0]) / cross_product_safe

    new_vertices = prev_shifted_points + prev_edge_directions * intersection_param[:, None]
    return np.array([new_vertices.astype(np.float32)])

def _boxes_from_bitmap(
    prediction: np.ndarray,
    bitmap: np.ndarray,
    dest_width: int,
    dest_height: int,
    box_threshold: float,
    unclip_ratio: float,
    min_size: int,
    max_candidates: int,
):
    height, width = bitmap.shape
    width_scale = dest_width / width
    height_scale = dest_height / height

    outs = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    contours = outs[1] if len(outs) == 3 else outs[0]

    num_contours = min(len(contours), max_candidates)

    boxes = []
    scores = []
    for index in range(num_contours):
        contour = contours[index]
        points, short_side_length = _get_mini_boxes(contour)
        if short_side_length < min_size: continue
        points = np.array(points)
        score = _get_box_score(prediction, points.reshape(-1, 2))
        if box_threshold > score: continue
        box = _unclip(points, unclip_ratio).reshape(-1, 1, 2)
        box, short_side_length = _get_mini_boxes(box)
        if short_side_length < min_size + 2: continue

        box = np.array(box)
        for i in range(box.shape[0]):
            box[i, 0] = max(0, min(round(box[i, 0] * width_scale), dest_width))
            box[i, 1] = max(0, min(round(box[i, 1] * height_scale), dest_height))

        boxes.append(box.astype(np.int16))
        scores.append(score)
    return np.array(boxes, dtype=np.int16), scores

def post_process_object_detection(
    predictions,
    threshold: float = 0.3,
    target_sizes: list[tuple[int, int]] | TensorType | None = None,
    box_threshold: float = 0.6,
    max_candidates: int = 1000,
    min_size: int = 3,
    unclip_ratio: float = 1.5,
):
    results = []
    prediction = predictions.last_hidden_state[0][0, :, :].cpu().detach().numpy()
    size = target_sizes[0].cpu().detach().numpy()
    src_height, src_width = size
    mask = prediction > threshold
    boxes, scores = _boxes_from_bitmap(prediction, mask, src_width, src_height, box_threshold, unclip_ratio, min_size, max_candidates)
    results.append({"boxes": torch.from_numpy(boxes), "scores": torch.tensor(scores, dtype=torch.float32),})
    return results

def _normalize_dt_polys(boxes) -> np.ndarray:
    polys = boxes.detach().cpu().numpy().astype(np.int16, copy=False)
    return polys

def _normalize_dt_scores(scores) -> np.ndarray:
    dt_scores = scores.detach().cpu().numpy().astype(np.float32, copy=False)
    return dt_scores

def postprocess(outputs, *, threshold, target_sizes, box_threshold, unclip_ratio):
    predictions = post_process_object_detection(
        outputs,
        threshold=threshold,
        target_sizes=target_sizes,
        box_threshold=box_threshold,
        unclip_ratio=unclip_ratio,
    )
    polys = [_normalize_dt_polys(pred["boxes"]) for pred in predictions]
    scores = [_normalize_dt_scores(pred["scores"]) for pred in predictions]
    return polys, scores

def process(self, batch_data,):  
    raw_img = cv2.cvtColor(batch_data[0], cv2.COLOR_BGR2RGB)
    image = Image.fromarray(raw_img)
    model_inputs = preprocess(image=image)
    outputs = self.infer.model.forward(model_inputs["pixel_values"])
    backbone_outputs = self.infer.model.backbone(model_inputs["pixel_values"])
    hidden_state = backbone_outputs.feature_maps
    hidden_state = self.infer.model.neck(hidden_state)
    logits = self.infer.head(hidden_state)
    outputs = BaseModelOutputWithNoAttention(last_hidden_state=logits, hidden_states=outputs.hidden_states)
    polys, _ = postprocess(outputs, threshold=0.3, target_sizes=model_inputs["target_sizes"], box_threshold=0.6, unclip_ratio=(1.5))
    return polys[0]

def get_target_size(shape_list: list[torch.Size]):
    max_width = -1
    max_height = -1
    for height, width in shape_list:
        if width > max_width:
            max_width = width
            max_height = height
    default_height, default_width = 48, 320
    ratio = max(max_width / max_height, default_width / default_height)

    target_width = int(default_height * ratio)
    target_height = default_height

    ratio = max_width / float(max_height)
    if target_width >= math.ceil(default_height * ratio):
        target_width = int(math.ceil(default_height * ratio))

    return target_height, target_width

def _iterate_items(items, is_nested: bool):
    if is_nested:
        for i, row in enumerate(items):
            for j, item in enumerate(row):
                yield (i, j), item
    else:
        for i, item in enumerate(items):
            yield i, item

def group_images_by_shape(
    images: Union[list["torch.Tensor"], "torch.Tensor"],
    *paired_inputs,
    disable_grouping: bool | None,
    is_nested: bool = False,
) -> tuple[dict, ...]:
    grouped_images_index = {key: (key, 0) for key, _ in _iterate_items(images, is_nested)}
    grouped_images = {key: img.unsqueeze(0) for key, img in _iterate_items(images, is_nested)}
    paired_grouped_values = [
        dict.fromkeys(grouped_images, None)
        if paired_list is None
        else {key: [item] for key, item in _iterate_items(paired_list, is_nested)}
        for paired_list in paired_inputs
    ]
    return grouped_images, *paired_grouped_values, grouped_images_index

def _preprocess2(
    images: list["torch.Tensor"],
    do_pad: bool | None,
    disable_grouping: bool | None,
    **kwargs,
) -> BatchFeature:
    grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
    resized_images_grouped = {}

    shape_list = [image.shape[-2:] for image in images]
    target_height, target_width = get_target_size(shape_list)

    for key, stacked_images in grouped_images.items():
        stacked_images = tvF.resize(stacked_images,  (target_height, target_width), interpolation=2, antialias=False)
        stacked_images = stacked_images[:, [2, 1, 0], :, :]
        resized_images_grouped[key] = stacked_images
    resized_images = reorder_images(resized_images_grouped, grouped_images_index)

    grouped_images, grouped_images_index = group_images_by_shape(resized_images, disable_grouping=disable_grouping)
    processed_images_grouped = {}
    for key, stacked_images in grouped_images.items():
        stacked_images = tvF.normalize(stacked_images.to(torch.float32), torch.tensor([127.5000, 127.5000, 127.5000]), torch.tensor([127.5000, 127.5000, 127.5000]), inplace=False)
        processed_images_grouped[key] = stacked_images
    processed_images = reorder_images(processed_images_grouped, grouped_images_index)
    if do_pad and target_width < 320: # todo no if
        processed_images = pad(processed_images, disable_grouping=disable_grouping)

    return BatchFeature(data={"pixel_values": processed_images})

def reorder_images(
    processed_images: dict[tuple[int, int], "torch.Tensor"],
    grouped_images_index: dict[int | tuple[int, int], tuple[tuple[int, int], int]],
) -> Union[list["torch.Tensor"], "torch.Tensor"]:

    return [
        processed_images[grouped_images_index[i][0]][grouped_images_index[i][1]]
        for i in range(len(grouped_images_index))
    ]

def pad(
    images: list["torch.Tensor"],
    fill_value: int | None = 0,
    padding_mode: str | None = "constant",
    return_mask: bool = False,
    disable_grouping: bool | None = False,
    is_nested: bool | None = False,
    **kwargs,
) -> Union[tuple["torch.Tensor", "torch.Tensor"], "torch.Tensor"]:

    pad_size = (48, 320)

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


    processed_images = reorder_images(processed_images_grouped, grouped_images_index)
    return processed_images

def image_processor_preprocess(images, *args, **kwargs):
    kwargs = {'return_tensors': 'pt', 'do_resize': True, 'resample': 2, 'do_rescale': True, 'rescale_factor': 0.00392156862745098, 'do_normalize': True, 'do_pad': True, 'do_center_crop': None, 'device': None, 'disable_grouping': None, 'crop_size': None, 'image_mean': (0.5, 0.5, 0.5), 'image_std': (0.5, 0.5, 0.5)}
    images = [process_image(img) for img in images]
    return _preprocess2(images, *args, **kwargs) # todo un-batch and just use a loop?

def post_process_text_recognition(self, predictions,) -> list[dict[str, str | float]]:
    logits = predictions.last_hidden_state
    batch_size = logits.shape[0]

    _, preds_idx = logits.max(dim=-1)
    results = []
    for idx in range(batch_size):
        selection = torch.ones(len(preds_idx[idx]), dtype=torch.bool, device=preds_idx.device)
        selection[1:] = preds_idx[idx][1:] != preds_idx[idx][:-1]
        selection &= preds_idx[idx] != 0

        character_list = []
        for text_id in preds_idx[idx][selection]: character_list.append(self.character_list[text_id])

        results.append("".join(character_list))

    return results

def rec_process(self, images):
    batch_raw_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images]
    images = [Image.fromarray(img) for img in batch_raw_imgs]
    model_inputs = image_processor_preprocess(images=images, return_tensors="pt",)
    outputs = self.forward(model_inputs)
    results = post_process_text_recognition(self.image_processor, outputs)
    return results

def rec_model_apply(self, inputs):
    pred = rec_process(self, inputs)
    return [{"rec_text": p} for p in pred]

def predict(self, input):
    model_settings = {
        'use_doc_preprocessor': False,
        'use_textline_orientation': False,
    }
    text_det_params = {
        'limit_side_len': 64,
        'limit_type': 'min',
        'thresh': 0.3,
        'max_side_limit': 4000,
        'box_thresh': 0.6,
        'unclip_ratio': 1.5,
    }

    image = read(input)

    det_results = process(self.text_det_model, [image])
    dt_polys = self._sort_boxes(det_results)

    all_subs = list(self._crop_by_polys(image, dt_polys))

    sub_img_info = [
        {
            "sub_img_id": i,
            "sub_img_ratio": img.shape[1] / float(img.shape[0]),
        }
        for i, img in enumerate(all_subs)
    ]

    sorted_subs_info = sorted(
        sub_img_info,
        key=lambda x: x["sub_img_ratio"],
    )

    sorted_subs = [
        all_subs[x["sub_img_id"]]
        for x in sorted_subs_info
    ]

    rec_results = rec_model_apply(self.text_rec_model, sorted_subs)

    rec_texts = [None] * len(all_subs)

    for info, result in zip(sorted_subs_info, rec_results):
        rec_texts[info["sub_img_id"]] = result["rec_text"]

    return {
        "input_path": None,
        "page_index": 0,
        "doc_preprocessor_res": image,
        "dt_polys": dt_polys,
        "model_settings": model_settings,
        "text_det_params": text_det_params,
        "text_type": self.text_type,
        "text_rec_score_thresh": 0,
        "return_word_box": False,
        "rec_texts": rec_texts,
        "rec_scores": [],
        "rec_polys": dt_polys,
        "rec_boxes": dt_polys if self.text_type == "general" else np.array([]),
        "textline_orientation_angles": [-1] * len(all_subs),
    }

def ocr_inf(img: Union[str, np.ndarray]): return predict(ocr.paddlex_pipeline._pipeline, input=img)["rec_texts"]

result = ocr_inf("zonda.jpg")
print(result)
assert result == ['沪A·911M5', '粤Z·82H8港', 'D', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf("f1.jpg")
assert result == ['BMWJapan', 'aSuum', 'KENVOOD', 'KENWOOD', 'FILRK']
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")