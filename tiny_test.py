from paddleocr import PaddleOCR
from paddlex.inference.pipelines.ocr.result import OCRResult
from typing import Union, Optional
from transformers.image_utils import SizeDict, pil_torch_interpolation_mapping
from torchvision.transforms.v2 import functional as tvF
from collections import UserDict
from transformers.image_transforms import reorder_images
from transformers.utils import TensorType, is_torch_available, _is_tensor_or_array_like
import numpy as np
import inspect
import cv2
from PIL import Image
import torch
from transformers.modeling_outputs import BaseModelOutputWithNoAttention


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
        data: dict[str, Any] | None = None,
        tensor_type: None | str | TensorType = None,
        skip_tensor_conversion: list[str] | set[str] | None = None,
    ):
        super().__init__(data)
        self.skip_tensor_conversion = skip_tensor_conversion
        self.convert_to_tensors(tensor_type=tensor_type)

    def __setstate__(self, state):
        if "data" in state:
            self.data = state["data"]

    def _get_is_as_tensor_fns(self, tensor_type: str | TensorType | None = None):
        if tensor_type is None:
            return None, None

        # Convert to TensorType
        if not isinstance(tensor_type, TensorType):
            tensor_type = TensorType(tensor_type)

        if tensor_type == TensorType.PYTORCH:
            if not is_torch_available():
                raise ImportError("Unable to convert output to PyTorch tensors format, PyTorch is not installed.")
            import torch

            def as_tensor(value):
                if torch.is_tensor(value):
                    return value

                # stack list of tensors if tensor_type is PyTorch (# torch.tensor() does not support list of tensors)
                if isinstance(value, (list, tuple)) and len(value) > 0 and torch.is_tensor(value[0]):
                    return torch.stack(value)

                # convert list of numpy arrays to numpy array (stack) if tensor_type is Numpy
                if isinstance(value, (list, tuple)) and len(value) > 0:
                    if isinstance(value[0], np.ndarray):
                        value = np.array(value)
                    elif (
                        isinstance(value[0], (list, tuple))
                        and len(value[0]) > 0
                        and isinstance(value[0][0], np.ndarray)
                    ):
                        value = np.array(value)
                if isinstance(value, np.ndarray):
                    return torch.from_numpy(value)
                else:
                    return torch.tensor(value)

            is_tensor = torch.is_tensor
        else:

            def as_tensor(value, dtype=None):
                if isinstance(value, (list, tuple)) and isinstance(value[0], (list, tuple, np.ndarray)):
                    value_lens = [len(val) for val in value]
                    if len(set(value_lens)) > 1 and dtype is None:
                        # we have a ragged list so handle explicitly
                        value = as_tensor([np.asarray(val) for val in value], dtype=object)
                return np.asarray(value, dtype=dtype)

            is_tensor = is_numpy_array
        return is_tensor, as_tensor

    def convert_to_tensors(
        self,
        tensor_type: str | TensorType | None = None,
        skip_tensor_conversion: list[str] | set[str] | None = None,
    ):
        """
        Convert the inner content to tensors.

        Args:
            tensor_type (`str` or [`~utils.TensorType`], *optional*):
                The type of tensors to use. If `str`, should be one of the values of the enum [`~utils.TensorType`]. If
                `None`, no modification is done.
            skip_tensor_conversion (`list[str]` or `set[str]`, *optional*):
                List or set of keys that should NOT be converted to tensors, even when `tensor_type` is specified.

        Note:
            Values that don't have an array-like structure (e.g., strings, dicts, lists of strings) are
            automatically skipped and won't be converted to tensors. Ragged arrays (lists of arrays with
            different lengths) are still attempted, though they may raise errors during conversion.
        """
        if tensor_type is None:
            return self

        is_tensor, as_tensor = self._get_is_as_tensor_fns(tensor_type)
        skip_tensor_conversion = (
            skip_tensor_conversion if skip_tensor_conversion is not None else self.skip_tensor_conversion
        )

        # Do the tensor conversion in batch
        for key, value in self.items():
            # Skip keys explicitly marked for no conversion
            if skip_tensor_conversion and key in skip_tensor_conversion:
                continue

            # Skip values that are not array-like
            if not _is_tensor_or_array_like(value):
                continue

            try:
                if not is_tensor(value):
                    tensor = as_tensor(value)
                    self[key] = tensor
            except Exception as e:
                if key == "overflowing_values":
                    raise ValueError(
                        f"Unable to create tensor for '{key}' with overflowing values of different lengths. "
                        f"Original error: {str(e)}"
                    ) from e
                raise ValueError(
                    f"Unable to convert output '{key}' (type: {type(value).__name__}) to tensor: {str(e)}\n"
                    f"You can try:\n"
                    f"  1. Use padding=True to ensure all outputs have the same shape\n"
                    f"  2. Set return_tensors=None to return Python objects instead of tensors"
                ) from e

        return self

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

def rescale_and_normalize(
    self,
    images: "torch.Tensor",
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: float | list[float],
    image_std: float | list[float],
) -> "torch.Tensor":
    image_mean = torch.Tensor([103.5300, 116.2800, 123.6750])
    image_std = torch.Tensor([57.3750, 57.1200, 58.3950])
    images = self.normalize(images.to(torch.float32), image_mean, image_std, inplace=False)
    return images

def _preprocess( # todo next
    self,
    images: list["torch.Tensor"],
    resample,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: float | list[float] | None,
    image_std: float | list[float] | None,
    limit_side_len: int,
    return_tensors,
):
    target_sizes = []
    grouped_images = images[0].unsqueeze(0)
    resized_images_grouped = {}
    target_shape_per_shape = {}
    resize_size, target_shape = get_image_size(grouped_images[0], limit_side_len)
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

    return BatchFeature(
        data={"pixel_values": pixel_values, "target_sizes": target_sizes},
        tensor_type=return_tensors,
    )

def preprocess(self, image, *args, **kwargs,):
    kwargs = {'do_rescale':True, 'limit_side_len': 64, 'return_tensors': 'pt', 'resample': 2, 'rescale_factor': 0.00392156862745098, 'do_normalize': True, 'image_mean': (0.406, 0.456, 0.485), 'image_std': (0.225, 0.224, 0.229)}
    images = process_image(image)
    return _preprocess(self, [images], *args, **kwargs)

def process(self, batch_data,):  
    raw_img = cv2.cvtColor(batch_data[0], cv2.COLOR_BGR2RGB)
    image = Image.fromarray(raw_img)
    model_inputs = preprocess(self.image_processor, image=image, limit_side_len=64, limit_type="min", max_side_limit=4000, return_tensors="pt")
    outputs = self.infer.model.forward(model_inputs["pixel_values"])

    backbone_outputs = self.infer.model.backbone(model_inputs["pixel_values"])
    hidden_state = backbone_outputs.feature_maps
    hidden_state = self.infer.model.neck(hidden_state)

    outputs = BaseModelOutputWithNoAttention(last_hidden_state=hidden_state, hidden_states=backbone_outputs.hidden_states,)
    logits = self.infer.head(outputs.last_hidden_state)
    outputs = BaseModelOutputWithNoAttention(last_hidden_state=logits, hidden_states=outputs.hidden_states)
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