from paddleocr import PaddleOCR
from paddlex.inference.pipelines.ocr.result import OCRResult
from typing import Union, Optional
import numpy as np
import inspect
import cv2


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

def predict(
    self,
    input,
    use_doc_orientation_classify: Optional[bool] = None,
    use_doc_unwarping: Optional[bool] = None,
    use_textline_orientation: Optional[bool] = None,
    text_det_limit_side_len: Optional[int] = None,
    text_det_limit_type: Optional[str] = None,
    text_det_max_side_limit: Optional[int] = None,
    text_det_thresh: Optional[float] = None,
    text_det_box_thresh: Optional[float] = None,
    text_det_unclip_ratio: Optional[float] = None,
    text_rec_score_thresh: Optional[float] = None,
    return_word_box: Optional[bool] = None,
):

    model_settings = self.get_model_settings(
        use_doc_orientation_classify, use_doc_unwarping, use_textline_orientation
    )

    text_det_params = self.get_text_det_params(
        text_det_limit_side_len,
        text_det_limit_type,
        text_det_max_side_limit,
        text_det_thresh,
        text_det_box_thresh,
        text_det_unclip_ratio,
    )

    text_rec_score_thresh = 0
    for _, batch_data in enumerate(self.batch_sampler(input)):
        image_arrays = [read(img) for img in batch_data.instances]
        doc_preprocessor_results = [{"output_img": arr} for arr in image_arrays]
        doc_preprocessor_images = [item["output_img"] for item in doc_preprocessor_results]

        det_results = list(self.text_det_model(doc_preprocessor_images))

        dt_polys_list = [item["dt_polys"] for item in det_results]

        dt_polys_list = [self._sort_boxes(item) for item in dt_polys_list]

        results = [
            {
                "input_path": input_path,
                "page_index": page_index,
                "doc_preprocessor_res": doc_preprocessor_res,
                "dt_polys": dt_polys,
                "model_settings": model_settings,
                "text_det_params": text_det_params,
                "text_type": self.text_type,
                "text_rec_score_thresh": text_rec_score_thresh,
                "return_word_box": return_word_box,
                "rec_texts": [],
                "rec_scores": [],
                "rec_polys": [],
                "vis_fonts": [],
            }
            for input_path, page_index, doc_preprocessor_res, dt_polys in zip(
                batch_data.input_paths,
                batch_data.page_indexes,
                doc_preprocessor_results,
                dt_polys_list,
            )
        ]


        indices = list(range(len(doc_preprocessor_images)))
        indices = [idx for idx in indices if len(dt_polys_list[idx]) > 0]

        all_subs_of_imgs = []
        chunk_indices = [0]
        for idx in indices:
            all_subs_of_img = list(
                self._crop_by_polys(
                    doc_preprocessor_images[idx], dt_polys_list[idx]
                )
            )
            filtered_subs = []
            filtered_polys = []
            for sub_img, poly in zip(all_subs_of_img, dt_polys_list[idx]):
                if (
                    sub_img.size > 0
                    and sub_img.shape[0] > 0
                    and sub_img.shape[1] > 0
                ):
                    filtered_subs.append(sub_img)
                    filtered_polys.append(poly)
            dt_polys_list[idx] = filtered_polys
            results[idx]["dt_polys"] = filtered_polys
            all_subs_of_imgs.extend(filtered_subs)
            chunk_indices.append(chunk_indices[-1] + len(filtered_subs))
        angles = [-1] * len(all_subs_of_imgs)
        for i, idx in enumerate(indices):
            res = results[idx]
            res["textline_orientation_angles"] = angles[chunk_indices[i] : chunk_indices[i + 1]]

        # TODO: Process all sub-images in the batch together
        for i, idx in enumerate(indices):
            all_subs_of_img = all_subs_of_imgs[
                chunk_indices[i] : chunk_indices[i + 1]
            ]
            res = results[idx]
            dt_polys = dt_polys_list[idx]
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
assert result == ['沪A·911M5', '粤Z·82H8港', 'D', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf("f1.jpg")
assert result == ['BMWJapan', 'aSuum', 'KENVOOD', 'KENWOOD', 'FILRK']
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")