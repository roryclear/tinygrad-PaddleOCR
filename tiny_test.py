from paddleocr import PaddleOCR
import inspect
import numpy as np
from typing import Union, List, Optional
from paddleocr._api_client.results import OCRResult

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

def convert_points_to_boxes(dt_polys: list) -> np.ndarray:
    """
    Converts a list of polygons to a numpy array of bounding boxes.

    Args:
        dt_polys (list): A list of polygons, where each polygon is represented
                        as a list of (x, y) points.

    Returns:
        np.ndarray: A numpy array of bounding boxes, where each box is represented
                    as [left, top, right, bottom].
                    If the input list is empty, returns an empty numpy array.
    """

    if len(dt_polys) > 0:
        dt_polys_tmp = dt_polys.copy()
        dt_polys_tmp = np.array(dt_polys_tmp)
        boxes_left = np.min(dt_polys_tmp[:, :, 0], axis=1)
        boxes_right = np.max(dt_polys_tmp[:, :, 0], axis=1)
        boxes_top = np.min(dt_polys_tmp[:, :, 1], axis=1)
        boxes_bottom = np.max(dt_polys_tmp[:, :, 1], axis=1)
        dt_boxes = np.array([boxes_left, boxes_top, boxes_right, boxes_bottom])
        dt_boxes = dt_boxes.T
    else:
        dt_boxes = np.array([])
    return dt_boxes

def predict(
    self,
    input: Union[str, List[str], np.ndarray, List[np.ndarray]],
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
) -> OCRResult:
    """
    Predict OCR results based on input images or arrays with optional preprocessing steps.

    Args:
        input (Union[str, list[str], np.ndarray, list[np.ndarray]]): Input image of pdf path(s) or numpy array(s).
        use_doc_orientation_classify (Optional[bool]): Whether to use document orientation classification.
        use_doc_unwarping (Optional[bool]): Whether to use document unwarping.
        use_textline_orientation (Optional[bool]): Whether to use textline orientation prediction.
        text_det_limit_side_len (Optional[int]): Maximum side length for text detection.
        text_det_limit_type (Optional[str]): Type of limit to apply for text detection.
        text_det_max_side_limit (Optional[int]): Maximum side length for text detection.
        text_det_thresh (Optional[float]): Threshold for text detection.
        text_det_box_thresh (Optional[float]): Threshold for text detection boxes.
        text_det_unclip_ratio (Optional[float]): Ratio for unclipping text detection boxes.
        text_rec_score_thresh (Optional[float]): Score threshold for text recognition.
        return_word_box (Optional[bool]): Whether to return word boxes along with recognized texts.
    Returns:
        OCRResult: Generator yielding OCR results for each input image.
    """

    model_settings = self.get_model_settings(
        use_doc_orientation_classify, use_doc_unwarping, use_textline_orientation
    )

    if not self.check_model_settings_valid(model_settings):
        yield {"error": "the input params for model settings are invalid!"}

    text_det_params = self.get_text_det_params(
        text_det_limit_side_len,
        text_det_limit_type,
        text_det_max_side_limit,
        text_det_thresh,
        text_det_box_thresh,
        text_det_unclip_ratio,
    )

    if text_rec_score_thresh is None:
        text_rec_score_thresh = self.text_rec_score_thresh
    if return_word_box is None:
        return_word_box = self.return_word_box

    for _, batch_data in enumerate(self.batch_sampler(input)):
        image_arrays = self.img_reader(batch_data.instances)

        if model_settings["use_doc_preprocessor"]:
            doc_preprocessor_results = list(
                self.doc_preprocessor_pipeline(
                    image_arrays,
                    use_doc_orientation_classify=use_doc_orientation_classify,
                    use_doc_unwarping=use_doc_unwarping,
                )
            )
        else:
            doc_preprocessor_results = [{"output_img": arr} for arr in image_arrays]

        doc_preprocessor_images = [
            item["output_img"] for item in doc_preprocessor_results
        ]

        det_results = list(
            self.text_det_model(doc_preprocessor_images, **text_det_params)
        )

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

        if return_word_box:
            for res in results:
                res["text_word"] = []
                res["text_word_region"] = []

        indices = list(range(len(doc_preprocessor_images)))
        indices = [idx for idx in indices if len(dt_polys_list[idx]) > 0]

        if indices:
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

            # use textline orientation model
            if model_settings["use_textline_orientation"]:
                angles = [
                    int(
                        np.asarray(
                            textline_angle_info["class_ids"], dtype=np.int64
                        ).ravel()[0]
                    )
                    for textline_angle_info in self.textline_orientation_model(
                        all_subs_of_imgs
                    )
                ]
                all_subs_of_imgs = self.rotate_image(all_subs_of_imgs, angles)
            else:
                angles = [-1] * len(all_subs_of_imgs)
            for i, idx in enumerate(indices):
                res = results[idx]
                res["textline_orientation_angles"] = angles[
                    chunk_indices[i] : chunk_indices[i + 1]
                ]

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
                        sorted_subs_of_img, return_word_box=return_word_box
                    )
                ):
                    sub_img_id = sorted_subs_info[i]["sub_img_id"]
                    sub_img_info_list[sub_img_id]["rec_res"] = rec_res
                for sno in range(len(sub_img_info_list)):
                    rec_res = sub_img_info_list[sno]["rec_res"]
                    if rec_res["rec_score"] >= text_rec_score_thresh:
                        if return_word_box:
                            word_box_content_list, word_box_list = cal_ocr_word_box(
                                rec_res["rec_text"][0],
                                dt_polys[sno],
                                rec_res["rec_text"][1],
                            )
                            res["text_word"].append(word_box_content_list)
                            res["text_word_region"].append(word_box_list)
                            res["rec_texts"].append(rec_res["rec_text"][0])
                        else:
                            res["rec_texts"].append(rec_res["rec_text"])
                        res["rec_scores"].append(rec_res["rec_score"])
                        res["vis_fonts"].append(rec_res["vis_font"])
                        res["rec_polys"].append(dt_polys[sno])
        for res in results:
            if self.text_type == "general":
                rec_boxes = convert_points_to_boxes(res["rec_polys"])
                res["rec_boxes"] = rec_boxes
                if return_word_box:
                    res["text_word_boxes"] = [
                        convert_points_to_boxes(line)
                        for line in res["text_word_region"]
                    ]
            else:
                res["rec_boxes"] = np.array([])

            yield res

def ocr_inf(img): return list(predict(ocr.paddlex_pipeline._pipeline, img))[0]

result = ocr_inf('zonda.jpg')
assert result["rec_texts"] == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf('f1.jpg')
assert result["rec_texts"] == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = ocr_inf('tiguan.png')
assert result["rec_texts"] == ['AK64 DMV']

print("done")
