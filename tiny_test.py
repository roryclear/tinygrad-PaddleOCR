from paddleocr import PaddleOCR
import inspect
import numpy as np
from typing import Union, List, Optional

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

def predict(self, input: Union[str, List[str], np.ndarray, List[np.ndarray]]):
    text_rec_score_thresh = 0

    for _, batch_data in enumerate(self.batch_sampler(input)):
        image_arrays = self.img_reader(batch_data.instances)


        doc_preprocessor_results = [{"output_img": arr} for arr in image_arrays]

        doc_preprocessor_images = [item["output_img"] for item in doc_preprocessor_results]

        det_results = list(self.text_det_model(doc_preprocessor_images))

        dt_polys_list = [item["dt_polys"] for item in det_results]

        dt_polys_list = [self._sort_boxes(item) for item in dt_polys_list]

        results = [{"rec_texts": [], "rec_scores": [], "rec_polys": [], "vis_fonts": [],}]

        all_subs_of_imgs = []
        chunk_indices = [0]
        all_subs_of_img = list(
            self._crop_by_polys(
                doc_preprocessor_images[0], dt_polys_list[0]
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

        all_subs_of_img = all_subs_of_imgs[chunk_indices[0] : chunk_indices[1]]
        res = results[0]
        sub_img_info_list = [
            {
                "sub_img_id": img_id,
                "sub_img_ratio": sub_img.shape[1] / float(sub_img.shape[0]),
            }
            for img_id, sub_img in enumerate(all_subs_of_img)
        ]
        sorted_subs_info = sorted(sub_img_info_list, key=lambda x: x["sub_img_ratio"])
        sorted_subs_of_img = [all_subs_of_img[x["sub_img_id"]] for x in sorted_subs_info]
        for i, rec_res in enumerate(self.text_rec_model(sorted_subs_of_img)
        ):
            sub_img_id = sorted_subs_info[i]["sub_img_id"]
            sub_img_info_list[sub_img_id]["rec_res"] = rec_res

        for sno in range(len(sub_img_info_list)):
            rec_res = sub_img_info_list[sno]["rec_res"]
            if rec_res["rec_score"] >= text_rec_score_thresh:
              res["rec_texts"].append(rec_res["rec_text"])
              res["rec_scores"].append(rec_res["rec_score"])
        return results

def ocr_inf(img): return list(predict(ocr.paddlex_pipeline._pipeline, img))[0]

result = ocr_inf('zonda.jpg')
assert result["rec_texts"] == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf('f1.jpg')
assert result["rec_texts"] == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = ocr_inf('tiguan.png')
assert result["rec_texts"] == ['AK64 DMV']

print("done")
