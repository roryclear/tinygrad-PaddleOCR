from paddleocr import PaddleOCR
import inspect

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

def ocr_inf(img): return list(ocr.paddlex_pipeline._pipeline.predict(img))[0]

result = ocr_inf('zonda.jpg')
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = ocr_inf('f1.jpg')
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = ocr_inf('tiguan.png')
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['AK64 DMV']
