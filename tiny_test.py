from paddleocr import PaddleOCR

ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)
result = list(ocr.predict_iter('zonda.jpg'))[0]
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['沪A·911M5', '粤Z·82H8港', '3', 'AUTO', 'AG', 'GESPOT']
result = list(ocr.predict_iter('f1.jpg'))[0]
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['BMWJapan', 'Sun', 'KENWOOD', 'KENWOOD', 'FILRK']
result = list(ocr.predict_iter('tiguan.png'))[0]
print(result.json["res"]["rec_texts"])
assert result.json["res"]["rec_texts"] == ['AK64 DMV']
