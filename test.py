from paddleocr import PaddleOCR
import time
ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv6_tiny_det',
    text_recognition_model_name='PP-OCRv6_small_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)
start = time.perf_counter()
result = ocr.predict('zonda.jpg')[0]
elapsed = time.perf_counter() - start
print(f"Inference time: {elapsed * 1000:.1f} ms")


print(result.json)
