from paddleocr import PaddleOCR
import time
ocr = PaddleOCR(lang='en',use_textline_orientation=True)
start = time.perf_counter()
result = ocr.predict('c1.png')[0]
elapsed = time.perf_counter() - start
print(f"Inference time: {elapsed * 1000:.1f} ms")


print(result.json)
