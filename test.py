from paddleocr import PaddleOCR
import time
ocr = PaddleOCR(lang='en',use_textline_orientation=True)
start = time.perf_counter()
result = ocr.predict('f1.jpg')
elapsed = time.perf_counter() - start
print(f"Inference time: {elapsed * 1000:.1f} ms")

for page in result:
  data = page.json
  print(data)
