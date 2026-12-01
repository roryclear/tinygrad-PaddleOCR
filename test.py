import easyocr
reader = easyocr.Reader(['en']) # this needs to run only once to load the model into memory
result = reader.readtext('f1.jpg')

print(result)


from paddleocr import PaddleOCR
import time

# Initialize once
ocr = PaddleOCR(
    lang='en',
    use_textline_orientation=True
)

# Run inference
start = time.perf_counter()

result = ocr.predict('f1.jpg')

elapsed = time.perf_counter() - start

print(f"Inference time: {elapsed * 1000:.1f} ms")

for page in result:
    data = page.json
    print(data)
