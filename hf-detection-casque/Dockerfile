FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV API_URL=http://localhost:8000/predict

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py app.py logoAlyra.png resnet50_helmet_classifier.keras start.sh ./
COPY proddemo ./proddemo

RUN chmod +x start.sh

EXPOSE 7860

CMD ["./start.sh"]