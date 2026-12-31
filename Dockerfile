FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY frontend/ frontend/
COPY models/best_model.pth models/
COPY dataset/demo/ dataset/demo/
COPY dataset/EuroSAT-LICENSE.txt dataset/SOURCE.md dataset/
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:5000/health')"
CMD ["python","src/app.py","--host","0.0.0.0"]
